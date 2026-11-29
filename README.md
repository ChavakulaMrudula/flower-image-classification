# RFC: AIRuntime GPU Pause and Resume

## Problem Statement

Currently, AIRuntime supports only two lifecycle operations for releasing compute:
stop and start.
Stopping an AIRuntime releases its allocated GPU and ends compute billing while
retaining the network volume, but it also terminates the runtime pod. All in-memory
state is discarded in the process, including running processes, model weights resident
in GPU memory, the KV cache and the progress of any active training job.
Today, when a user starts a stopped runtime, a brand new container and GPU are
allocated and re-attached to the existing PVC, but all previous in-memory state is gone.

AIRuntime pause and resume solves this. When you pause, the system snapshots
everything currently in memory, including both CPU and GPU state, and frees up
the physical GPU so compute billing stops. When you resume, the system attaches a
fresh matching GPU, reloads the saved memory snapshot, and continues your workload
from where it left off in just a few seconds without reloading models from scratch.

## Goals

- Users can pause running workloads and resume them later from where they left off.
  When paused, the GPU is released for other workloads, compute billing stops, and
  users are charged only for the snapshot storage.
- A paused runtime can resume on any available GPU card of the same model and driver
  version within the same region, without requiring the same GPU card it was paused on.
- For v1, active GPU memory is capped at a **5 GB threshold** (uploading in ~2 minutes at ~40 MB/s). Workloads exceeding 5 GB active VRAM cannot be paused (`gpu_memory_exceeds_threshold`); they remain running safely, and users are guided to stop the runtime if they wish to release compute.
- Once resumed, the saved snapshot is deleted and the workload continues running.

## Non-Goals

- Resuming a paused runtime into a different workload or template. A snapshot can
  be restored only into the same runtime, with the same template, that it was taken from.
- Resuming on a different GPU model or driver version, or in a different region.
- **Workload Cloning:** Creating a clone of a running workload while keeping the original
  workload running is not supported.
- **Snapshot Versioning:** Only one snapshot is maintained per runtime. The snapshot is
  deleted after a successful restore. Multiple snapshots and rollback are not supported.

## Design

### Overview

For AIRuntime pause and resume, we reuse the existing snapshot reconciler and
extend it to handle GPU suspension and detachment. Checkpoints are streamed
directly to S3 object storage, eliminating node affinity and enabling paused
runtimes to restore on any available, compatible GPU across the region.

The architecture is structured around three core components:

- **SnapshotJob CR and SnapshotJobReconciler (sandbox-sr-operator):** The
  `SnapshotJob` is a Kubernetes Custom Resource (`snapshotjobs.sandbox.neevcloud.com`).
  It is watched and executed on the GPU node by the `sandbox-sr-operator` (running as
  the `sandbox-snapshot-agent` DaemonSet). On pause, its reconciler checks GPU VRAM against
  the v1 threshold, suspends GPU processes with `cuda-checkpoint`, takes the container
  checkpoint via `runsc`, uploads the archive to S3 object storage, and rolls back if any step fails.
  On resume, it restores the GPU state onto the newly allocated card.
- **BuildDescriptor:** A metadata document that records the exact container configuration and hardware environment of the snapshot. It is created in two steps during pause:
  1. **Pod Specs (by `airuntime-service`):** Captures the container image, CPU/memory limits, entrypoint command, and attached volumes.
  2. **Node Hardware (by `sandbox-sr-operator`):** Records the physical GPU model, driver version, GPU count, and `runsc` version.

  **On Resume:** `airuntime-service` inspects this descriptor directly from the database in milliseconds *before* placing any reservations. This ensures the target node has an identical GPU model, driver, and `runsc` version before reserving resources or downloading files from S3.
- **Checkpoint CSI driver:** Downloads the checkpoint from S3 object storage
  and mounts it to the restored pod on the assigned node before the container starts.

```mermaid
flowchart LR
    subgraph CP["Control Plane (CP)"]
        direction TB
        U["Customer"] -->|"POST /pause or /resume"| AS["airuntime-service<br/>(API, Eligibility, GPU Reservation)"]
        AS -->|"Sets spec.paused / spec.restore"| CR["AIRuntime CR"]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        AO["airuntime-operator<br/>(AIRuntime Reconciler)"]

        subgraph SourceNode["Source GPU Node (Pause)"]
        direction TB
            SJ["SnapshotJob CR"] -->|"Reconciles"| AG["sandbox-sr-operator<br/>(DaemonSet)"]
            AG -->|"1. VRAM Threshold Check & Detach"| P1["Source Pod"]
            P1 -->|"2. runsc checkpoint<br/>(Capture CPU state & RAM)"| CKPT["Local Checkpoint"]
        end

        subgraph TargetNode["Target GPU Node (Resume)"]
            direction TB
            CSI["Checkpoint CSI Driver<br/>(DaemonSet Plugin)"] -->|"Mounts volume before start"| P2["Restored Pod<br/>(runsc restore)"]
        end

        AO -->|"Creates SnapshotJob CR"| SJ
        AO -->|"Schedules pod with CSI volume"| P2
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    CR -->|"Watches CR"| AO
    CKPT -->|"3. Streams checkpoint"| S3
    S3 -.->|"Downloads checkpoint when scheduled"| CSI
```

### Eligibility and Pre-requisites

For a runtime to support pause and resume, it must meet the following core requirements:

1. **gVisor Runtime Environment (`runsc`):** The pod must run inside the gVisor sandbox container runtime (`runsc`) with NVIDIA GPU support (`nvproxy`). Standard container runtimes (such as `runc`) cannot freeze, snapshot, or restore in-memory CPU and GPU execution state.
2. **Supported Billing Plans:** Both On-Demand and Reserved plans are supported:
   - *On-Demand:* GPU compute billing freezes to **$0.00** immediately upon pause, and the GPU is released to the shared pool.
   - *Reserved:* The user can still pause/resume their workload state cleanly; existing committed reservation terms continue under their contract.

---

### Pause Flow

#### 1. Pause

When a user triggers Pause (`POST .../airuntimes/{id}/pause`), the runtime is paused as follows:

1. **User Request & Validation:**
   The customer calls `/pause`. `airuntime-service` checks permissions, verifies the runtime is in `Running` phase, creates a snapshot record with status `pending` in the database, and transitions runtime phase to `Pausing`.
2. **Spec Patch via Kubernetes API Server:**
   `airuntime-service` patches `spec.paused = true` on the `AIRuntime` Custom Resource (CR) in the **Kubernetes API Server**, returning `202 Pausing` to the user.
3. **SnapshotJob Creation (`airuntime-operator`):**
   `airuntime-operator` watches the `AIRuntime` CR. Upon detecting `spec.paused = true`, it creates the `SnapshotJob` CR and keeps it in the **Kubernetes API Server**.
4. **VRAM Threshold Check:**
   `sandbox-sr-operator` (`sandbox-snapshot-agent`) watches the API server, claims the `SnapshotJob` on its worker node, and inspects the container:
   - **If active VRAM > 5 GB (`vramThresholdMB: 5120`):**
     - The workload is not touched: no CUDA lock, no checkpoint. `sandbox-sr-operator` marks the `SnapshotJob` `Failed` with reason `gpu_memory_exceeds_threshold`.
     - `airuntime-operator` sets the phase back to `Running`. `airuntime-service` sets `spec.paused = false` and marks the snapshot record `failed` with `failure_reason = gpu_memory_exceeds_threshold`. The reason is stored only in the snapshot record; `GET .../airuntimes/{id}` reads it from there and shows it as the runtime's `reason`, advising the user to stop the runtime if they want to release the GPU.
   - **If active VRAM ≤ 5 GB:**
     - The operator continues with container capture.
5. **Lock CUDA Execution (`cuda-checkpoint --action lock`):**
   `sandbox-sr-operator` invokes `cuda-checkpoint --action lock` to pause active CUDA execution threads on the container. It first lists the container's processes, then locks each process that holds a CUDA context:
   ```bash
   # list the processes in the container
   runsc --root /run/containerd/runsc/k8s.io ps <container-id>

   # lock each CUDA process
   runsc --root /run/containerd/runsc/k8s.io exec <container-id> \
     /var/lib/cuda-checkpoint/cuda-checkpoint --action lock --pid <cuda-pid>
   ```
6. **CUDA Checkpoint & Detach (`--action checkpoint`):**
   Executes `cuda-checkpoint --action checkpoint`, which copies active GPU memory into CPU RAM, closes open `/dev/nvidia*` driver handles, and safely detaches the physical GPU. It runs once for each locked CUDA process:
   ```bash
   runsc --root /run/containerd/runsc/k8s.io exec <container-id> \
     /var/lib/cuda-checkpoint/cuda-checkpoint --action checkpoint --pid <cuda-pid>
   ```
7. **runsc Checkpoint:**
   Executes `runsc checkpoint` to dump the container CPU state and memory (including the copied GPU context in CPU RAM) to the node's local disk:
   ```bash
   runsc --root /run/containerd/runsc/k8s.io checkpoint \
     --image-path=/var/lib/neev-checkpoint-scratch/<snapshot-id>/checkpoint \
     --direct \
     --exclude-committed-zero-pages \
     --leave-running \
     <container-id>
   ```
8. **Stream to S3 & SnapshotJob Ready:**
   Compresses snapshot files with `zstd` and streams directly to S3 bucket `airuntime-snapshots`. Updates `SnapshotJob` as `Ready` in the Kubernetes API Server with location, size, sha256 checksum, and GPU hardware facts.
9. **Pod Deletion, Database Record & Teardown:**
   - `airuntime-operator` sees `SnapshotJob` `Ready`, deletes the pod and GPU claim, and updates `AIRuntime` phase to `Paused` in the API server. Compute billing stops ($0.00).
   - `airuntime-service` sees `Paused` phase, saves the S3 URI, size, sha256, and `build_descriptor` JSON (pod specifications + node GPU hardware facts) into the snapshot record in `airuntime_snapshots`, and sets its status to `ready`.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["airuntime-service"]
        DB[("airuntime-service DB")]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            CR["AIRuntime CR"]
            SJ["SnapshotJob CR"]
        end

        AO["airuntime-operator"]

        subgraph Node["GPU Node"]
            direction TB
            AG["sandbox-sr-operator"]
            C7["VRAM check (≤ 5 GB)"]
            C8["cuda-checkpoint lock"]
            C9["cuda-checkpoint checkpoint<br/>(GPU memory → CPU RAM)"]
            C10["runsc checkpoint<br/>(to node disk)"]
            AG -->|"7"| C7
            C7 -->|"8"| C8
            C8 -->|"9"| C9
            C9 -->|"10"| C10
        end
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    U -->|"1. POST /pause"| AS
    AS -->|"2. validate Running,<br/>create snapshot record,<br/>phase Pausing"| DB
    AS -->|"3. patch spec.paused = true<br/>(returns 202 Pausing)"| CR
    CR -->|"4. operator watches,<br/>sees spec.paused"| AO
    AO -->|"5. create SnapshotJob<br/>(stored in API server)"| SJ
    SJ -->|"6. agent watches,<br/>claims job for its node"| AG
    C10 -->|"11. zstd + multipart upload"| S3
    AG -->|"12. update SnapshotJob Ready<br/>(URI, size, sha256, GPU facts)"| SJ
    SJ -->|"13. operator sees Ready"| AO
    AO -->|"14. delete pod + GPU claim,<br/>phase Paused"| CR
    CR -->|"15. status sync: Paused"| AS
    AS -->|"16. save build_descriptor,<br/>stop compute billing"| DB
```

#### 2. Pause for vLLM

Pausing vLLM without these steps causes a `TCPStore` connection error on restore due to active distributed communication sockets. To avoid this, vLLM calls `POST /pause` and `POST /sleep` before capture to drain traffic and release kv_cache from GPU memory. Once VRAM drops below the threshold, the remaining pause and resume steps are the same as for any runtime:

1. **Drain Engine:** Calls `POST /pause` to complete in-flight requests and stop new traffic.
   ```bash
   curl -s -X POST http://<pod-ip>:8000/pause
   ```
2. **Release KV Cache:** Calls `POST /sleep` to free the KV cache from GPU memory.
   ```bash
   curl -s -X POST http://<pod-ip>:8000/sleep
   ```
3. **Threshold Check:** Confirms that active GPU VRAM is below the threshold.
4. **CUDA Lock (`--action lock`):** Runs `cuda-checkpoint --action lock` to pause CUDA execution.
   ```bash
   runsc --root /run/containerd/runsc/k8s.io exec <container-id> \
     /var/lib/cuda-checkpoint/cuda-checkpoint --action lock --pid <cuda-pid>
   ```
5. **CUDA Checkpoint & Detach (`--action checkpoint`):** Runs `cuda-checkpoint --action checkpoint`, copying remaining GPU context into CPU RAM and safely detaching `/dev/nvidia*` device handles.
   ```bash
   runsc --root /run/containerd/runsc/k8s.io exec <container-id> \
     /var/lib/cuda-checkpoint/cuda-checkpoint --action checkpoint --pid <cuda-pid>
   ```
6. **runsc Checkpoint:** Captures the container snapshot via `runsc checkpoint`.
   ```bash
   runsc --root /run/containerd/runsc/k8s.io checkpoint \
     --image-path=/var/lib/neev-checkpoint-scratch/<snapshot-id>/checkpoint \
     --direct \
     --exclude-committed-zero-pages \
     --leave-running \
     <container-id>
   ```
7. **Stream to S3:** Compresses and streams the checkpoint archive to S3.
8. **Save BuildDescriptor to Snapshot Table:** Records the S3 archive URI, size, sha256, and `build_descriptor` JSON in `airuntime_snapshots`.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["airuntime-service"]
        DB[("airuntime-service DB")]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            CR["AIRuntime CR"]
            SJ["SnapshotJob CR"]
        end

        AO["airuntime-operator"]

        subgraph Node["GPU Node"]
            direction TB
            AG["sandbox-sr-operator"]
            V1["vLLM POST /pause<br/>(drain in-flight requests)"]
            V2["vLLM POST /sleep<br/>(free KV cache from GPU)"]
            C9["VRAM check (≤ 5 GB)"]
            C10["cuda-checkpoint lock"]
            C11["cuda-checkpoint checkpoint<br/>(GPU memory → CPU RAM)"]
            C12["runsc checkpoint<br/>(to node disk)"]
            AG -->|"7"| V1
            V1 -->|"8"| V2
            V2 -->|"9"| C9
            C9 -->|"10"| C10
            C10 -->|"11"| C11
            C11 -->|"12"| C12
        end
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    U -->|"1. POST /pause"| AS
    AS -->|"2. validate Running,<br/>create snapshot record,<br/>phase Pausing"| DB
    AS -->|"3. patch spec.paused = true<br/>(returns 202 Pausing)"| CR
    CR -->|"4. operator watches,<br/>sees spec.paused"| AO
    AO -->|"5. create SnapshotJob<br/>(stored in API server)"| SJ
    SJ -->|"6. agent watches,<br/>claims job for its node"| AG
    C12 -->|"13. zstd + multipart upload"| S3
    AG -->|"14. update SnapshotJob Ready<br/>(URI, size, sha256, GPU facts)"| SJ
    SJ -->|"15. operator sees Ready"| AO
    AO -->|"16. delete pod + GPU claim,<br/>phase Paused"| CR
    CR -->|"17. status sync: Paused"| AS
    AS -->|"18. save build_descriptor,<br/>stop compute billing"| DB
```

#### 3. Pause Failure

If the GPU memory is above 5 GB at the VRAM threshold check, no checkpoint is taken and
the runtime keeps running on the same GPU:

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["airuntime-service"]
        DB[("airuntime-service DB")]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            CR["AIRuntime CR"]
            SJ["SnapshotJob CR"]
        end

        AO["airuntime-operator"]

        subgraph Node["GPU Node"]
            direction TB
            AG["sandbox-sr-operator"]
            C5["VRAM check: > 5 GB"]
            C6["No CUDA lock,<br/>no checkpoint<br/>(vLLM: /wake_up, /resume)"]
            AG -->|"5"| C5
            C5 -->|"5"| C6
        end
    end

    U -->|"1. POST /pause"| AS
    AS -->|"1. validate Running,<br/>create snapshot record,<br/>phase Pausing"| DB
    AS -->|"2. patch spec.paused = true<br/>(returns 202 Pausing)"| CR
    CR -->|"3. operator watches,<br/>sees spec.paused"| AO
    AO -->|"3. create SnapshotJob<br/>(stored in API server)"| SJ
    SJ -->|"4. agent watches,<br/>claims job for its node"| AG
    AG -->|"6. update SnapshotJob Failed<br/>(gpu_memory_exceeds_threshold)"| SJ
    SJ -->|"7. operator sees Failed"| AO
    AO -->|"7. phase Running + PauseFailed,<br/>pod and GPU kept"| CR
    CR -->|"8. status sync: Running"| AS
    AS -->|"8. patch spec.paused = false"| CR
    AS -->|"8. mark snapshot record failed<br/>(failure_reason)"| DB
    AS -->|"9. GET shows Running +<br/>reason from snapshot record"| U
```

#### Pause Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor U as Customer
    participant S as airuntime-service
    participant D as airuntime-service DB
    participant K as Kubernetes API server
    participant O as airuntime-operator
    participant A as sandbox-sr-operator<br/>(GPU node)
    participant B as S3<br/>(airuntime-snapshots)

    U->>S: POST .../airuntimes/{id}/pause
    S->>S: check permissions, status Running
    S->>D: create snapshot record (status pending), phase Pausing
    S->>K: patch AIRuntime CR (spec.paused = true)
    S-->>U: 202 Pausing
    K-->>O: watch: spec.paused = true
    O->>K: create SnapshotJob CR
    K-->>A: watch: SnapshotJob for this node
    opt vLLM only
        A->>A: vLLM POST /pause (drain in-flight requests)
        A->>A: vLLM POST /sleep (free KV cache from GPU)
    end
    A->>A: VRAM check (≤ 5 GB)
    alt VRAM ≤ 5 GB
        A->>A: cuda-checkpoint lock
        A->>A: cuda-checkpoint checkpoint (GPU memory → CPU RAM)
        A->>A: runsc checkpoint (to node disk)
        A->>B: zstd + multipart upload, sha256
        A->>K: update SnapshotJob Ready (URI, size, sha256, GPU facts)
        K-->>O: watch: SnapshotJob Ready
        O->>K: delete pod + GPU claim, phase Paused
        K-->>S: status sync: Paused
        S->>D: save URI, size, sha256, build_descriptor (status ready)
        S->>S: stop compute billing
    else VRAM > 5 GB
        opt vLLM only
            A->>A: vLLM POST /wake_up, POST /resume
        end
        A->>K: update SnapshotJob Failed (gpu_memory_exceeds_threshold)
        K-->>O: watch: SnapshotJob Failed
        O->>K: phase Running + PauseFailed (pod and GPU kept), delete SnapshotJob
        K-->>S: status sync: Running + PauseFailed
        S->>K: patch AIRuntime CR (spec.paused = false)
        S->>D: mark snapshot record failed (failure_reason)
        U->>S: GET .../airuntimes/{id}
        S->>D: read latest snapshot record
        S-->>U: Running, reason: GPU memory above 5 GB pause limit
    end
```

---

### Resume Flow

When a user triggers Resume (`POST .../airuntimes/{id}/resume`), the runtime is restored as follows:

1. **User Request & Validation:**
   The customer calls `/resume`. `airuntime-service` checks permissions, verifies the runtime is in `Paused` phase, and loads the active snapshot record (object storage URI, sha256 checksum, size, and `build_descriptor`).
2. **Compatibility Check & GPU Reservation:**
   `airuntime-service` compares the snapshot's `build_descriptor` with regional inventory to ensure an identical GPU card (matching GPU model, NVIDIA driver version, and `runsc` build) is available. It reserves the matching GPU on the target node via `inventory-service` and transitions runtime phase to `Resuming`.
3. **Spec Patch via Kubernetes API Server (`airuntime-service`):**
   `airuntime-service` patches the runtime's `AIRuntime` CR, which is stored in the **Kubernetes API Server** of the region's data-plane cluster. These are fields in the CR's `spec`, not labels. The patch sets:
   - `spec.paused = false`;
   - `spec.placement`: where the runtime is restored, the target node, GPU cards and reservation ID. This field already exists in the CR and is filled the same way as for a normal start;
   - `spec.restore` (new field): which snapshot to restore, its snapshot ID, object storage URI and sha256 checksum.

   ```yaml
   apiVersion: ai.neevcloud.com/v1alpha1
   kind: AIRuntime
   metadata:
     name: <runtime-name>
     namespace: <org-project-namespace>
   spec:
     paused: false
     placement:
       node: <target-gpu-node>
       cards: ["<gpu-card>"]
       reservationId: <reservation-id>
     restore:
       snapshotId: <snapshot_id>
       storageUri: s3://airuntime-snapshots/<namespace>/<runtime_id>/<snapshot_id>.tar.zst
       sha256: <recorded-sha256>
   ```

   The updated CR is saved in the Kubernetes API Server, where `airuntime-operator` watches it. `airuntime-service` then returns `202 Resuming` to the customer.
4. **Pod Creation & Resource/Gate Attachment (`airuntime-operator`):**
   `airuntime-operator` watches the `AIRuntime` CR from the API server. Upon seeing `spec.restore` set, it builds the restore pod on the node in `spec.placement`, attaches the GPU resource claim for the reserved cards, adds the gVisor restore annotation (`dev.gvisor.internal.restore.host-image-path`), and injects the Checkpoint CSI gate volume (`ckpt-gate`):
   ```yaml
   metadata:
     annotations:
       dev.gvisor.internal.restore.host-image-path: <scratch-root>/<snapshot_id>/checkpoint
   spec:
     nodeName: <target-gpu-node>
     volumes:
     - name: ckpt-gate
       csi:
         driver: checkpoint.csi.neev.io
         volumeAttributes:
           objectRef: s3://airuntime-snapshots/<namespace>/<runtime_id>/<snapshot_id>.tar.zst
           sha256: <recorded-sha256>
           restoreId: <snapshot_id>
   ```
   `airuntime-operator` submits this restore pod to the **Kubernetes API Server**.
5. **Node Targeting (`airuntime-reconciler`):**
   `airuntime-reconciler` takes the restore pod request from the Kubernetes API Server and targets/schedules the pod onto the designated GPU worker node.
6. **CSI Checkpoint Download (Before Container Creation):**
   Before calling `runsc` to create the container, the Checkpoint CSI driver (`checkpoint.csi.neev.io`) on the target GPU node downloads the snapshot from S3 onto the node's host path (`<scratch-root>/<snapshot_id>/checkpoint/`) and verifies its sha256 checksum.
7. **runsc Restore (Container Startup):**
   With the checkpoint downloaded on the host path, `runsc restore` starts the container directly from the downloaded checkpoint files. containerd's runsc shim runs it because the pod carries the restore annotation; it is equivalent to:
   ```bash
   runsc --root /run/containerd/runsc/k8s.io restore \
     --image-path=<scratch-root>/<snapshot_id>/checkpoint \
     --direct \
     <container-id>
   ```
8. **CUDA Re-attachment (`sandbox-sr-operator`):**
   `sandbox-sr-operator` invokes `cuda-checkpoint --action restore` (re-attaches the physical GPU and copies GPU memory from CPU RAM back to the GPU) and `cuda-checkpoint --action unlock` (unfreezes execution threads), for each CUDA process in the container:
   ```bash
   # restore GPU memory and re-attach the GPU
   runsc --root /run/containerd/runsc/k8s.io exec <container-id> \
     /var/lib/cuda-checkpoint/cuda-checkpoint --action restore --pid <cuda-pid>

   # unfreeze CUDA execution
   runsc --root /run/containerd/runsc/k8s.io exec <container-id> \
     /var/lib/cuda-checkpoint/cuda-checkpoint --action unlock --pid <cuda-pid>
   ```
9. **vLLM Wake & Resume (vLLM only):**
   - Calls `POST /wake_up` to re-allocate the KV cache in GPU memory.
   - Calls `POST /resume` to re-enable request handling.
   ```bash
   curl -s -X POST http://<pod-ip>:8000/wake_up
   curl -s -X POST http://<pod-ip>:8000/resume
   ```
10. **Health Check, Return to Service & Cleanup:**
    - The container's readiness probe returns HTTP 200 OK.
    - `airuntime-operator` marks the pod Ready, restores serving endpoints, and updates `AIRuntime` phase to `Running` in the API server.
    - `airuntime-service` updates status to `Running`, emits `RESUME` to billing, deletes the snapshot archive from S3, and deletes the snapshot record from the database.
11. **If the Resume Fails:**
    A resume fails when the checkpoint download or sha256 check fails, `runsc restore` or the CUDA re-attachment fails, or the pod does not pass its health check within the resume timeout.
    - `airuntime-operator` deletes the restore pod, releases the GPU claim, and updates phase back to `Paused` with a `ResumeFailed` condition.
    - `airuntime-service` sees `Paused` with `ResumeFailed`. It releases the GPU reservation in `inventory-service`, and **keeps the snapshot** in S3 and its record in the database. The record stays `ready` and its `failure_reason` is set to `resume_failed`; `GET .../airuntimes/{id}` shows it as the runtime's `reason`, explaining that the resume did not complete and can be retried.
    - Compute billing is not resumed, and the customer sees status `Paused` with this `reason` on `GET .../airuntimes/{id}`. The snapshot is deleted only after a resume succeeds, so a failed resume never loses the runtime's state.

#### Resume Flow Diagram

```mermaid
flowchart LR
    subgraph CP["Control Plane (CP)"]
        direction TB
        U["Customer"] -->|"1. POST /resume"| AS["airuntime-service<br/>validate Paused,<br/>check build_descriptor"]
        AS -->|"2. reserve matching GPU"| INV["inventory-service"]
        AS -->|"3. phase Resuming"| DB[("airuntime-service DB")]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        CR["AIRuntime CR<br/>(Kubernetes API server)"]
        AO["airuntime-operator"]
        RC["airuntime-reconciler"]

        subgraph Node["Target GPU Node"]
            direction TB
            CSI["Checkpoint CSI Driver"] -->|"9. checkpoint on host path"| RP["runsc restore<br/>(start container)"]
            RP -->|"10. cuda-checkpoint<br/>restore + unlock"| AG["sandbox-sr-operator<br/>GPU re-attached"]
            AG -->|"11. health check 200"| READY["Pod Ready"]
        end
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    AS -->|"4. patch spec.paused = false,<br/>spec.placement (node, GPU),<br/>spec.restore (snapshot ID, URI, sha256)"| CR
    CR -->|"5. watch"| AO
    AO -->|"6. restore pod: GPU claim,<br/>restore annotation, CSI gate"| RC
    RC -->|"7. schedule onto target node"| CSI
    S3 -->|"8. download + verify sha256"| CSI
    READY -->|"12. serving endpoints,<br/>phase Running"| CR
    CR -->|"13. status sync: Running"| AS
    AS -->|"14. resume billing,<br/>delete snapshot (S3 + record)"| DB
```

---

### vLLM Resume Flow

The control-plane steps and the checkpoint download are the same as in the resume flow.
After the GPU is re-attached, the engine is woken before the pod returns to service:

```mermaid
flowchart LR
    CSI["Checkpoint CSI Driver<br/>(checkpoint from S3)"] --> RP

    subgraph Node["Target GPU Node"]
        direction LR
        RP["1. runsc restore<br/>(start container)"] -->|"2. cuda-checkpoint<br/>restore + unlock"| V["vLLM engine<br/>(asleep)"]
        V -->|"3. POST /wake_up<br/>(re-allocate KV cache)"| W["vLLM engine<br/>(awake)"]
        W -->|"4. POST /resume<br/>(accept requests)"| H{"5. health check 200?"}
    end

    H -->|"yes"| RUN["6. serving endpoints restored,<br/>phase Running"]
```

---

# AIRuntime Pause and Resume APIs

## Overview

The Pause and Resume APIs allow customers to manage the lifecycle of GPU AIRuntime instances without permanently deleting them.

Pausing an AIRuntime captures its supported runtime state and stores the resulting snapshot. Once the operation succeeds, the runtime transitions to `Paused`, allowing its compute resources to be released while retaining the state required for a subsequent resume.

Resuming an AIRuntime restores the saved snapshot onto a compatible GPU node in the same region. The runtime returns to `Running` once the restore operation completes successfully.

Both operations are asynchronous. The APIs initiate the requested operation and return the corresponding transitional status. The final status is updated by the AIRuntime control plane as the operation progresses.

## API Endpoints

| Operation | Method | Endpoint |
|---|---|---|
| Pause | `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause` |
| Resume | `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume` |

Both endpoints identify the target AIRuntime through the request path and do not require a request body.

---

## 1. Pause AIRuntime

Initiates the pause operation for a running AIRuntime.

**Endpoint**

```http
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause
```

**Request Body**

No request body is required.

**Success Response**

<badge color="success">202 Accepted</badge>

The API accepts the pause request and transitions the AIRuntime to `Pausing`. Snapshot creation and persistence continue asynchronously.

```json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "status": "Pausing",
  "reason": null
}
```

**Error Responses**

| HTTP Status | Error Code | Description |
|---|---|---|
| `400` | `invalid_status` | The AIRuntime is not in the `Running` state. |
| `400` | `pause_not_supported` | The AIRuntime does not meet the pause eligibility requirements, such as using an unsupported runtime configuration or plan. |
| `401` | `unauthorized` | The request is not authenticated or authorized. |
| `404` | `not_found` | The specified AIRuntime does not exist in the requested project. |
| `500` | `internal_server_error` | An unexpected error occurred while processing the request. |

## 2. Resume AIRuntime

Initiates the resume operation for a paused AIRuntime.

**Endpoint**

```http
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume
```

**Request Body**

No request body is required.

**Success Response**

<badge color="success">202 Accepted</badge>

The API accepts the resume request and transitions the AIRuntime to `Resuming`. The control plane reserves compatible GPU resources and initiates snapshot restoration asynchronously.

```json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "status": "Resuming",
  "reason": null
}
```

**Error Responses**

| HTTP Status | Error Code | Description |
|---|---|---|
| `400` | `invalid_status` | The AIRuntime is not in the `Paused` state. |
| `400` | `snapshot_incompatible` | No compatible node is available in the region with the required GPU model, driver, and runtime version. |
| `400` | `insufficient_resources` | No matching GPU resources are currently available. The AIRuntime remains paused and can be resumed when resources become available. |
| `401` | `unauthorized` | The request is not authenticated or authorized. |
| `404` | `not_found` | The specified AIRuntime does not exist in the requested project. |
| `500` | `internal_server_error` | An unexpected error occurred while processing the request. |

---

## 3. Error Response Format

All API errors follow the standard error response structure.

**Example**

```json
{
  "code": "invalid_status",
  "message": "The GPU Instance must be Running to pause."
}
```

| Field | Description |
|---|---|
| `code` | Machine-readable error identifier. |
| `message` | Human-readable description of the error. |

## 4. Lifecycle Transitions

The following status transitions apply to the Pause and Resume operations:

| Operation | Initial Status | Transitional Status | Final Status |
|---|---|---|---|
| Pause | `Running` | `Pausing` | `Paused` |
| Resume | `Paused` | `Resuming` | `Running` |

The API response confirms that the operation has been accepted and initiated. It does not indicate that snapshot creation or restoration has completed.

### Database Schema

Snapshot records are tracked in `airuntime_snapshots`. One record is created for every pause attempt:

```sql
CREATE TABLE airuntime_snapshots (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    airuntime_id UUID NOT NULL REFERENCES airuntimes(id) ON DELETE CASCADE,
    status VARCHAR(16) NOT NULL,          -- pending, ready, failed
    failure_reason VARCHAR(64),           -- e.g. gpu_memory_exceeds_threshold, resume_failed
    storage_uri TEXT,                     -- set when ready
    size_bytes BIGINT,                    -- set when ready
    sha256 TEXT,                          -- set when ready
    build_descriptor JSONB,               -- set when ready
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_airuntime_snapshots_airuntime_id ON airuntime_snapshots(airuntime_id);
```

- **Status:** a record is created `pending` when the pause is accepted. It becomes `ready` when the snapshot is uploaded, with `storage_uri`, `size_bytes`, `sha256` and `build_descriptor` filled in, or `failed` when the pause fails, with only `failure_reason` set. These columns are nullable because a failed attempt has no snapshot.
- **Failure reason:** the reason a pause or resume failed is stored only here, in `failure_reason`. It is not stored on the runtime. When building the response for `GET .../airuntimes/{id}`, `airuntime-service` reads the runtime's latest snapshot record and, if `failure_reason` is set, shows it as the runtime's `reason`. The next pause or resume attempt replaces it.
- **Automatic Cleanup (`ON DELETE CASCADE`):** If the customer deletes the AIRuntime, all associated snapshots are automatically pruned.
- **Fast Pre-check:** `build_descriptor` stores GPU hardware facts (model, driver version, `runsc` build) for instant compatibility validation during resume.

---

### Billing

Billing follows strict event ordering:

**GPU Compute Billing Freezes Immediately on Pause:**
- As soon as the `SnapshotJob` completes and the pod is deleted, `airuntime-service` sends `lifecycle_action: "pause"` to `billing-service`.
- The GPU compute charge drops to **$0.00 immediately**.

**Snapshot Storage Billed Without Grace Period:**
- Once uploaded, snapshot size (`capacity_gb`) is sent to `billing-service` (`product_id: "storage"`, `storage_type: "snapshot"`, `lifecycle_action: "create"`).
- Storage is billed hourly for as long as the snapshot exists.

**Billing when Pause is Rejected (VRAM > Threshold):**
- The runtime remains in `Running` status; normal compute billing continues unchanged since workload execution was not interrupted.

**Billing on Resume:**
- Compute charges resume only after the new pod is running and healthy. The snapshot is deleted from S3, terminating snapshot storage charges.

---

### Security and Tenancy

- **Encryption:** Snapshots are encrypted at rest (S3 SSE) and in transit (TLS).
- **Tenant Isolation:** Snapshots are strictly scoped to their organization, project, and region.
- **Access Control:** Only authenticated, authorized users with access to the runtime can trigger pause or resume.
- **Audit Logging:** Every lifecycle transition is recorded in the platform audit log.

---

### Trade-offs

- **5 GB Active VRAM Threshold (v1):** Workloads with active VRAM > 5 GB cannot be paused in v1. At ~40 MB/s, capping snapshots at 5 GB bounds upload time to ~2 minutes. Workloads exceeding 5 GB are rejected for pause, requiring an explicit stop to release compute.
- **Initial TTFT Latency on Resume:** Releasing the KV cache before pause keeps VRAM within the threshold, but causes higher Time-to-First-Token (TTFT) on the first inference request after resume while the context is recomputed.

---

### Open Questions

- **Pause/Resume Support for Reserved Plans:** Do we support pause/resume for Reserved capacity plans? Since customers have committed contracts where billing continues regardless of runtime state, should pause/resume be allowed for reserved instances, or restricted strictly to On-Demand plans?
- **Restoring on Different GPU Models or VRAM Sizes:** Do we support restoring a snapshot onto a different GPU model or a GPU with different VRAM capacity (e.g. pausing on an A100 and resuming on an H100, or differing VRAM sizes), or must restore remain strictly pinned to identical GPU hardware?
- **Resume Queueing:** If all matching GPUs are currently allocated during resume, should the request be queued automatically or rejected with `400 insufficient_resources`?
- **Snapshot Retention Policy:** What is the maximum duration a paused snapshot is retained before being flagged for deletion?

---

### Rejected Approaches

#### 1. vLLM & Triton Weight Offload via Persistent Network Volume (PVC)

- **Overview:** Model weights are stored on the customer's attached persistent CephFS volume (e.g. `/root/.cache/huggingface` or `$NEEV_WORKSPACE_DIR/models`). During pause, model weights and KV cache are dropped from GPU VRAM via workload APIs, allowing `runsc` to capture only a lightweight process snapshot. On resume, weights are reloaded into GPU memory from the PVC.
- **Snapshot Size:** **~124 MB** (captured in ~1.8 seconds).

**Pause Steps:**
1. **Unload Models / Release VRAM:**
   - *Triton:* `POST /v2/repository/models/<model>/unload` drops model weights and KV cache from GPU VRAM.
   - *vLLM:* `POST /pause` drains traffic, followed by `POST /sleep?level=2` to discard weights and KV cache.
2. **Freeze Container:** Halts all container processes to prevent filesystem and memory drift.
3. **CUDA Detach:** Runs `cuda-checkpoint` to safely detach `/dev/nvidia*` device handles.
4. **runsc Checkpoint:** Captures the lightweight process memory snapshot (~124 MB).
5. **Stream to S3:** Compresses and uploads the snapshot archive to the `airuntime-snapshots` bucket.

**Resume Steps:**
1. **Pod Scheduling & Volume Re-attach:** Operator schedules the restored pod and re-attaches the existing CephFS PVC.
2. **Mount Checkpoint:** Checkpoint CSI driver downloads and mounts the 124 MB snapshot from S3.
3. **runsc Restore:** Starts container execution from the snapshot.
4. **CUDA Attachment:** `cuda-checkpoint --action restore` and `--action unlock` binds the processes to the newly assigned GPU.
5. **Reload Weights from PVC:**
   - *Triton:* `POST /v2/repository/models/<model>/load` reloads model weights from the mounted PVC into GPU VRAM (no HuggingFace re-download).
   - *vLLM:* Calls `POST /wake_up?tags=weights`, reloads weights via RPC, calls `POST /wake_up?tags=kv_cache`, and calls `POST /resume`.

---

#### 2. Model Catalog Hydration from S3 (`validated-models`) with Node Cache

- **Overview:** Model weights are completely excluded from the snapshot archive. During pause, the system validates that weights originate from the central `validated-models` S3 bucket, records the model ID and weight hash, and re-hydrates weights from S3 into a local node cache upon resume.
- **Snapshot Size:** **< 500 MB** lightweight snapshot.

**Pause Steps:**
1. **Catalog Verification:** Confirms model exists in `validated-models` and records model ID, revision, and sha256 weight hash in `BuildDescriptor`.
2. **Release VRAM:** Calls `/pause` and `/sleep?level=2` (or Triton `/unload`) to clear weights and KV cache from GPU memory.
3. **Freeze & CUDA Detach:** Halts container processes and executes `cuda-checkpoint` to release GPU device handles.
4. **runsc Checkpoint:** Captures lightweight CPU process snapshot.
5. **Stream to S3:** Uploads the compressed snapshot to `airuntime-snapshots`.

**Resume Steps:**
1. **Compatibility & Weight Check:** Confirms the recorded model revision is still available in the catalog.
2. **Prefer Cached Node:** Schedules pod onto a GPU node whose local cache already holds the model revision. If unavailable, downloads the 15 GB model from `validated-models` into the node cache.
3. **runsc Restore & CUDA Attachment:** Restores container from S3 snapshot and attaches new GPU.
4. **Reload Weights:** Injects weights from the local node cache into GPU memory and resumes the engine.

---

#### 3. CPU-Only Snapshot (Skipping CUDA Detach / `cuda-checkpoint`)

- **Overview:** Attempting to checkpoint only CPU RAM via `runsc checkpoint` directly on a running GPU workload, skipping the `cuda-checkpoint` driver detachment step.

**Why It Was Rejected:**
- **Failure to Detach Active GPU Handles:** Attempting to detach the physical GPU while active CUDA processes are running fails with "device or resource busy" because the processes are actively using GPU memory and device files (`/dev/nvidia*`).
- **gVisor `nvproxy` Kernel Panic:** If detachment is skipped and `runsc checkpoint` runs while processes are using the GPU, gVisor panics and crashes:
  ```
  panic: nvproxy: object handle is not restorable
  ```
- **Incomplete Workload State:** Even if CPU memory was saved, the container would crash immediately on resume because all its GPU memory, loaded models, and CUDA connections would be completely missing.

---

#### 4. Summary of Other Rejected Approaches

| Rejected Approach | Overview | Why It Was Rejected |
|---|---|---|
| **Full Memory + CUDA Checkpoint (`runsc` + `cuda-checkpoint`)** | Running `cuda-checkpoint` and `runsc checkpoint` on active GPU workloads to capture CPU memory and full GPU VRAM without offloading. | - With real models, capturing full VRAM produces massive snapshots (19 GB+).<br/>- At current ~40 MB/s upload speeds, uploading 19 GB takes 14+ minutes, creating an impractical pause delay. Capped at 5 GB threshold for v1. |
| **External KV Cache Offload (LMCache / Redis)** | Offloading KV cache to an external regional Redis cluster. | - Requires managing external Redis clusters across all cloud regions; reserved for `aimodel` serving-level cache sharing. |
| **Node-Local Storage with Same-Node Restore** | Storing model weights and snapshot files exclusively on the worker node's local NVMe scratch disk, aiming for fast local restore without network downloads. | - **Strict Node Pinning:** The workload is locked to that specific worker node. If that node's GPU is occupied by another customer when resuming, the runtime is blocked and cannot resume.<br/>- **Data Loss on Node Reboot:** Local scratch disk is ephemeral. If the node reboots, terminates, or undergoes maintenance, all cached files are wiped and permanently lost.<br/>- **Local Disk Exhaustion:** Storing multiple 15 GB+ model files on worker nodes quickly exhausts local NVMe disk space, triggering Kubernetes disk-pressure evictions. |
