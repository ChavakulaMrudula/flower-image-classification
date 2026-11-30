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
     - `airuntime-operator` sets the phase back to `Running`. `airuntime-service` sets `spec.paused = false` and marks the snapshot record `failed` with `failure_reason = gpu_memory_exceeds_threshold`.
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
            AG -->|"7"| C5
            C5 -->|"8"| C6
        end
    end

    U -->|"1. POST /pause"| AS
    AS -->|"2. validate Running,<br/>create snapshot record,<br/>phase Pausing"| DB
    AS -->|"3. patch spec.paused = true<br/>(returns 202 Pausing)"| CR
    CR -->|"4. operator watches,<br/>sees spec.paused"| AO
    AO -->|"5. create SnapshotJob<br/>(stored in API server)"| SJ
    SJ -->|"6. agent watches,<br/>claims job for its node"| AG
    AG -->|"9. update SnapshotJob Failed<br/>(gpu_memory_exceeds_threshold)"| SJ
    SJ -->|"10. operator sees Failed"| AO
    AO -->|"11. phase Running + PauseFailed,<br/>pod and GPU kept"| CR
    CR -->|"12. status sync: Running"| AS
    AS -->|"13. patch spec.paused = false"| CR
    AS -->|"14. mark snapshot record failed<br/>(failure_reason)"| DB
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
   - `spec.restore` (new field): which snapshot to restore, its snapshot ID, object storage URI and sha256 checksum.

   ```yaml
   apiVersion: ai.neevcloud.com/v1alpha1
   kind: AIRuntime
   metadata:
     name: <runtime-name>
     namespace: <org-project-namespace>
   spec:
     paused: false
     restore:
       snapshotId: <snapshot_id>
       storageUri: s3://airuntime-snapshots/<namespace>/<runtime_id>/<snapshot_id>.tar.zst
       sha256: <recorded-sha256>
   ```

   The updated CR is saved in the Kubernetes API Server, where `airuntime-operator` watches it. `airuntime-service` then returns `202 Resuming` to the customer.
4. **Pod Creation & Resource/Gate Attachment (`airuntime-operator`):**
   `airuntime-operator` watches the `AIRuntime` CR from the API server. Upon seeing `spec.restore` set, it builds the restore pod, attaches the GPU resource claim, adds the gVisor restore annotation (`dev.gvisor.internal.restore.host-image-path`), and injects the Checkpoint CSI gate volume (`ckpt-gate`):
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
5. `airuntime-reconciler` takes the restore pod request from the Kubernetes API Server and targets/schedules the pod onto the designated GPU worker node.
6. **CSI Checkpoint Download (Before Container Creation):**
   Before calling `runsc` to create the container, the Checkpoint CSI driver (`checkpoint.csi.neev.io`) on the target GPU node downloads the snapshot from S3 onto the node's host path (`<scratch-root>/<snapshot_id>/checkpoint/`) and verifies its sha256 checksum.
7. **runsc Restore (Container Startup):**
   The container is restored from the mounted checkpoint directory.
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

#### Resume Flow Diagram

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["airuntime-service"]
        DB[("airuntime-service DB")]
        INV["inventory-service"]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            CR["AIRuntime CR"]
            RP["Restore pod"]
        end

        AO["airuntime-operator"]

        subgraph Node["Target GPU Node"]
            direction TB
            KL["Restore pod created on this node<br/>(kubelet prepares volumes,<br/>container not started yet)"]
            subgraph CSIPOD["Checkpoint CSI driver<br/>(DaemonSet pod running on this node)"]
                CSI["download checkpoint from S3,<br/>verify sha256,<br/>mount into restore pod"]
            end
            R10["Container starts:<br/>runsc restore<br/>(from mounted checkpoint)"]
            R11["cuda-checkpoint restore + unlock<br/>(CPU RAM → GPU memory)"]
            KL -->|"8. before container start,<br/>kubelet calls CSI driver"| CSI
            CSI -->|"10. checkpoint mounted,<br/>container can start"| R10
            R10 -->|"11"| R11
        end
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    U -->|"1. POST /resume"| AS
    AS -->|"2. validate Paused,<br/>load snapshot record"| DB
    AS -->|"3. check build_descriptor,<br/>reserve matching GPU"| INV
    AS -->|"4. patch spec.paused = false,<br/>spec.restore (snapshot ID, URI, sha256)<br/>(returns 202 Resuming)"| CR
    CR -->|"5. operator watches,<br/>sees spec.restore"| AO
    AO -->|"6. create restore pod<br/>(GPU claim, restore annotation,<br/>CSI volume)"| RP
    RP -->|"7. airuntime-reconciler assigns<br/>restore pod to target GPU node"| KL
    S3 -->|"9. download checkpoint,<br/>verify sha256"| CSI
    R11 -->|"12. pod Ready"| AO
    AO -->|"13. update AIRuntime CR<br/>phase Running"| CR
    CR -->|"14. status sync: mark runtime Running<br/>in DB, resume compute billing"| AS
    AS -->|"15. delete snapshot from S3"| S3
    AS -->|"16. delete snapshot record"| DB
```

---

### vLLM Resume Flow

The control-plane steps and the checkpoint download are the same as in the resume flow.
After the GPU is re-attached, the engine is woken before the pod returns to service:

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["airuntime-service"]
        DB[("airuntime-service DB")]
        INV["inventory-service"]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            CR["AIRuntime CR"]
            RP["Restore pod"]
        end

        AO["airuntime-operator"]

        subgraph Node["Target GPU Node"]
            direction TB
            KL["Restore pod created on this node<br/>(kubelet prepares volumes,<br/>container not started yet)"]
            subgraph CSIPOD["Checkpoint CSI driver<br/>(DaemonSet pod running on this node)"]
                CSI["download checkpoint from S3,<br/>verify sha256,<br/>mount into restore pod"]
            end
            R10["Container starts:<br/>runsc restore<br/>(from mounted checkpoint)"]
            R11["cuda-checkpoint restore + unlock<br/>(CPU RAM → GPU memory)"]
            R12["vLLM POST /wake_up<br/>(re-allocate KV cache)"]
            R13["vLLM POST /resume<br/>(accept requests)"]
            KL -->|"8. before container start,<br/>kubelet calls CSI driver"| CSI
            CSI -->|"10. checkpoint mounted,<br/>container can start"| R10
            R10 -->|"11"| R11
            R11 -->|"12"| R12
            R12 -->|"13"| R13
        end
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    U -->|"1. POST /resume"| AS
    AS -->|"2. validate Paused,<br/>load snapshot record"| DB
    AS -->|"3. check build_descriptor,<br/>reserve matching GPU"| INV
    AS -->|"4. patch spec.paused = false,<br/>spec.restore (snapshot ID, URI, sha256)<br/>(returns 202 Resuming)"| CR
    CR -->|"5. operator watches,<br/>sees spec.restore"| AO
    AO -->|"6. create restore pod<br/>(GPU claim, restore annotation,<br/>CSI volume)"| RP
    RP -->|"7. airuntime-reconciler assigns<br/>restore pod to target GPU node"| KL
    S3 -->|"9. download checkpoint,<br/>verify sha256"| CSI
    R13 -->|"14. pod Ready"| AO
    AO -->|"15. update AIRuntime CR<br/>phase Running"| CR
    CR -->|"16. status sync: mark runtime Running<br/>in DB, resume compute billing"| AS
    AS -->|"17. delete snapshot from S3"| S3
    AS -->|"18. delete snapshot record"| DB
```

---

# AIRuntime Pause and Resume APIs

## API Endpoints

| Operation | Method | Endpoint |
|---|---|---|
| Pause | `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause` |
| Resume | `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume` |

Both endpoints identify the target AIRuntime through the request path.

---

## 1. Pause AIRuntime

Initiates the pause operation for a running AIRuntime.

**Endpoint**

```http
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause
```

**Immediate Response `(202 Accepted)`**

Returned immediately after `airuntime-service` patches `spec.paused = true` and kicks off the background snapshot job:

``` json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "project": "prj-7f3k2m9q",
  "templateID": "tpl-vllm",
  "templateName": "vLLM Inference Server",
  "gpuConfigID": "gpu-cfg-rtx5090-32gb",
  "planId": "gpu-rtx5090-on-demand",
  "gpuCount": 1,
  "status": "Pausing",
  "reason": null,
  "ports": [
    {
      "port": 8000,
      "protocol": "TCP",
      "exposureType": "Public"
    }
  ],
  ...
}
```

**Once Pause Completes (GET .../airuntimes/{id} -> 200 OK)**

After the snapshot is uploaded to S3, the pod is deleted and the GPU is freed:

``` json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "project": "prj-7f3k2m9q",
  "templateID": "tpl-vllm",
  "templateName": "vLLM Inference Server",
  "gpuConfigID": "gpu-cfg-rtx5090-32gb",
  "planId": "gpu-rtx5090-on-demand",
  "gpuCount": 1,
  "status": "Paused",
  "reason": null,
  "ports": [
    {
      "port": 8000,
      "protocol": "TCP",
      "exposureType": "Public"
    }
  ],
  ...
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

**GPU Memory Threshold (`gpu_memory_exceeds_threshold`)**

The pause request returns `202 Pausing` first; the active GPU memory is checked afterwards on the GPU node. If it is above 5 GB, the pause fails and the error is recorded as follows:

1. `sandbox-sr-operator` marks the `SnapshotJob` `Failed` with reason `gpu_memory_exceeds_threshold`.
2. `airuntime-operator` sets the AIRuntime phase back to `Running`.
3. `airuntime-service` updates the snapshot record created for this pause in `airuntime_snapshots`:

   | Column | Value |
   |---|---|
   | `status` | `failed` |
   | `failure_reason` | `gpu_memory_exceeds_threshold` |

## 2. Resume AIRuntime

Initiates the resume operation for a paused AIRuntime.

**Endpoint**

```http
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume
```

**Immediate Response `(202 Accepted)`**

Returned immediately after a matching GPU is reserved and the restore pod is submitted to the cluster:

```json
{
  {
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "project": "prj-7f3k2m9q",
  "templateID": "tpl-vllm",
  "templateName": "vLLM Inference Server",
  "gpuConfigID": "gpu-cfg-rtx5090-32gb",
  "planId": "gpu-rtx5090-on-demand",
  "gpuCount": 1,
  "status": "Resuming",
  "reason": null,
  "ports": [
    {
      "port": 8000,
      "protocol": "TCP",
      "exposureType": "Public"
    }
  ],
  ...
}
}
```
**Once Resume Completes `(GET .../airuntimes/{id} -> 200 OK)`**

After the snapshot is restored by runsc, the GPU is re-attached, and vLLM passes health checks:

``` json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "project": "prj-7f3k2m9q",
  "templateID": "tpl-vllm",
  "templateName": "vLLM Inference Server",
  "gpuConfigID": "gpu-cfg-rtx5090-32gb",
  "planId": "gpu-rtx5090-on-demand",
  "gpuCount": 1,
  "status": "Running",
  "reason": null,
  "ports": [
    {
      "port": 8000,
      "protocol": "TCP",
      "exposureType": "Public"
    }
  ],
  "storage": {
    "type": "persistent-network",
    "capacityGb": 100,
    "volumeId": "vol-cephfs-7f3k2m9q"
  },
  "ipAddress": "10.244.3.42",
  "uiAccess": {
    "url": "https://my-vllm-runtime.prj-7f3k2m9q.neevcloud.ai"
  },
  "sshAccess": {
    "host": "ssh.as-south-1.neevcloud.ai",
    "port": 30255,
    "username": "root"
  },
  "createdAt": "2026-11-20T10:30:00Z",
  "updatedAt": "2026-11-30T08:55:28Z"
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

### Database Schema

Snapshot records are tracked in `airuntime_snapshots`. One record is created for every pause attempt:

```sql
CREATE TABLE airuntime_snapshots (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    airuntime_id UUID NOT NULL REFERENCES airuntimes(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,          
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
- **Failure reason:** the reason a pause failed is stored only here, in `failure_reason`. It is not stored on the runtime.

**Example: how one snapshot record is filled**

| Request / event | id | airuntime_id | name | status | failure_reason | storage_uri | size_bytes | sha256 | build_descriptor | created_at | updated_at |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `POST /pause` accepted | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `pending` | `NULL` | `NULL` | `NULL` | `NULL` | `NULL` | `10:00` | `10:00` |
| Pause succeeded | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `ready` | `NULL` | `s3://airuntime-snapshots/.../sj-9f1c.tar.zst` | `4294967296` | `3a7bd3e2...` | `{"gpuModel": "RTX 5090", ...}` | `10:00` | `10:02` |
| Pause failed (VRAM > 5 GB) | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `failed` | `gpu_memory_exceeds_threshold` | `NULL` | `NULL` | `NULL` | `NULL` | `10:00` | `10:01` |
| Resume failed | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `ready` | `resume_failed` | `s3://airuntime-snapshots/.../sj-9f1c.tar.zst` | `4294967296` | `3a7bd3e2...` | `{"gpuModel": "RTX 5090", ...}` | `10:00` | `12:05` |
| Resume succeeded | record deleted | | | | | | | | | | |

A pause ends as either `ready` or `failed`, never both. A `ready` record is deleted only after a successful resume.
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

### Infrastructure Changes

The infrastructure requirements needed on GPU nodes running pausable runtimes:

1. **Configure `runsc` with:**
   - `nvproxy = "true"
      - `overlay2 = "root:self"
2. **NVIDIA `cuda-checkpoint` Tooling:**
   - Install NVIDIA `cuda-checkpoint` on each node (`/opt/cuda-checkpoint/`) and mount it into runtime pods to freeze CUDA kernels and detach/re-attach GPU memory.
3. **GPU Device Bind Mount:**
   - The GPU Operator creates the GPU device files under `/run/nvidia/driver/dev`, but `runsc` looks for them in host `/dev`. Bind-mount `/run/nvidia/driver/dev/nvidia*` to host `/dev/nvidia*` on each GPU node so the sandbox can access the GPU.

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
2. **Suspend Container Processes:** Halts active container threads to prevent filesystem and memory drift.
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

#### 2. Re-downloading Models from Central S3 Storage (`validated-models`)

- **How it works:** Model weights are already present in the platform's central S3 model library (`validated-models`), so there is no need to duplicate heavy model files (15–20 GB) into the snapshot. The snapshot saves only the lightweight running process.
  - **On Pause:** The model is cleared from GPU memory, and the system simply records the Model Name and Version ID.
  - **On Resume:** The container restores in ~2 seconds, then reloads the model weights back into GPU memory.
- **Snapshot Size:** **< 500 MB** (captures in ~2 seconds).

**Pause Steps:**
1. **Clear GPU Memory & Detach:** Unload model weights and KV cache from GPU memory via application APIs (Triton `/unload` or vLLM `/pause` + `/sleep`), and safely detach the physical GPU using `cuda-checkpoint`.
2. **Save Lightweight Snapshot (< 500 MB) & Upload to S3:** Run `runsc checkpoint` to capture only the active process memory (< 500 MB) skipping empty zero pages, compress it with `zstd`, and upload it directly to S3.

**Resume Steps:**
1. **Check Local Node Cache (Download from S3 if Missing):** Check if model weights already exist in the GPU node's local disk cache. If not present, download the model weights from the central S3 bucket into the node's local cache.
2. **Restore Container & Attach GPU:** Restore the container process state on the target GPU node from the small snapshot, and re-attach the newly allocated physical GPU.
3. **Reload Model into GPU:** Load model weights from the node's local disk cache directly into GPU memory via application APIs (Triton `/load` or vLLM `/wake_up`).
4. **Resume Serving Traffic:** Verify the model is ready and resume processing user inference requests.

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
