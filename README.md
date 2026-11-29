# RFC: AIRuntime GPU Pause and Resume (v1: Standard Flow)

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

### Implementation Plan: Standard Snapshot Flow

> [!NOTE]
> **Component Identity:** The terms **`sandbox-sr-operator`** and **`sandbox-snapshot-agent`** refer to the **same component**: the node-level DaemonSet agent running on every GPU worker node. It directly accesses node-local `runsc`, `/dev/nvidia*` device handles, and host scratch disks to execute all pause and restore operations on worker node containers.

#### Control Plane & Node Orchestration

The pause workflow coordinates asynchronously across the **Kubernetes API Server**:
1. **API Trigger & Spec Patch:** Customer calls `POST .../pause`. `airuntime-service` validates the request, creates a pending snapshot record in the database, and patches `spec.paused = true` on the `AIRuntime` Custom Resource (CR) in the **Kubernetes API Server**.
2. **Operator Reconciliation:** `airuntime-operator` watches the `AIRuntime` CR from the API server. Seeing `spec.paused = true`, it sets the serving condition to `false` (removing the pod from Service endpoints so ingress stops).
3. **SnapshotJob Creation:** `airuntime-operator` extracts the running pod's details (node name, pod name, container ID, and limits), builds a `SnapshotJob` CR, and submits it to the **Kubernetes API Server**.
4. **Node Agent Execution:** `sandbox-sr-operator` (`sandbox-snapshot-agent`) watches the API server for `SnapshotJob` CRs pinned to its worker node (`spec.nodeName`), claims the job, and executes all container operations directly on the worker node.

#### Standard Pause Flow (Executed on Worker Node Container)

1. **Pre-checks & Threshold Check:**
   `sandbox-sr-operator` verifies node scratch disk space and queries current GPU VRAM utilization for the container.
   - **If VRAM > 5 GB (`vramThresholdMB: 5120`):**
     - Skips the CUDA checkpoint and marks the `SnapshotJob` as `Failed` with reason `gpu_memory_exceeds_threshold`.
     - Cancels the pause and keeps the container running to protect active workload state.
     - Returns `400 gpu_memory_exceeds_threshold` to the user, explaining that pause in v1 is capped at 5 GB (uploading in ~2 minutes at ~40 MB/s) and advising them to use `Stop` if they want to release the GPU.
   - **If VRAM ≤ 5 GB:**
     - The operator continues with step 2.
2. **CUDA Lock (`--action lock`):**
   Executes `cuda-checkpoint --action lock` to pause CUDA execution on running container processes.
3. **CUDA Checkpoint & Detach (`--action checkpoint`):**
   Executes `cuda-checkpoint --action checkpoint`, which copies active GPU memory into host CPU RAM, closes open `/dev/nvidia*` driver handles, and safely detaches the physical GPU.
4. **runsc Checkpoint:**
   Executes `runsc checkpoint` to dump the container CPU state and memory (including the copied GPU context in host RAM) to nodes local disk.
5. **Stream to S3:**
   Compresses snapshot files with `zstd` and streams directly to S3 bucket `airuntime-snapshots`. Updates `SnapshotJob` as `Ready` in the Kubernetes API Server.
6. **Save BuildDescriptor to Snapshot Table & Teardown:**
   - `airuntime-operator` sees `SnapshotJob` `Ready`, deletes the pod and GPU claim, and updates `AIRuntime` phase to `Paused` in the API server.
   - `airuntime-service` sees `Paused` status, saves the S3 URI, size, sha256, and `build_descriptor` JSON into `airuntime_snapshots` table, and emits `PAUSE` to billing and audit.

#### Pause Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor U as Customer (console)
    participant S as airuntime-service
    participant K as Kubernetes API Server
    participant O as airuntime-operator
    participant A as sandbox-sr-operator<br/>(sandbox-snapshot-agent on GPU node)
    participant B as Object storage<br/>(airuntime-snapshots)

    U->>S: POST .../airuntimes/{id}/pause
    S->>S: validate, Running → Pausing, create snapshot record
    S->>K: patch AIRuntime (spec.paused = true)
    S-->>U: 202 Pausing
    O->>K: watch AIRuntime (spec.paused = true)
    O->>O: serving condition false (pod leaves Service)
    O->>K: create SnapshotJob CR
    A->>K: watch SnapshotJob CR (pinned to node)
    Note over A: Executes pause operations on worker node container
    A->>A: pre-check memory, GPU VRAM, scratch disk
    alt GPU VRAM ≤ Threshold (Standard Flow)
        A->>A: freeze container
        A->>A: runsc checkpoint (cuda-checkpoint)
        A->>B: compressed multipart upload + sha256
        A->>K: update SnapshotJob Ready (location, size, sha256, GPU facts)
        O->>K: watch SnapshotJob Ready
        O->>O: delete pod and GPU claim, phase Paused
        O->>K: update AIRuntime phase Paused
        S->>K: watch / status sync sees Paused
        S->>S: save build_descriptor to snapshot table
        S->>S: PAUSE to billing, audit
    else GPU VRAM > Threshold (Acknowledge Cannot Pause)
        A->>K: update SnapshotJob Failed (gpu_memory_exceeds_threshold)
        O->>K: watch SnapshotJob Failed
        O->>O: restore serving condition, unpause pod
        O->>K: update AIRuntime phase Running + PauseFailed
        S->>K: watch / status sync sees Running + PauseFailed
        S->>S: delete snapshot record
        S-->>U: Alert: Active VRAM exceeds threshold - cannot pause, stop to release compute
    end
```

---

### vLLM Pause Flow

Running the standard flow directly on vLLM causes a `TCPStore` connection error on restore due to active distributed communication sockets. To avoid this, vLLM calls `POST /pause` and `POST /sleep` before capture to drain traffic and release kv_cache from GPU memory. Once VRAM drops below the threshold, all remaining pause and resume steps follow the standard flow:

1. **Drain Engine:** Calls `POST /pause` to complete in-flight requests and stop new traffic.
2. **Release KV Cache:** Calls `POST /sleep` to free the KV cache from GPU memory.
3. **Threshold Check:** Confirms that active GPU VRAM is below the threshold.
4. **CUDA Lock (`--action lock`):** Runs `cuda-checkpoint --action lock` to pause CUDA execution.
5. **CUDA Checkpoint & Detach (`--action checkpoint`):** Runs `cuda-checkpoint --action checkpoint`, copying remaining GPU context into host CPU RAM and safely detaching `/dev/nvidia*` device handles.
6. **runsc Checkpoint:** Captures the container snapshot via `runsc checkpoint`.
7. **Stream to S3:** Compresses and streams the checkpoint archive to S3.
8. **Save BuildDescriptor to Snapshot Table:** Records the S3 archive URI, size, sha256, and `build_descriptor` JSON in `airuntime_snapshots`.

On resume, after the standard GPU re-attachment, `POST /wake_up` re-allocates the KV cache and `POST /resume` re-enables request processing.

---

### Standard Resume Flow

When a user triggers Resume (`POST .../airuntimes/{id}/resume`), all workloads follow the same standardized flow:

1. **User Request & Validation:**
   The customer calls `POST /api/v1/orgs/{org_id}/projects/{project_id}/airuntimes/{id}/resume`. `airuntime-service` checks permissions, verifies the runtime is in `Paused` phase, and loads the active snapshot record (object storage URI, sha256 checksum, size, and `build_descriptor`).
2. **Compatibility Check & GPU Reservation:**
   `airuntime-service` compares the snapshot's `build_descriptor` with regional inventory to ensure an identical GPU card (matching GPU model, NVIDIA driver version, and `runsc` build) is available. It reserves the GPU via inventory and transitions runtime phase to `Resuming`.
3. **Restore Pod Spec Reconstruction (CSI Gate & gVisor Annotation):**
   `airuntime-service` reconstructs the pod spec for restore
   - **gVisor Restore Annotation:** Injects `dev.gvisor.internal.restore.host-image-path: <scratch-root>/<snapshot_id>/checkpoint` under `metadata.annotations`.
   - **Checkpoint CSI Gate Volume (`ckpt-gate`):** Adds an ephemeral-inline volume to `spec.volumes` using driver `checkpoint.csi.neev.io`:
     ```yaml
     volumes:
     - name: ckpt-gate
       csi:
         driver: checkpoint.csi.neev.io
         volumeAttributes:
           objectRef: s3://airuntime-snapshots/<namespace>/<runtime_id>/<snapshot_id>.tar.zst
           sha256: <recorded-sha256>
           restoreId: <snapshot_id>
     ```
   - Patches the `AIRuntime` CR with the reconstructed pod spec and sets `spec.restore: true`.
4. **Scheduling & CSI Checkpoint Download:**
   `airuntime-operator` creates the restore pod on the reserved GPU node. Before calling the container runtime to create the container, the Checkpoint CSI driver downloads the snapshot from S3 onto the node's host path (`<scratch-root>/<snapshot_id>/checkpoint/`) and verifies its sha256 checksum.
5. **runsc Restore:**
   `runsc restore` starts the container directly from the downloaded checkpoint files on the host path.
6. **CUDA Re-attachment (`sandbox-sr-operator`):**
   Executes `cuda-checkpoint --action restore` (re-attaches the physical GPU and restores GPU memory) and `cuda-checkpoint --action unlock` (unfreezes execution threads).
7. **vLLM Wake & Resume (vLLM only):**
   - Calls `POST /wake_up` to re-allocate the KV cache in GPU memory.
   - Calls `POST /resume` to re-enable request handling.
8. **Health Check, Return to Service & Cleanup:**
   - The container's readiness probe returns HTTP 200 OK.
   - `airuntime-operator` marks the pod Ready and re-attaches it to the Service endpoints.
   - `airuntime-service` updates status to `Running`, emits `RESUME` to billing, deletes the snapshot archive from S3, and deletes the snapshot record from the database.

#### Resume Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor U as Customer (console)
    participant S as airuntime-service
    participant K as Kubernetes API Server
    participant O as airuntime-operator
    participant A as sandbox-sr-operator<br/>(sandbox-snapshot-agent on GPU node)
    participant B as Object storage<br/>(airuntime-snapshots)

    U->>S: POST .../airuntimes/{id}/resume
    S->>S: validate, Paused → Resuming, check build_descriptor
    S->>S: reserve GPU, build restore spec (CSI gate + gVisor annotation)
    S->>K: patch AIRuntime (spec.restore = true, rebuilt pod spec)
    S-->>U: 202 Resuming
    O->>K: watch AIRuntime (spec.restore = true)
    O->>K: schedule restore pod with CSI volume
    Note over A: Checkpoint CSI driver downloads snapshot before container creation
    A->>B: download snapshot from S3 onto host path
    Note over A: Executes restore operations on worker node container
    A->>A: runsc restore (cuda-checkpoint)
    opt vLLM Workload
        A->>A: POST /wake_up and POST /resume
    end
    A->>A: health check passes (200 OK)
    O->>O: pod ready, restore serving endpoints
    O->>K: update AIRuntime phase Running
    S->>K: watch / status sync sees Running
    S->>S: RESUME to billing, audit
    S->>B: delete snapshot from S3
    S->>S: delete snapshot record
```

---

### API

Pause and resume are two actions on an AIRuntime. Neither takes a request body; the
runtime is named by the path. Both are asynchronous: they return `202` with the runtime
in its transitional status, and the customer follows progress with
`GET .../airuntimes/{airuntime_id}`.

Errors use the standard `ErrorResponse` body:

```json
{ "code": "invalid_status", "message": "The GPU Instance must be Running to pause." }
```

The AIRuntime status enum gains `Pausing`, `Paused` and `Resuming`. `AIRuntimeResponse`
gains one field, `lastOperationError`, set when the last pause or resume did not
complete and cleared by the next successful one:

```json
"lastOperationError": {
  "operation": "pause",
  "code": "gpu_memory_exceeds_threshold",
  "message": "Active GPU memory is above the 5 GB pause limit. The runtime is still running. Stop it to release the GPU."
}
```

#### Pause

**Request**

```
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause
```

No request body.

**Responses**

- **`202 Accepted`**: the pause has started. Body: `AIRuntimeResponse`.

  ```json
  {
    "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
    "name": "my-vllm-runtime",
    "region": "as-south-1",
    "status": "Pausing",
    "reason": null,
    "lastOperationError": null
  }
  ```

- **`400 invalid_status`**: the runtime is not `Running`. Body: `ErrorResponse`.
- **`400 pause_not_supported`**: the runtime is not eligible, for example a reserved or
  spot plan, or not a gVisor runtime. Body: `ErrorResponse`.
- **`401 unauthorized`**, **`404 not_found`**, **`500 internal_server_error`**: as for
  every AIRuntime API. Body: `ErrorResponse`.

**Result, seen on `GET`**

- **Paused**: `status: "Paused"`. The GPU is released and compute billing has stopped.
- **Refused by the threshold**: `status: "Running"`, with `lastOperationError.code`
  `gpu_memory_exceeds_threshold`. The runtime was never frozen and keeps serving.
- **Failed**: `status: "Running"`, with `lastOperationError.code`
  `insufficient_memory_headroom` or `pause_failed`. The runtime was rolled back and
  keeps serving.

The threshold is reported on `GET`, not as a `400` on the `POST`, because GPU memory is
measured on the node after the pre-pause step (for vLLM, after the engine sleeps).

#### Resume

**Request**

```
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume
```

No request body.

**Responses**

- **`202 Accepted`**: a matching GPU is reserved and the restore has started. Body:
  `AIRuntimeResponse`.

  ```json
  {
    "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
    "name": "my-vllm-runtime",
    "region": "as-south-1",
    "status": "Resuming",
    "reason": null,
    "lastOperationError": null
  }
  ```

- **`400 invalid_status`**: the runtime is not `Paused`. Body: `ErrorResponse`.
- **`400 snapshot_incompatible`**: no node in the region has the GPU model, driver and
  `runsc` version the snapshot was taken on. Body: `ErrorResponse`.
- **`400 insufficient_resources`**: no matching GPU is free right now. The runtime stays
  `Paused` and can be resumed later. Body: `ErrorResponse`.
- **`401 unauthorized`**, **`404 not_found`**, **`500 internal_server_error`**: as for
  every AIRuntime API. Body: `ErrorResponse`.

**Result, seen on `GET`**

- **Running**: `status: "Running"`. The workload continues from the saved snapshot and
  compute billing has restarted.
- **Failed**: `status: "Paused"`, with `lastOperationError.code` `resume_failed`. The
  GPU is released, the snapshot is kept, and resume can be retried.

---

### Database Schema

Snapshot records are tracked in `airuntime_snapshots`:

```sql
CREATE TABLE airuntime_snapshots (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    airuntime_id UUID NOT NULL REFERENCES airuntimes(id) ON DELETE CASCADE,
    storage_uri TEXT NOT NULL,
    size_bytes BIGINT NOT NULL,
    sha256 TEXT NOT NULL,
    build_descriptor JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_airuntime_snapshots_airuntime_id ON airuntime_snapshots(airuntime_id);
```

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

- **Strict 5 GB VRAM Threshold (v1):** Workloads with active VRAM > 5 GB cannot be paused in v1. With current upload speeds of ~40 MB/s (~2.4 GB/min), capping snapshots at 5 GB ensures upload times complete within ~2 minutes. Workloads exceeding 5 GB are rejected for pause, and users are advised to stop if they wish to release compute.
- **Standard Flow Consistency:** Eliminating framework-specific hooks ensures a simple, robust infrastructure layer, at the expense of requiring distributed inference engines to be quiesced or cold-started.
- **Streaming Checkpoints to S3:** Allows resuming on any matching GPU in the region, but requires network transfer on every resume.

---

### Open Questions

- **Traffic-Driven Auto-Resume (Scale-from-Zero):** Should the platform support buffering incoming HTTP requests at the ingress gateway and automatically triggering runtime resume when traffic hits a paused service, or should resume remain strictly an explicit API/console action?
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
