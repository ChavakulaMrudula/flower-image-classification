# RFC: AIRuntime GPU Pause and Resume (Phase 1: Standard Flow)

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
- Single, uniform standard flow across all workloads without framework-specific
  branching logic in the node reconciler.
- In Phase 1, if active GPU memory exceeds the configured threshold at pause time,
  the platform does not take a multi-gigabyte CUDA checkpoint. Instead of destroying
  user state by forcing a stop, the pause request is rejected and acknowledges to the user
  that the runtime cannot be paused (`gpu_memory_exceeds_threshold`), leaving the runtime
  safely running and advising them to explicitly stop if they wish to release compute.
- Once resumed, the saved snapshot is deleted and the workload continues running.

## Non-Goals

- Resuming a paused runtime into a different workload or template. A snapshot can
  be restored only into the same runtime, with the same template, that it was taken from.
- Resuming on a different GPU model or driver version, or in a different region.
- Resuming automatically when traffic arrives at a paused runtime.
- Framework-specific branching (e.g. bespoke endpoint polling for vLLM, Triton, or PyTorch)
  inside the core infrastructure agent.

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
  the Phase 1 threshold, suspends GPU processes with `cuda-checkpoint`, takes the container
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
2. **On-Demand Billing Plan:** It must be on an active on-demand billing plan.
3. **Attached Network Storage:** If a persistent network volume is attached to the runtime, it remains bound to that runtime while paused and is safely re-attached upon resume.

---

### Pause Flow

The pause flow executes sequentially across the control plane, operator, and node agent:

1. **airuntime-service (Control Plane):** When the user triggers Pause via the API (`POST .../pause`), the service verifies that the runtime is running and pausable. It then updates the Kubernetes cluster by patching the `AIRuntime` custom resource (`AIRuntime` CR) with `spec.paused: true`.
2. **airuntime-operator (Data Plane):** The operator watches the `AIRuntime` CR. Upon detecting `spec.paused: true`, it inspects the running pod's details (node name, container ID, and memory limits) and creates a `SnapshotJob` CR in the Kubernetes API server.
3. **sandbox-snapshot-agent (`sandbox-sr-operator` DaemonSet):** Reconciles the `SnapshotJob` on the GPU node using the **Standard Pause Flow**:
   - **Pre-check & GPU VRAM Threshold Check:** Inspects active GPU VRAM usage.
     - **If VRAM > Threshold:** Aborts snapshot capture. Does **not** take a CUDA checkpoint. Marks `SnapshotJob` as `Failed` (or `Rejected`) with reason `gpu_memory_exceeds_threshold`. The platform acknowledges to the user that the runtime **cannot be paused** (leaving the container running without data loss, or allowing the user to explicitly stop it if they wish to release compute).
     - **If VRAM ≤ Threshold:** Proceeds with snapshot capture.
   - **Freeze Container:** Halts container cgroups processes to prevent filesystem and memory drift.
   - **CUDA Detach:** Executes `cuda-checkpoint` to safely detach `/dev/nvidia*` device handles and suspend remaining CUDA state.
   - **runsc Checkpoint:** Captures CPU process memory into a local snapshot directory (~120 MB to <500 MB in seconds).
   - **Stream to S3:** Compresses and uploads the checkpoint directly to S3 (`airuntime-snapshots` bucket), then marks `SnapshotJob` as `Ready`.
4. **airuntime-operator & airuntime-service:**
   - If `Ready`: Deletes the pod and releases GPU claim. Sets runtime phase to `Paused`. Billing freezes compute charge to $0.00.
   - If `gpu_memory_exceeds_threshold`: Pod remains running, `spec.paused` is cleared, and runtime returns to `Running` with a warning condition. The user receives an explicit acknowledgment (`400 gpu_memory_exceeds_threshold` / console alert) that pause cannot proceed because active VRAM exceeds the threshold, prompting them to explicitly stop if they wish to terminate compute billing.

#### Sequence

```mermaid
sequenceDiagram
    autonumber
    actor U as Customer (console)
    participant S as airuntime-service
    participant O as airuntime-operator
    participant A as sandbox-snapshot-agent<br/>(GPU node)
    participant B as Object storage<br/>(airuntime-snapshots)

    U->>S: POST .../airuntimes/{id}/pause
    S->>S: validate, Running → Pausing, create snapshot record
    S->>O: spec.paused = true
    S-->>U: 202 Pausing
    O->>O: serving condition false (pod leaves Service)
    O->>A: create SnapshotJob
    A->>A: pre-check memory, GPU VRAM, scratch disk
    alt GPU VRAM ≤ Threshold (Standard Flow)
        A->>A: freeze container
        A->>A: runsc checkpoint (cuda-checkpoint)
        A->>B: compressed multipart upload + sha256
        A->>O: SnapshotJob Ready (location, size, sha256, GPU facts)
        O->>O: delete pod and GPU claim, phase Paused
        O->>S: status sync sees Paused
        S->>S: save checkpoint details, release GPU reservation
        S->>S: PAUSE to billing, audit
    else GPU VRAM > Threshold (Acknowledge Cannot Pause)
        A->>O: SnapshotJob Failed (gpu_memory_exceeds_threshold)
        O->>O: restore serving condition, unpause pod
        O->>S: status sync sees Running + PauseFailed
        S->>S: delete snapshot record
        S-->>U: Alert: Active VRAM exceeds threshold - cannot pause, stop to release compute
    end
```

---

### Implementation Plan: Unified Standard Flow

In accordance with architectural principles, the system implements **zero workload-specific branching** inside the node agent:
- No custom endpoints for vLLM, Triton, PyTorch, or Jupyter in `sandbox-sr-operator`.
- All containers follow the same uniform standard lifecycle.

#### Declarative `SnapshotJob` Spec

The `SnapshotJob` CR contains only generic, container-level execution parameters:

```yaml
apiVersion: sandbox.neevcloud.com/v1alpha1
kind: SnapshotJob
metadata:
  name: sj-airuntime-123
  namespace: org-proj-default
spec:
  nodeName: "stg-nc-workload1-worker-3"  # Target GPU node executing the capture
  podName: "airuntime-xyz"
  containerID: "containerd://..."
  vramThresholdMB: 1024                  # Max allowed active VRAM (e.g. 1024 MB)
```

#### Standard Pause Flow (Executed by `sandbox-sr-operator`)

1. **Pre-checks & Threshold Check:**
   `sandbox-sr-operator` verifies node scratch disk space and queries current GPU VRAM utilization for the container.
   - **If VRAM > `vramThresholdMB`:**
     - The operator does **not** take a CUDA checkpoint.
     - Sets `status.phase = Failed` (or `Skipped`) with reason `gpu_memory_exceeds_threshold`.
     - The platform aborts the pause capture, leaves the container running safely, and acknowledges to the user via API / UI (`400 gpu_memory_exceeds_threshold`) that pause cannot be performed. If the user desires to release compute billing regardless of in-memory state, they can explicitly perform a standard `Stop`.
   - **If VRAM ≤ `vramThresholdMB`:**
     - The operator continues with step 2.
2. **Freeze Container:**
   Pauses all threads in the container cgroup to prevent state modification during capture.
3. **CUDA Detach:**
   Runs `cuda-checkpoint` to safely detach `/dev/nvidia*` device handles and save minimal residual driver state into host RAM.
4. **runsc Checkpoint:**
   Executes `runsc checkpoint` to dump container memory and CPU state to local scratch space (~120 MB in ~1.8 seconds).
5. **Stream to S3:**
   Compresses snapshot files with `zstd` and streams directly to S3 bucket `airuntime-snapshots`. Marks `SnapshotJob` as `Ready`.

---

### Technical Context: The vLLM TCPStore Issue & Sleep Flow

During early exploration and proof-of-concept tests with vLLM, running a naive checkpoint without quiescing the distributed engine produced an issue:
- **The TCPStore Error:** vLLM initializes PyTorch Distributed / Ray / NCCL communication backends. When `runsc checkpoint` paused the container without draining in-flight requests or detaching network sockets, restore attempts failed with a `TCPStore` error (`Connection reset by peer`, broken socket pipe, or timeout communicating with the rendezvous worker).
- **The Workload-Specific Workaround:** In earlier PoC iterations, calling vLLM's internal `/pause` and `/sleep?level=2` endpoints drained requests and released weights/KV cache before checkpointing, avoiding socket and VRAM conflicts.
- **Why It Is Not Used in Phase 1:**
  Building specialized HTTP adapters or application-specific sleep/wake hooks into the core infrastructure agent creates tight coupling, maintenance overhead, and reliability risks across diverse workloads.
  Instead, Phase 1 strictly enforces the **Generic VRAM Threshold**:
  - Workloads that maintain active, heavy GPU state (> threshold) or unquiesced distributed state are simply stopped rather than paused.
  - Workloads operating under the VRAM threshold pause and resume via the uniform standard path.

---

### Standard Resume Flow

When a user triggers Resume (`POST .../airuntimes/{id}/resume`), all workloads follow the same standardized flow:

1. **Compatibility Check:**
   `airuntime-service` checks the snapshot's `BuildDescriptor` in the database to ensure the target region has an available GPU with an identical GPU model, driver version, and `runsc` build.
2. **GPU Reservation & Scheduling:**
   `airuntime-service` reserves a matching physical GPU through inventory and sets `spec.restore` on the `AIRuntime` CR. `airuntime-operator` schedules the pod onto the assigned GPU node.
3. **CSI Checkpoint Download:**
   The Checkpoint CSI driver downloads the snapshot from S3 and mounts it into the pod scratch path before container startup. Attached persistent network volumes (PVC) are re-bound.
4. **runsc Restore:**
   `runsc restore` starts the container directly from the mounted checkpoint files.
5. **CUDA Re-attachment:**
   `sandbox-sr-operator` invokes `cuda-checkpoint --action restore` and `--action unlock` to rebind the container's processes to the newly assigned physical GPU.
6. **Health Check & Traffic Restoration:**
   The container's standard readiness probe or health endpoint returns HTTP 200 OK. `airuntime-operator` marks the pod Ready and re-attaches it to the Service endpoints. Status updates to `Running`.

---

### Network Bandwidth & Transfer Speed

To ensure fast pause and resume operations, network throughput between GPU worker nodes and the S3 storage endpoint must be considered:

- **Current Measured Baseline:** Upload speed is currently constrained at ~40 MB/s, causing a 19 GB snapshot to take ~14 minutes to upload. Download speed currently reaches ~108 MB/s.
- **Why Phase 1 Limits VRAM:** Because of the 40 MB/s upload bottleneck, uploading 19 GB+ CUDA snapshots causes prolonged pause times. Capping Phase 1 snapshots to the threshold ensures checkpoints remain small (<500 MB) and upload in seconds.
- **Future Link Upgrade:** Upgrading network links (e.g. 10 Gbps dedicated throughput to S3) will allow larger snapshots in future phases.

---

### Snapshot Compression

`sandbox-sr-operator` streams the checkpoint to S3 without writing a separate compressed archive to disk:
- Checkpoint files are packed with `tar`, compressed with `zstd` across parallel workers, and uploaded via multipart stream.
- **Configurable Settings:** Configured via `SNAPSHOT_COMPRESS_LEVEL` (default: `better`) and `SNAPSHOT_COMPRESS_WORKERS` (default: `8`) in the operator DaemonSet manifest.

---

### API

Pause and resume are exposed as two standard endpoints on an AIRuntime:

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause` | Pauses the runtime. If active GPU memory exceeds the Phase 1 threshold, pause is rejected with `400 gpu_memory_exceeds_threshold`, acknowledging to the user that pause cannot proceed and leaving the runtime running safely. |
| `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume` | Restores the runtime on a matching GPU and continues execution from the saved snapshot. |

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

1. **GPU Compute Billing Freezes Immediately on Pause:**
   - As soon as the `SnapshotJob` completes and the pod is deleted, `airuntime-service` sends `lifecycle_action: "pause"` to `billing-service`.
   - The GPU compute charge drops to **$0.00 immediately**.
2. **Snapshot Storage Billed Without Grace Period:**
   - Once uploaded, snapshot size (`capacity_gb`) is sent to `billing-service` (`product_id: "storage"`, `storage_type: "snapshot"`, `lifecycle_action: "create"`).
   - Storage is billed hourly while the snapshot exists.
3. **Billing when Pause is Rejected (VRAM > Threshold):**
   - The runtime remains in `Running` status; normal compute billing continues unchanged since workload execution was not interrupted.
4. **Billing on Resume:**
   - Compute charges resume only after the new pod is running and healthy. The snapshot is deleted from S3, terminating snapshot storage charges.

---

### Security and Tenancy

- **Encryption:** Snapshots are encrypted at rest (S3 SSE) and in transit (TLS).
- **Tenant Isolation:** Snapshots are strictly scoped to their organization, project, and region.
- **Access Control:** Only authenticated, authorized users with access to the runtime can trigger pause or resume.
- **Audit Logging:** Every lifecycle transition is recorded in the platform audit log.

---

### Trade-offs

- **Strict VRAM Threshold (Phase 1):** Workloads with active, heavy VRAM state (> 1 GB) cannot be paused in Phase 1 and are stopped instead. This prevents 14+ minute snapshot upload delays over 40 MB/s links.
- **Standard Flow Consistency:** Eliminating framework-specific hooks ensures a simple, robust infrastructure layer, at the expense of requiring distributed inference engines to be quiesced or cold-started.
- **Streaming Checkpoints to S3:** Allows resuming on any matching GPU in the region, but requires network transfer on every resume.

---

### Open Questions

- **Dynamic Bandwidth Upgrades:** When will dedicated 10 Gbps S3 links be available to re-evaluate full VRAM checkpoints for active training workloads?
- **Resume Queueing:** If all matching GPUs are currently allocated during resume, should the request be queued automatically or rejected with `400 insufficient_resources`?
- **Snapshot Retention Policy:** What is the maximum duration a paused snapshot is retained before being flagged for deletion?

---

### Rejected Approaches

| Rejected Approach | Why It Was Rejected |
|---|---|
| **Workload-Specific Operator Hooks** (Custom vLLM / Triton branching) | Rejected per architecture direction: creates fragile coupling between core infrastructure agents and application-layer frameworks. |
| **CPU-Only Snapshot** (Skipping CUDA checkpoint) | Fails with runtime panic (`nvproxy` crash) because running CUDA processes keep `/dev/nvidia*` device handles open. |
| **19 GB+ CUDA Snapshot over 40 MB/s link** | Upload takes 14+ minutes and saturates host memory; rejected in favor of Phase 1 VRAM threshold ceiling. |
| **Same-Card-Only Restore** (Memory without hardware detach) | Binds snapshot to one physical card; cannot resume if that card is busy or fails. |
| **External KV Cache Offload** (LMCache / Redis) | Adds operational overhead of external Redis clusters across regions; reserved for `aimodel` serving. |
| **Storing Weights Only on Node Disk** | Local cache is temporary and lost if the node reboots or the workload resumes on another node. |
