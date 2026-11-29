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
- Users know before pausing whether a runtime can be paused. If it cannot, the pause
  request is rejected with a clear reason, so a paused runtime never turns out to be
  unresumable later.
- Once resumed, the saved snapshot is deleted and the workload continues running.

## Non-Goals

- Resuming a paused runtime into a different workload or template. A snapshot can
  be restored only into the same runtime, with the same template, that it was taken from.
- Resuming on a different GPU model or driver version, or in a different region.
- Resuming automatically when traffic arrives at a paused runtime.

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
  the `sandbox-snapshot-agent` DaemonSet). On pause, its reconciler suspends GPU
  processes with `cuda-checkpoint`, takes the container checkpoint via `runsc`,
  uploads the archive to S3 object storage, and rolls back if any step fails. On
  resume, it restores the GPU state onto the newly allocated card.
- **BuildDescriptor:** A metadata document that records the exact container configuration and hardware environment of the snapshot. It is created in two steps during pause:
  1. **Pod Specs (by `airuntime-service`):** Captures the container image, CPU/memory limits, entrypoint command, and attached volumes.
  2. **Node Hardware (by `sandbox-sr-operator`):** Records the physical GPU model, driver version, GPU count, and `runsc` version.

  **On Resume:** `airuntime-service` inspects this descriptor directly from the database in milliseconds *before* placing any reservations. This ensures the target node has an identical GPU model, driver, and `runsc` version before reserving resources or downloading files from S3.
- **Checkpoint CSI driver** downloads the checkpoint from S3 object storage
  and mounts it to the restored pod on the assigned node before the container starts.

Before taking the checkpoint, NVIDIA `cuda-checkpoint` suspends active CUDA
processes and copies GPU memory into host RAM. This closes open GPU driver
handles, allowing the runtime to resume on any available GPU of the same model.

The platform supports two snapshot strategies:
- **Full Snapshot:** Captures the complete GPU memory into the checkpoint. This
  serves as the default for standard workloads (e.g., PyTorch training, Triton)
  without requiring application-level modifications.
- **Light Snapshot:** Optimizes vLLM workloads by putting the engine to sleep (level 2).
  Excluding model weights and temporary KV cache from the checkpoint keeps
  the archive small (<500 MB), and weights are quickly reloaded from local cache upon resume.

The lifecycle consists of two separate phases:
1. **Pause Phase (Upload to S3):** When a user requests pause, `airuntime-operator` creates a `SnapshotJob` CR, and `sandbox-sr-operator` on the running GPU node captures the memory state and uploads it to S3 object storage. Once uploaded, the pod is deleted and the GPU is released.
2. **Resume Phase (Download from S3 via CSI Driver):** Later, when the user requests resume, `airuntime-service` reserves a compatible GPU, and `airuntime-operator` rebuilds the pod on the target node. The **Checkpoint CSI driver** then downloads the checkpoint from S3 and mounts it before the container starts, allowing `runsc restore` to resume the workload.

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
            AG -->|"1. cuda-checkpoint<br/>(Suspend CUDA & copy VRAM to RAM)"| P1["Source Pod"]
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

### Pause Flow

A pause runs through four steps in order:

1. **airuntime-service (Control Plane):** When the user triggers Pause via the API (`POST .../pause`), the service verifies that the runtime is running and pausable. It then updates the Kubernetes cluster by patching the `AIRuntime` custom resource (`AIRuntime` CR) with `spec.paused: true`.
2. **airuntime-operator (Data Plane):** The operator continuously watches the `AIRuntime` CR via the Kubernetes API server. Upon detecting `spec.paused: true`, it inspects the running pod's details (node name, container ID, and memory limits) and creates a `SnapshotJob` CR in the Kubernetes API server.
3. **sandbox-snapshot-agent (`sandbox-sr-operator` DaemonSet):** Running as a DaemonSet on every GPU worker node, the agent watches the Kubernetes API server for `SnapshotJob` CRs . Once it detects the job, it immediately reconciles it locally:
   - First, freezes the container so nothing writes to disk during the capture.
   - Invokes `cuda-checkpoint` to suspend active CUDA processes and copy GPU VRAM into host RAM, closing GPU driver handles so the container is fully detached from the physical card.
   - Executes `runsc checkpoint` to dump the CPU state and memory pages into a local snapshot directory.
   - Compresses the snapshot and streams it directly to S3 object storage (`airuntime-snapshots` bucket), then marks the `SnapshotJob` status as `Ready`.
4. **airuntime-operator & airuntime-service:** Once the `SnapshotJob` completes (`Ready`), `airuntime-operator` deletes the pod , and `airuntime-service` updates status to `Paused`.

#### Sequence

The sequence below applies to every pausable runtime. For vLLM, the engine steps shown in
its own section run before the freeze.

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
    A->>A: pre-check memory, GPU memory, scratch disk
    A->>A: freeze container
    A->>A: runsc checkpoint (cuda-checkpoint)
    A->>B: compressed multipart upload + sha256
    A->>O: SnapshotJob Ready (location, size, sha256, GPU facts)
    O->>O: delete pod and GPU claim, phase Paused
    O->>S: status sync sees Paused
    S->>S: save checkpoint details, release GPU reservation
    S->>S: PAUSE to billing, audit
```

### Workload Snapshot Strategies & Lifecycle

The platform determines the snapshot capture and resume strategy declaratively based on the workload type:

#### Snapshot Execution Strategy

The node agent does not guess how to handle a container. Instead, `airuntime-operator` declaratively injects the snapshot profile and parameters directly into the `SnapshotJob` CR spec:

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
  profile: "vllm"                        # Workload Profile: "vllm" or "standard"
  vllmPort: 8000                         # vLLM internal control port (vllm profile only)
```

`sandbox-sr-operator` inspects `spec.profile` and executes the dedicated workflow below:

---

#### 1. vLLM Workload Flow (Lightweight Snapshot)

vLLM GPU memory consists almost entirely of model weights and temporary KV cache. Instead of copying massive weights to disk, vLLM clears its memory before checkpointing:

1. **Pre-checks:** `sandbox-sr-operator` verifies the pod has required memory headroom and the host node has enough scratch disk space.
2. **Drain & Pause Engine:** The operator notifies the vLLM engine via `vllmPort` to stop accepting new requests and complete in-flight tokens.
3. **Release VRAM (Sleep Level 2):** Calls vLLM's sleep endpoint (`/sleep?level=2`). vLLM releases all model weights and discards temporary KV cache, dropping active GPU VRAM to under 500 MB.
4. **Freeze Container:** Halts all container processes and threads.
5. **CUDA Detach:** `cuda-checkpoint` pauses active GPU tasks, saves the small remaining CUDA driver context to host RAM, and cleanly detaches `/dev/nvidia*` device handles.
6. **runsc Checkpoint:** Takes a fast, lightweight memory snapshot via `runsc checkpoint` (<500 MB).
7. **Stream to S3:** Streams the compressed archive directly to `s3://airuntime-snapshots/...` and marks the `SnapshotJob` status `Ready`.
8. **Teardown & Release GPU:** `airuntime-operator` terminates the pod, releasing the physical GPU back to the cluster.

---

#### 2. Standard Workload Flow (PyTorch, TensorFlow, Triton, Jupyter)

For general AI training and fine-tuning workloads, in-memory states (model parameters, optimizer momentum, gradients) cannot be discarded and must be preserved:

1. **Pre-checks:** Confirms host node RAM and scratch disk can absorb the container's working set plus GPU VRAM without causing an Out-Of-Memory (OOM) error.
2. **Freeze Container:** Halts all user processes and training loops.
3. **CUDA Suspension & VRAM Transfer:** `cuda-checkpoint` pauses GPU execution, transfers all allocated GPU VRAM across the PCIe bus into host RAM, and detaches the physical GPU driver handles.
4. **runsc Checkpoint:** Captures the full memory state (CPU memory + evacuated GPU VRAM) via `runsc checkpoint`.
5. **Stream to S3:** Compresses the full checkpoint with zstd and streams it to S3 object storage with sha256 checksum validation.
6. **Teardown & Release GPU:** Marks `SnapshotJob` as `Ready` so `airuntime-operator` can delete the pod and release the physical GPU.

---

#### How `sandbox-sr-operator` Reports Completion

Once the snapshot archive finishes uploading to S3:
- Injects node hardware facts into `build_descriptor` (GPU model, driver version, GPU count, and `runsc` build).
- Records `storage_uri`, archive size in bytes, and sha256 checksum on `SnapshotJob.status`.
- Sets `status.phase = Ready`, signaling `airuntime-operator` to release compute resources.

### Model Weight Sources for vLLM and Triton vLLM

The light snapshot leaves the model weights out of the checkpoint, so on resume they are loaded again from a durable copy. There are two sources. `airuntime-service` picks one at pause and records it in the `BuildDescriptor` (source, model ID, revision or path, and a hash of the weight files). If neither source applies, the runtime is paused with a full snapshot instead, so a paused runtime never depends on weights that cannot be found.

| Source | Used when |
|---|---|
| **Approach 1: S3 (`validated-models`)** | The model is a catalog model and is `ready` in the region's `validated-models` bucket |
| **Approach 2: Network volume (PVC)** | The model was loaded from a path under the runtime's volume mount (`$NEEV_WORKSPACE_DIR`, `/data` by default) |

Triton with the vLLM backend uses the light snapshot only through one of these sources. It frees and reloads the model with Triton's model control API (Triton runs with `--model-control-mode=explicit`), because vLLM's sleep and wake endpoints are not available inside Triton. Otherwise Triton uses the standard flow.

#### Approach 1: Download from S3 (`validated-models`)

The weights come from aimodels-service's `validated-models` bucket, the regional S3 bucket of catalog models filled by the hydrator. The node cache on the GPU node holds a local copy for fast reloads.

**Pause**
- **vLLM:** the light snapshot flow above (pause engine, sleep level 2, freeze, `cuda-checkpoint`, `runsc checkpoint`, upload). `sandbox-sr-operator` records the model ID, revision and weight hash.
- **Triton vLLM:** `sandbox-sr-operator` lists the loaded models (`POST /v2/repository/index`), unloads each one (`POST /v2/repository/models/<model>/unload`) to free GPU memory, records the models with their revision and weight hash, then freezes, runs `cuda-checkpoint` and `runsc checkpoint`, and uploads.

**Resume**
- **Scheduling:** `airuntime-service` prefers a matching node whose node cache already holds the same revision. If none is free, it picks any matching node, and the weights are downloaded from `validated-models` into that node's cache before the container starts.
- **vLLM:** `cuda-checkpoint` restore, then wake the weights, `reload_weights` from the node cache, wake the KV cache, reset the prefix cache and resume the engine.
- **Triton vLLM:** `cuda-checkpoint` restore, then load each recorded model again (`POST /v2/repository/models/<model>/load`) from the node cache, and wait for `/v2/health/ready` before returning to service.

**Drawbacks**
- **Catalog models only.** A model that is not in `validated-models` cannot use this source.
- **One revision only.** The hydrator keeps only the latest revision of each model. Revision pinning, and keeping a revision while a paused runtime needs it, are required so resume loads the same weights the snapshot was taken with.
- **Slow without the node cache.** On today's 1 Gbps network a 15 GB model takes about 2.5 minutes to download from S3, against seconds from the node's local disk.
- **The node cache is new work.** The node-level cache and the record of which models each node holds do not exist yet and must be built for the "prefer a cached node" step.
- **Triton vLLM is not tested.** Unloading and loading through Triton's model control API needs a PoC on another card.

#### Approach 2: Network volume (PVC)

The weights are files on the runtime's own network volume. Our vLLM and Triton vLLM templates already put the Hugging Face cache (`HF_HOME`) and Triton's model repository (`$NEEV_WORKSPACE_DIR/triton/models`) on the volume, so models downloaded with the default settings land there. The volume stays when the pod is deleted and is attached again on resume.

**Pause**
- **vLLM:** the light snapshot flow above. `sandbox-sr-operator` checks that the model path is under `$NEEV_WORKSPACE_DIR` and records the path and weight hash.
- **Triton vLLM:** the same unload steps as in Approach 1, after checking that the model repository and the weights its `model.json` points to are under `$NEEV_WORKSPACE_DIR`. The paths and weight hashes are recorded.

**Resume**
- **Scheduling:** any matching node. No weight download is needed, because the volume is attached to the restored pod.
- **vLLM:** `cuda-checkpoint` restore, then wake the weights, `reload_weights` from the volume path, wake the KV cache, reset the prefix cache and resume the engine.
- **Triton vLLM:** `cuda-checkpoint` restore, then load each recorded model again from `$NEEV_WORKSPACE_DIR/triton/models`, and wait for `/v2/health/ready` before returning to service.
- **Hash check:** before reloading, the weight hash is compared with the one recorded at pause. A mismatch fails the resume with `400 model_weights_unavailable`.

**Drawbacks**
- **Slower reload.** The volume is network storage, so on today's 1 Gbps network a 15 GB model takes about 2–3 minutes to reload on every resume, against seconds from the node's local disk.
- **Uses the customer's storage.** Large models take volume space and can go past the 100 GB free tier.
- **Slow first start.** The first start downloads the model from Hugging Face onto the volume.
- **One copy per customer.** Every customer stores their own copy of the same model.
- **Shared storage load.** Many runtimes resuming at once compete for the same Ceph storage.
- **Files can change while running.** The customer can replace the model files after they were loaded, which the hash check catches at resume.
- **Triton vLLM is not tested.** Unloading and loading through Triton's model control API needs a PoC on another card.


### Resume flow and scheduling

1. **User Request & Validation:** The user triggers Resume (`POST .../airuntimes/{id}/resume`). `airuntime-service` checks user permissions and verifies the runtime is `Paused`.
2. **Compatibility check:** `airuntime-service` checks the snapshot's `BuildDescriptor` in the database to confirm a matching node exists (same GPU model, driver version, and `runsc` build). If incompatible, the request is rejected with `400 snapshot_incompatible`.
3. **GPU Reservation:** `airuntime-service` reserves a matching GPU via inventory (preferring the node it was paused on), updates status to `Resuming`, and sets `spec.restore` on the `AIRuntime` CR.
4. **Pod Creation & Checkpoint Delivery:** `airuntime-operator` schedules the restored pod onto the reserved node. Before the container starts, both the checkpoint and model weights are downloaded onto the node:
   - **Model weights (vLLM only):** If the node cache does not have them, the validated model weights are downloaded into the node cache before container start.
   - **Checkpoint:** The Checkpoint CSI driver downloads the checkpoint from S3, verifies its sha256, and mounts it before container start.

   `runsc restore` then starts the container from the mounted checkpoint.
5. **GPU State Restoration & Workload Resume:**
   Once `runsc restore` starts the container processes in memory, `sandbox-sr-operator` on the target GPU node reconnects them to the newly allocated GPU:
   - **Standard Workloads (PyTorch, TensorFlow, Triton, Jupyter):**
     - `sandbox-sr-operator` restores the saved GPU memory from host RAM directly into physical GPU VRAM and unlocks the processes, allowing the workload to continue execution immediately.
   - **vLLM Workloads:**
     1. **Restore GPU Connection:** `sandbox-sr-operator` runs `cuda-checkpoint --action restore` to reconnect the container to the newly allocated GPU.
     2. **Wake Up & Reload Weights:** Wakes the vLLM engine from sleep mode and reloads model weights directly from the local node cache into GPU memory in under 1 second.
     3. **Resume Engine:** Resumes the vLLM scheduler so the model immediately starts answering inference queries.
6. **Return to Service:** Once the pod `/health` endpoint returns 200 OK, `airuntime-operator` reconnects the pod to Service endpoints to receive traffic, and `airuntime-service` sets status to `Running`.

### Network Bandwidth & Transfer Speed

To make pause and resume fast for larger workloads (such as 19 GB–40 GB full snapshots), the network link limit between the GPU worker nodes and the S3 storage endpoint must be increased:

- **Current Measured Baseline:** Upload speed is currently constrained at ~40 MB/s, causing a 19 GB snapshot to take several minutes to upload. Download speed currently reaches ~108 MB/s.
- **Link Speed Upgrade:** Upgrading the network link limit (e.g., to 10 Gbps dedicated throughput to S3) will make snapshot uploads and downloads significantly faster, drastically reducing pause hold times and accelerating workload resume.

### Snapshot Compression

The checkpoint is never written to disk a second time in compressed form. `sandbox-sr-operator` streams it: the checkpoint files are joined with tar, compressed with zstd by several workers in parallel, cut into parts, and several parts are uploaded to S3 at the same time.

- **How the level works:** a higher zstd level searches harder for repeated data, so the snapshot gets smaller but compression uses more CPU. The slowest step of the stream sets the pause time.
- **Why a stronger level today:** the network uploads at ~40 MB/s, while 8 zstd workers compress far faster than that even at the `better` level. The network is the bottleneck, so every GB saved by compression is about 25 seconds less upload. An 18.3 GB vLLM checkpoint was 16.3 GB at `fastest` and ~13 GB at `default`. `better` is expected to be slightly smaller than `default` and is to be measured.
- **Settings:** the level is set with `SNAPSHOT_COMPRESS_LEVEL` (`fastest`, `default`, `better` or `best`) and the workers with `SNAPSHOT_COMPRESS_WORKERS`, in the `sandbox-sr-operator` manifest, so it can be changed without a code change. The platform uses `better` with 8 workers, against zstd's default level with 4 workers before.
- **After the network upgrade:** at 10–25 Gbps the network can outrun the compressor. The level is then lowered to `default` or `fastest`, or workers are added if the node has spare CPU.
- **Not used:** `best`, because model weights barely compress and the extra CPU gains almost nothing; and `runsc --compression`, which runs on a single core and merges the checkpoint into one file, turning off direct writes and bringing back the risk of running out of host memory.

### API

Pause and resume are two new actions on an AIRuntime:

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause` | Saves the runtime's memory, including GPU memory, releases the GPU and stops compute billing |
| `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume` | Restores the runtime on a free GPU of the same model and continues from where it was paused |

### Database Schema

A new table, `airuntime_snapshots`, is added to the `airuntime-service` database via standard migration to store snapshot metadata:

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

- **Automatic Cleanup (`ON DELETE CASCADE`):** Connects the snapshot directly to its AIRuntime. When a customer deletes the AIRuntime, the database automatically deletes its snapshot too, preventing leftover records.
- **Fast Resume Compatibility Checks:** The `build_descriptor` JSONB column stores container specifications and GPU hardware details (GPU model, driver version, `runsc` version). On resume, `airuntime-service` inspects this column directly in milliseconds before placing reservations, eliminating any need to download snapshots from S3 upfront.

### Billing

Billing transitions occur in strict order across GPU compute, snapshot storage, and attached volumes:

1. **GPU Compute Billing Pauses Immediately:**
   - As soon as the `SnapshotJob` completes and the pod is deleted, `airuntime-service` sends a subscription event with `lifecycle_action: "pause"` to `billing-service`.
   - The GPU compute charge drops to **$0.00 immediately**. Compute billing remains frozen for the entire duration the runtime is paused.
2. **Snapshot Storage Billed from the Moment It Is Captured (No Grace Period):**
   - The moment the snapshot upload to S3 completes, `airuntime-service` extracts its size in gigabytes (`capacity_gb` from `SnapshotJob.status.sizeBytes`) and sends a storage event to `billing-service` (`product_id: "storage"`, `storage_type: "snapshot"`, `lifecycle_action: "create"`).
   - Storage usage is recorded on an hourly basis from the minute it is captured until it is deleted upon resume or runtime deletion.
3. **Attached Volumes (PVC):**
   - Persistent network volumes retain customer data and continue normal storage billing while paused.
4. **Billing on Resume:**
   - When the user clicks Resume, a `lifecycle_action: "resume"` event is sent to `billing-service` **only after** the new GPU pod is scheduled, running, and passes health checks.
   - Once the workload resumes, the snapshot is deleted from S3, ending the snapshot storage charge immediately.

### Security and tenancy

Snapshots contain customer data (model weights, prompts, and memory context) and follow strict platform security controls:

- **Encryption:** Securely encrypted while stored in S3 (server-side encryption) and during network transfer (TLS).
- **Tenant Isolation:** Every snapshot is strictly scoped by organization, project, and region. It can never be accessed or restored across different projects or organizations.
- **Access Control:** A snapshot can only be restored into its original runtime by authorized users who have permissions to manage that runtime.
- **Audit Logging:** Every action (pause requested, paused, resume requested, resumed, failures, and deletion) is recorded in the platform audit log with the user's identity.


## Trade-offs

- **Host RAM must exceed GPU VRAM (Higher Cost):** During pause, GPU VRAM is copied into host RAM. Even if a workload only needs 16 GB RAM to run, the user must allocate extra RAM (e.g., 64 GB RAM for a 32 GB GPU) so the pod doesn't crash during pause, which increases the hourly plan cost.
- **Full snapshot for standard workloads (PyTorch, TensorFlow, Triton, Jupyter):** Keeps the model and training progress intact, but the snapshot size matches the active GPU memory. When a workload is already using maximum RAM on the node, pausing is safely blocked because there is not enough free RAM to absorb the GPU state.
- **Light snapshot for vLLM (sleep level 2):** Keeps the snapshot tiny (<500 MB) and saves in seconds, but drops the temporary KV cache, resulting in a slower TTFT (Time to First Token) on the first request after resume while it recalculates the prompt.
- **Streaming checkpoints straight to S3.** A runtime can resume on any matching node
  in the region, but every resume downloads the checkpoint from S3, even on the node it
  was paused on, so resume time depends on snapshot size and network speed.

## Open questions

- **Restoring onto a higher-VRAM GPU:** Can a snapshot taken on a 32 GB VRAM GPU (e.g., RTX 5090) be restored onto a larger GPU with 48 GB or 96 GB VRAM (e.g., RTX PRO 6000 or H100), or does CUDA context restore strictly enforce identical GPU hardware models?
- **Resume Queueing vs. Immediate Rejection:** When a user clicks Resume but all GPUs of that model in the region are occupied, should the platform immediately reject the request with `400 insufficient_resources` (requiring manual customer retry), or should it place them into a Resume Queue and automatically restore the pod the moment a matching GPU becomes free?
- **Snapshot Retention & Expiry Policy:** What happens if a customer pauses a workload and abandons their account for 6 months? Do we automatically delete the snapshot after a fixed period (e.g., 14 days or 30 days) after sending an email warning, or keep it indefinitely as long as they have billing balance?

## Rejected approaches

| Rejected Approach | Why It Was Rejected |
|---|---|
| **CPU-Only Snapshot** (Skipping CUDA checkpoint) | Fails with runtime panic (`nvproxy` crash) because running CUDA processes keep `/dev/nvidia*` device handles open. |
| **Same-Card-Only Restore** (Memory without hardware detach) | Binds snapshot to one physical card; cannot resume if that card is busy or fails. |
| **External KV Cache Offload** (LMCache / Redis) | Requires managing external Redis clusters across all regions; LMCache will be used in `aimodel` for serving-level cache sharing instead. |
| **Storing Weights Only on Node Disk** | Local cache is temporary and lost if the node reboots or the workload resumes on another node. |
