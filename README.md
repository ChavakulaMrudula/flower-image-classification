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
2. **airuntime-operator (Data Plane):** The operator continuously watches the `AIRuntime` CR. As soon as it sees `spec.paused: true`, it retrieves the running pod's details (such as node name, container ID, and memory limits) and creates a `SnapshotJob` CR assigned to that pod's GPU node.
3. **sandbox-snapshot-agent (`sandbox-sr-operator` DaemonSet):** Runs on the GPU worker node and reconciles the `SnapshotJob` CR:
   - First, freezes the container so nothing writes to disk during the capture.
   - Invokes `cuda-checkpoint` to suspend active CUDA processes and copy GPU VRAM into host RAM, closing GPU driver handles so the container is fully detached from the physical card.
   - Executes `runsc checkpoint` to dump the CPU state and memory pages into a local snapshot directory.
   - Compresses the snapshot and streams it directly to S3 object storage (`airuntime-snapshots` bucket), then marks the `SnapshotJob` status as `Ready`.
4. **airuntime-operator & airuntime-service:** Once the `SnapshotJob` completes (`Ready`), `airuntime-operator` deletes the pod to release the GPU card, and `airuntime-service` updates status to `Paused`.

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

#### How the snapshot is taken

The snapshot is taken by the sandbox-snapshot-agent on the runtime's GPU node, inside
one SnapshotJob, after airuntime-operator has removed the pod from the Service.

How the snapshot is taken depends on the workload. For vLLM, the engine is put to sleep (level 2) to free model weights and KV cache from GPU memory before checkpointing. For PyTorch, TensorFlow, Triton, Jupyter and Ubuntu-based workloads, the whole GPU memory is captured as it is.

##### vLLM workloads: Sleep, then suspend and checkpoint

The GPU memory of a vLLM runtime consists almost entirely of model weights and KV cache. Before taking the container snapshot:
- **Model weights** already exist on the local node cache and in storage, so they do not need to be saved in the checkpoint.
- **KV cache (in-flight token memory)** is simply dropped on pause. When resumed, vLLM starts with an empty cache and computes tokens as new requests arrive.

1. **Pre-check:** Before touching the workload, `sandbox-sr-operator` confirms on the host node that the pod has sufficient memory headroom and the node has enough scratch disk space. If either check fails, the pause is safely rejected.
2. **Pause Engine:** `sandbox-sr-operator` pauses the vLLM engine, stops accepting new requests, and finishes any in-flight requests.
3. **Free GPU Memory (Sleep Level 2):** Using sleep level 2, vLLM releases the model weights and clears the KV cache from GPU memory, reducing GPU VRAM usage to under 500 MB.
4. **Freeze Container:** `sandbox-sr-operator` halts all user processes and threads inside the container.
5. **CUDA Suspension:** `cuda-checkpoint` pauses active GPU tasks, copies the small remaining CUDA context into host RAM, and disconnects the container from the physical GPU.
6. **runsc Checkpoint:** Once the GPU is disconnected, `sandbox-sr-operator` takes the lightweight memory snapshot using `runsc checkpoint`.
7. **Upload to S3:** The compressed checkpoint is uploaded to the S3 snapshot bucket.
8. **Report & Completion:** `sandbox-sr-operator` records the hardware metadata, checkpoint location, and snapshot status as `Ready` on the `SnapshotJob`. The container remains frozen until `airuntime-operator` terminates the pod to release the GPU.

##### Standard Workloads (PyTorch, TensorFlow, Triton, Jupyter): Full Snapshot

For standard templates, the entire GPU memory state (including model weights, optimizer state, and training progress) is captured into the snapshot without requiring application code changes.

1. **Pre-check:** Before touching the workload, `sandbox-sr-operator` confirms on the host node that:
   - The pod's memory limit has sufficient headroom to absorb the container's working set plus all GPU VRAM copied into host RAM.
   - The node has sufficient local scratch disk space to hold the uncompressed checkpoint directory.
   
   If either check fails, the job is rejected safely and the workload continues running without downtime.
2. **Freeze the container:** `sandbox-sr-operator` halts all user processes and threads in the container.
3. **CUDA suspension:** `cuda-checkpoint` pauses active GPU tasks, transfers all GPU VRAM into host RAM, and disconnects the container from the physical GPU.
4. **runsc checkpoint:** Once the GPU state is suspended, `sandbox-sr-operator` captures the memory checkpoint using `runsc checkpoint`.
5. **Upload to S3:** The checkpoint directory is compressed with zstd and streamed to the `airuntime-snapshots` S3 bucket as a multipart upload with sha256 verification.
6. **Report & Completion:** `sandbox-sr-operator` records the hardware metadata (GPU model, driver version, `runsc` version) alongside the checkpoint URI, size, and sha256 checksum in the `SnapshotJob` status, marking it `Ready`. The container remains frozen until `airuntime-operator` terminates the pod to release the GPU.


### Resume flow and scheduling

1. **User Request & Validation:** The user triggers Resume (`POST .../airuntimes/{id}/resume`). `airuntime-service` checks user permissions and verifies the runtime is `Paused`.
2. **Compatibility check:** `airuntime-service` checks the snapshot's `BuildDescriptor` in the database to confirm a matching node exists (same GPU model, driver version, and `runsc` build). If incompatible, the request is rejected with `400 checkpoint_incompatible`.
3. **GPU Reservation:** `airuntime-service` reserves a matching GPU via inventory (preferring the node it was paused on), updates status to `Resuming`, and sets `spec.restore` on the `AIRuntime` CR.
4. **Pod Creation & Checkpoint Delivery:** `airuntime-operator` schedules the restored pod onto the reserved node. Before the container starts, both the checkpoint and model weights are downloaded onto the node:
   - **Model weights (vLLM only):** If the node cache does not have them, the validated model weights are downloaded into the node cache before container start.
   - **Checkpoint:** The Checkpoint CSI driver downloads the checkpoint from S3, verifies its sha256, and mounts it before container start.

   `runsc restore` then starts the container from the mounted checkpoint.
5. **GPU State Restoration & Workload Resume:**
   Once `runsc restore` starts the container processes in memory, `sandbox-sr-operator` on the target GPU node reconnects them to the newly allocated GPU:
   - **Standard Workloads (PyTorch, TensorFlow, Triton, Jupyter):**
     - `sandbox-sr-operator` runs `cuda-checkpoint --action restore`, which copies the GPU memory pages from host RAM directly into the physical GPU's VRAM and unlocks the processes. The workload immediately continues execution from where it left off.
   - **vLLM Workloads:**
     1. **Reconnect GPU Context:** `sandbox-sr-operator` reconnects the vLLM processes to the new physical GPU.
     2. **Reload Model Weights:** `sandbox-sr-operator` reloads the model weights directly from the local node cache in under 1 second.
     3. **Resume Engine:** `sandbox-sr-operator` restarts the vLLM scheduler to resume processing tokens and serving requests.
6. **Return to Service:** Once the pod `/health` endpoint returns 200 OK, `airuntime-operator` reconnects the pod to Service endpoints to receive traffic, and `airuntime-service` sets status to `Running`.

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

- **A customer-selectable restore mode.** The single platform mode restores on the
  original card and on any other card of the same model, so a choice adds complexity
  and would require taking two checkpoints at every pause.
- **gVisor's built-in GPU capture.** Its checkpoint restores only onto the exact same
  GPU card, so a runtime could not resume once that card is taken.
- **Marking the runtime `Paused` before the upload finishes.** A node failure would
  lose the checkpoint.
- **Keeping checkpoints only on the node.** No resume on another node, and a node
  failure would lose every checkpoint on it.
- **Cloning the volume instead of freezing.** A live checkpoint with a clone is the
  drift PR #2409 hit.
- **A new capture agent and resource for AIRuntime, or a separate descriptor.** Both
  would duplicate the SnapshotJob, reconciler and BuildDescriptor already implemented
  for sandboxes.
- **vLLM sleep level 1 (weights kept in host memory).** The weights would be copied
  into the pod's memory and end up inside the checkpoint, so it would be as large as
  without offload. Level 2 is used instead, with the weights reloaded through
  `reload_weights` after waking.
- **Keeping vLLM weights and KV cache in the checkpoint.** They make up most of the
  GPU memory, so the checkpoint and the upload would be several times larger.
- **External KV cache offloading (LMCache / Redis).** The concept of LMCache will be utilized in `aimodel` for model-serving caching. For `airuntime` pause and resume, it is intentionally excluded for now to keep the pause and resume workflow simple, robust, and free of external database infrastructure. Instead, vLLM releases weights and clears the temporary KV cache via sleep (level 2), reloading weights from the local node cache in under 1 second and recomputing tokens on demand upon resume.

## Implementation plan

- **Increase the snapshot network link (infrastructure).** Upload speed, not the code, is
  what makes pause slow today. The network path to S3 is 1 Gbps:
  - **Upload (pause): ~40 MB/s.** Ceph writes every object 3 times (3× replication), so a
    1 Gbps link gives only about a third of its speed to uploads. A 19 GB snapshot takes
    **~8 minutes** to upload.
  - **Download (resume): ~108 MB/s.** This already fills the 1 Gbps link. The same 19 GB
    snapshot takes **~3 minutes** to download.
  - Adding more parallel upload parts does not help (4 to 32 parts all stay at ~30–40 MB/s),
    because the link is the limit.
  - Larger snapshots are worse: a ~100 GB snapshot from a large-VRAM GPU takes ~45–55
    minutes to upload, so any snapshot above ~25–30 GB fails today's 15-minute pause
    timeout.

  **Ask:** upgrade all three hops to 10 Gbps minimum (25 Gbps preferred): GPU nodes →
  S3 gateway (RGW), RGW → Ceph OSDs, and the Ceph replication network between OSDs.
  Upgrading only one hop leaves uploads at ~40 MB/s. Expected times after the upgrade
  (estimates, to be confirmed by measuring):

  | Snapshot | Today (1 Gbps) upload / download | 10 Gbps upload / download | 25 Gbps upload / download |
  |---|---|---|---|
  | 19 GB | ~8 min / ~3 min | ~1 min / ~30 s | ~30 s / ~30 s |
  | 100 GB | ~50 min / ~15 min | ~3–5 min / ~2–3 min | ~1–2 min / ~2–3 min (disk-bound) |

  At 25 Gbps the next limit is the GPU node's local disk (~0.64 GB/s write) and
  compression CPU, not the network.

- **Pause flow.**
  - **airuntime-service:**
    - Add `POST .../airuntimes/{airuntime_id}/pause` to the OpenAPI spec.
    - Check eligibility (gVisor with nvproxy, on-demand plan, network volume) and reject
      ineligible runtimes with a clear reason.
    - Move the runtime from `Running` to `Pausing`, create the snapshot record with the pod
      shape part of the `BuildDescriptor`, and set `spec.paused: true` on the `AIRuntime` CR.
    - When the operator reports `Paused`, save the checkpoint details, release the GPU
      reservation, and send the PAUSE billing event and the audit entry.
  - **Database:** migration for the `airuntime_snapshots` table.
  - **airuntime-operator:** on `spec.paused: true`, remove the pod from the Service and
    create a `SnapshotJob` for the pod's GPU node. When the `SnapshotJob` is `Ready`, delete
    the pod and its GPU claim and set the phase to `Paused`.
  - **sandbox-sr-operator (SnapshotJobReconciler):**
    - Pre-check that the pod has memory headroom for the GPU memory and the node has scratch
      disk space; reject the job otherwise and leave the workload running.
    - vLLM only: pause the engine and put it to sleep (level 2) before the freeze.
    - Freeze the container, run `cuda-checkpoint` (lock and checkpoint) on every process that
      holds a GPU context, then run `runsc checkpoint`.
    - Compress with zstd, upload to the `airuntime-snapshots` bucket as a multipart upload
      with sha256, and record the GPU model, driver, GPU count and `runsc` version in the
      `SnapshotJob` status.
    - Roll back on any failure: restore and unlock CUDA, wake and resume vLLM, unfreeze the
      container, so the workload keeps running.

- **Resume flow.**
  - **airuntime-service:**
    - Add `POST .../airuntimes/{airuntime_id}/resume` to the OpenAPI spec.
    - Check the snapshot's `BuildDescriptor` against available nodes and reject a mismatch
      with `400 checkpoint_incompatible`.
    - Reserve a matching GPU through inventory, preferring the node it was paused on, move
      the runtime to `Resuming` and set `spec.restore` on the `AIRuntime` CR.
    - When the pod is healthy, set the runtime to `Running`, send the RESUME billing event and
      the audit entry, and delete the snapshot.
  - **airuntime-operator:** schedule the restore pod on the reserved node with the same pod
    shape as the source pod and the checkpoint CSI volume. vLLM only: make sure the model
    weights are in the node cache before the container starts. Add the pod back to the
    Service once `/health` returns 200.
  - **Checkpoint CSI driver:** download the checkpoint from S3, verify its sha256 and mount it
    before the container starts, so `runsc restore` can start from it.
  - **sandbox-sr-operator:** after `runsc restore`, run `cuda-checkpoint --action restore` and
    `--action unlock` to attach the processes to the new GPU. vLLM only: wake the weights,
    reload them from the node cache, wake the KV cache and resume the engine.
