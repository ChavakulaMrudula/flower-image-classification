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
- **BuildDescriptor:** A JSON document that records the exact environment the snapshot was captured under. It is created in two parts during pause:
  1. **When pause is requested:** `airuntime-service` captures the pod shape (container image digest, CPU/memory limits, entrypoint command, and volume mounts).
  2. **When snapshot completes:** `sandbox-sr-operator` completes the descriptor with the node's hardware facts (GPU model, driver version, GPU count, and `runsc` runtime version).
  
  The completed `BuildDescriptor` is stored with the checkpoint record. On resume, `airuntime-service` reads this descriptor *before* reserving compute to guarantee the target node has an identical GPU model, driver, and runtime version.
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
    S->>S: validate, Running → Pausing, create checkpoint record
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
   - **vLLM Workloads (Approach B):**
     1. **Reconnect GPU Context:** `sandbox-sr-operator` reconnects the vLLM processes to the new physical GPU.
     2. **Reload Model Weights:** `sandbox-sr-operator` reloads the model weights directly from the local node cache in under 1 second.
     3. **Resume Engine:** `sandbox-sr-operator` restarts the vLLM scheduler to resume processing tokens and serving requests.
6. **Return to Service:** Once the pod `/health` endpoint returns 200 OK, `airuntime-operator` reconnects the pod to Service endpoints to receive traffic, and `airuntime-service` sets status to `Running`.

### Customer experience and API

Pause and resume are two new actions on an AIRuntime:

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause` | Saves the runtime's memory, including GPU memory, releases the GPU and stops compute billing |
| `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume` | Restores the runtime on a free GPU of the same model and continues from where it was paused |

Both actions take no request body and return `202`. The work continues in the
background, and the customer follows it through the runtime's status. Repeating a
request while it is in progress returns the current state. Delete is accepted in
every pause state and removes the checkpoint with the runtime. The existing get and
list responses return the new statuses and pause details.

**States the customer sees.** While a checkpoint is taken and uploaded, the runtime is
`Pausing` and its GPU is still held and charged. Once the checkpoint is stored, it is
`Paused`: the GPU is released and only checkpoint storage is charged. On resume it is
`Resuming` while a GPU is reserved and the checkpoint is restored, without compute
charges. When the workload is healthy it is `Running` again. During `Pausing` and
`Resuming`, the response shows the current stage, such as `uploading` or `restoring`.
A failure is reported in the `reason` field with a stable code, such as
`pause_timeout` or `resume_failed`, never with an internal error message.

```mermaid
flowchart LR
    R["Running"] -->|"pause"| PG["Pausing"]
    PG -->|"checkpoint stored"| P["Paused"]
    PG -->|"failure, rolled back"| R
    P -->|"resume"| RS["Resuming"]
    RS -->|"workload healthy"| R
    RS -->|"failure, checkpoint kept"| P
```

**Console.** A running runtime shows a **Pause** button. If the runtime is not
eligible, the button is disabled and its tooltip gives the reason. A paused runtime
shows **Resume**, together with when it was paused and the checkpoint size. While
pausing or resuming, the console shows the current stage.

**In-flight requests and the endpoint URL.** At pause, the runtime is first taken out
of its Service through a readiness condition, so it receives no new connections.
Requests already in progress are allowed to finish; vLLM drains them within a
configurable timeout (default 60 seconds). Open connections are closed when the pod is
removed. The Service and public IP are kept while the runtime is paused, so the
endpoint URL does not change. While paused, new connections are refused, and after
resume clients reconnect to the same address.

### Database Schema (Existing Database)

No new database is needed. Checkpoint metadata is stored directly within the existing `airuntime-service` PostgreSQL database by adding the `airuntime_checkpoints` table via standard migrations:

```sql
CREATE TABLE airuntime_checkpoints (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    airuntime_id UUID NOT NULL REFERENCES airuntimes(id) ON DELETE CASCADE,
    storage_uri TEXT NOT NULL,
    size_bytes BIGINT NOT NULL,
    sha256 TEXT NOT NULL,
    build_descriptor JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_airuntime_checkpoints_airuntime_id ON airuntime_checkpoints(airuntime_id);
```

- **Foreign Key Cascade:** Directly references `airuntimes(id)` with `ON DELETE CASCADE`. When an AIRuntime is deleted, its checkpoint records are automatically removed.
- **Fast Resume Compatibility Checks:** The `build_descriptor` JSONB column stores container specifications and GPU hardware details (GPU model, driver version, `runsc` version). On resume, `airuntime-service` inspects this column directly in milliseconds before placing reservations, eliminating any need to download checkpoints from S3 upfront.

### Security and tenancy

A checkpoint contains the customer's process memory, training state, or model context, and is
treated as customer data. It is encrypted at rest with server-side encryption on the
bucket, required before GA, and in transit with TLS.

Each checkpoint is stored under the runtime's namespace and its record carries the
organization, project and region, which every request is checked against. The CSI
driver publishes a checkpoint only to a pod of the same runtime in the same
namespace, and the node's local copy is readable only by the platform. A checkpoint
can be restored only into the runtime it was taken from, by users allowed to manage
that runtime, and never into another runtime, project or organization.

Every action is written to the audit log with the user who acted: pause requested,
paused, pause failed, resume requested, resumed, resume failed and checkpoint
deleted.

### Observability

The platform records pause and resume duration per stage, by GPU model and template;
failures by reason; the fallback rate, meaning the share of resumes restored on
another node from object storage rather than from the local copy; how often vLLM
weights need a pre-warm; the checkpoint size per runtime; and total checkpoint storage
per region. Each pause and resume is one trace, continued into the
SnapshotJobReconciler on the node, with a span per stage. Alerts fire when the pause
or resume failure rate exceeds 5% in an hour, when uploads are slower than the rate
the size budget assumes, when a node's local disk is running full, and when a planned
upgrade would make paused checkpoints unrestorable.

### Rollout

This work depends on GPU runtimes running on `runsc` with nvproxy in staging and
production (AIPLATFORM-3023). Pause is enabled per region through a feature flag,
together with an allowlist of GPU models and template versions. The flag is turned on
in a region only after its airuntime-operator, sandbox-sr-operator and CSI driver are
upgraded. Turning it off stops new pauses but keeps resume and delete working for
runtimes that are already paused.

Rollout starts in staging on RTX 5090 and RTX PRO 6000 with every allowlisted
template. Production starts with RTX 5090 in the first region. RTX PRO 6000 follows in
production after the snapshot network upgrade, because its larger checkpoints need a
faster upload.

Runtimes that exist before this ships have no saved memory state, so there is nothing
to migrate. They are shown as not pausable until their next launch, when they get the
pod setup that pause needs (the restore gate, the serving readiness condition and the
`cuda-checkpoint` tool), and then become pausable if they meet the eligibility rules.
No runtime is restarted by this change.

## Trade-offs

Holding the GPU until the upload finishes means a paused runtime is never lost to a
node failure, but the customer pays for compute during the upload. Suspending the GPU
state before the checkpoint lets a runtime resume on any GPU of the same model, at the
cost of extra pod memory during the pause. Restoring only on the same GPU model,
driver and `runsc` version keeps restores reliable, but a resume can be refused when
that model is busy.

The light snapshot makes vLLM checkpoints much smaller and faster without external cache
dependencies, since weights are reloaded directly from the local node cache and KV cache is
recomputed as needed. Eager mode makes vLLM restorable at some cost in throughput. Having no
resume queue at launch keeps behaviour simple, but the customer retries when no GPU is
free. Having no expiry while paused means saved state is never lost to a timer, but
storage is held, and billed, until the customer acts. Reusing the sandbox path means
far less new code, but shared types gain GPU fields that must not change sandbox
behaviour.

## Open questions

- What is the checkpoint storage price per GB-month?
- Is a queued resume needed at GA? (product)
- Do current GPU SKUs give enough pod memory for the pause, and if not, which SKUs
  change? (inventory and product)
- How should shared network storage volumes (ReadWriteMany) be handled if attached to multiple runtimes while one of them is paused? (storage)
- Are files written to the container's own filesystem, outside the volume, carried in
  the checkpoint? (platform, by test before GA)
- What is the timeline for the snapshot network upgrade? (infrastructure)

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
