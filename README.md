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
- **Light Snapshot:** Optimizes vLLM workloads by saving the KV cache to Redis and
  putting the engine to sleep. Excluding model weights from the checkpoint keeps
  the archive small, and weights are reloaded upon resume.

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

How the snapshot is taken depends on the workload. For vLLM, the model weights and KV
cache are first moved out of GPU memory, then the remaining state is captured. For
PyTorch, TensorFlow, Triton, Jupyter and Ubuntu-based workloads, the whole GPU memory is
captured as it is.

##### vLLM workloads: offload, then suspend and checkpoint

The GPU memory of a vLLM runtime is almost entirely model weights and KV cache. They
are moved out of GPU memory before the snapshot:

- **Weights** go to the node-local model cache, with a copy in object storage (S3).
- **KV cache** goes to Redis.

1. **Pre-check.** Before touching the workload, `sandbox-sr-operator` performs safety validations on the node:
   - **Pod Memory Headroom:** Verifies that the pod's configured memory limit has sufficient headroom to absorb the container's working set plus the GPU VRAM copied into host RAM without triggering an OOM kill;
   - **Scratch Disk Space:** Confirms the node has sufficient local scratch disk space to stage the checkpoint archive before S3 upload.

   If either check fails, the pause request is safely rejected, and the runtime continues running without disruption.
2. **Pause the engine.** `sandbox-sr-operator` calls `/pause`. vLLM stops accepting new requests, completes in-flight requests within the drain timeout, and stops scheduling.
3. **Offload the KV cache to Redis.** vLLM saves its active KV cache into regional Redis storage. This empties the cache from memory so the snapshot stays very small, while keeping the cache ready to reload on resume.
4. **Sleep the engine.** `sandbox-sr-operator` calls `/sleep?level=2`. vLLM frees the model weights and KV cache from GPU memory (since model weights are already saved on disk). The engine process stays alive in sleep mode, using almost no GPU memory (<500MB).
5. **Freeze the container.** `sandbox-sr-operator` halts all user processes and threads in the container.
6. **CUDA suspension.** `cuda-checkpoint` pauses all GPU tasks, copies the remaining GPU memory into host RAM, and disconnects the container from the physical GPU.
7. **runsc checkpoint.** Once GPU state is suspended, `sandbox-sr-operator` takes the memory checkpoint using `runsc checkpoint`.
8. **Upload to S3.** The compressed checkpoint is streamed to the `airuntime-snapshots` S3 bucket.
9. **Report & Completion.** `sandbox-sr-operator` records the GPU hardware metadata (model, driver, runsc version), checkpoint location, and KV cache Redis key, then marks `SnapshotJob` status as `Ready`. `airuntime-service` stores these details in the checkpoint record, where resume reads them. The container remains frozen until `airuntime-operator` deletes the pod.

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

A resume executes across four components in sequence:
1. **`airuntime-service`** verifies eligibility, checks hardware compatibility, and reserves a matching GPU in the region.
2. **`airuntime-operator`** schedules the restored pod onto the reserved GPU node.
3. **`Checkpoint CSI driver`** downloads and mounts the memory checkpoint on the node before container launch. For vLLM workloads, it also mounts the model weights volume into the pod so the engine can reload them directly from local disk.
4. **`sandbox-sr-operator`** restores the GPU state onto the assigned GPU and resumes workload execution.

**1. Request (airuntime-service).** The user clicks **Resume**, which calls
`POST .../airuntimes/{airuntime_id}/resume`. airuntime-service verifies the caller's
permission, confirms the runtime is `Paused` and checks that the organization has
funds.

**2. Compatibility check (BuildDescriptor):** `airuntime-service` reads the `BuildDescriptor` from the database to check if a compatible node exists in the region:
- Matching GPU model and NVIDIA driver version.
- Matching `runsc` build version.
- Matching GPU count (1 GPU).

If any check fails, the request is rejected with `400 checkpoint_incompatible`, leaving the runtime `Paused`.

**3. Reservation (airuntime-service).** The service reserves a GPU through inventory,
limited to nodes that match the **BuildDescriptor**'s GPU model, driver and `runsc`
version,
and preferring the node the runtime was paused on. If no matching GPU is free, the
resume is refused with `400 insufficient_resources` and nothing changes. Otherwise
the service moves the runtime to `Resuming`, writes an audit entry, sets
`spec.restore` on the AIRuntime resource with the checkpoint's location, checksum and
descriptor, and returns `202`.

**4. Pod creation, weights provisioning, and checkpoint delivery:**
`airuntime-operator` creates the restored pod on the reserved GPU node with the Checkpoint CSI volume mount pointing to the snapshot URI.
- **Model weights provisioning via CSI (vLLM only):** For vLLM workloads, the CSI driver is configured to ensure the model weights are present on the target node before the container starts (downloading them from object storage into node cache if not already present locally). Standard workloads do not use this step because their weights and model state are already captured entirely within the memory checkpoint.
- **Checkpoint staging:** The Checkpoint CSI driver stages the checkpoint directory on the node.
- **Container restoration:** `runsc restore` starts the container with its saved memory and process tree.

**5. GPU state restoration & workload resume:**
- **Standard Workloads (PyTorch, TensorFlow, Triton, Jupyter):** `cuda-checkpoint --action restore` restores the full GPU VRAM and CUDA context directly onto the newly allocated physical GPU. The workload immediately resumes running without needing model reloads or external cache fetches.
- **vLLM Workloads (Approach B):** Because vLLM freed weights and KV cache during pause to keep snapshots tiny, it follows the wake-up protocol once the minimal CUDA context is restored:
  1. `cuda-checkpoint --action restore` re-attaches the minimal CUDA context onto the new GPU.
  2. Reload model weights: `sandbox-sr-operator` calls `/wake_up?tags=weights` followed by `/collective_rpc` with `{"method": "reload_weights"}`, mapping the weights directly from the local node disk/cache (prepared by the CSI driver) in <1s.
  3. Restore KV cache: vLLM loads the active KV cache back from Redis into GPU VRAM (`/wake_up?tags=kv_cache`).
  4. Resume serving: `sandbox-sr-operator` calls `/resume`, restarting the vLLM scheduler.

**6. Return to service:** Once the `/health` endpoint returns 200 OK, `airuntime-operator` marks the pod ready, reconnects it to the Service endpoints to receive user traffic, and `airuntime-service` sets runtime status to `Running`.

**Placement and fallback order.** The platform decides where a runtime is restored;
the customer does not choose. It first tries a free GPU of the same model on the node
where the runtime was paused, which restores from the local copy and is fastest. If
none is free, it uses another node in the region with the same GPU model, driver and
`runsc` version, which restores from object storage. If no matching GPU is free
anywhere in the region, the resume is refused with `400 insufficient_resources` and
the runtime stays `Paused`.

**Restoring on another node.** A paused runtime is never tied to the node it was paused
on. Everything it needs is kept in regional storage, so it can be restored on any node
in the region that has a free GPU of the same model with the same driver and `runsc`
version. When the runtime lands on a different node, each piece of its state reaches
that node as follows:

- **Checkpoint.** The checkpoint CSI driver downloads it from the `airuntime-snapshots`
  bucket and verifies its sha256 before the container starts (step 6).
- **GPU state.** It is inside the checkpoint and is restored onto the new GPU card with
  `cuda-checkpoint` (step 7). The new card does not need to be the one the runtime was
  paused on.
- **Model weights (vLLM):** Model weights reside in the local disk/cache mounted into the pod, and are reloaded into GPU VRAM in <1s via `/wake_up?tags=weights` and `/collective_rpc` (`reload_weights`).
- **KV cache (vLLM):** Stored in regional Redis storage and loaded directly back into GPU memory via `/wake_up?tags=kv_cache`.
- **Volume.** The runtime's network volume is attached to the new pod. Nothing is
  copied or cloned.

On the original node, the local copies of the checkpoint and the weights are used
instead, which skips both downloads. That makes it the fastest path, but it is never
required.

**Waiting for a GPU and no capacity.** At launch, a resume does not wait or queue: it
reserves a GPU immediately or is refused, and the customer retries. The runtime stays
`Paused` with its checkpoint in either case.

**Failure.** If any step fails or the resume exceeds its timeout (default 10
minutes), the operator deletes the pod, the GPU reservation is released and the
runtime returns to `Paused` with its checkpoint kept and the reason recorded. A
resume never falls back to a fresh start, so saved state is never silently lost.

### Redis for the vLLM KV cache

On pause, a vLLM runtime's KV cache is moved out of GPU memory into Redis, so that it is
kept off the node and can be restored on any node in the region. This section describes
that store at a high level.

**Deployment.** Each region runs one dedicated Redis deployment for paused vLLM KV
caches. It runs in the regional data-plane cluster and is reachable from every GPU node.
It is separate from any Redis used by other platform services, so its capacity and
eviction rules are set for this use only. It runs with persistence enabled, so a Redis
restart does not lose a paused runtime's KV cache.

**What is stored.** Each pause stores one KV cache entry for one runtime, under a key
built from the organization, the runtime and the checkpoint:

`airuntime-kv:{org_id}:{airuntime_id}:{checkpoint_id}`

Because the checkpoint id is part of the key, an older pause can never be read by a
newer resume. The key is recorded in the checkpoint record, so resume reads exactly the
entry that pause wrote.

**Write, on pause.** After vLLM `/pause`, the KV cache is offloaded from the engine to
Redis under the runtime's key. The pause continues only once the write is confirmed.
If the write fails, the pause is rolled back and the runtime keeps serving.

**Read, on resume.** After `/wake_up?tags=kv_cache`, the engine reads its KV cache back
from Redis, on whichever node the runtime was restored to. The engine then resumes with
the cache it had before the pause.

**Lifecycle.** The entry exists only while the runtime is paused:

- it is deleted once the resumed engine is serving;
- it is deleted when a pause is rolled back;
- it is deleted when the runtime is deleted.

Nothing else removes it while the runtime is paused. Because paused runtimes have no
expiry, the entry carries no TTL, and Redis must not evict it.

**Security and tenancy.** Only the sandbox-snapshot-agent can reach Redis: access is
limited by network policy and by an ACL user. The connection uses TLS, with credentials
mounted from a Secret. The customer's runtime never talks to Redis directly. The key
names the organization and runtime, so one runtime's KV cache is never read into
another.

**Capacity and monitoring.** Redis is sized from the number of paused vLLM runtimes and
the size of their KV caches. Memory use, entry count, and write and read failures are
reported in Observability. An alert fires before the store reaches its memory limit,
because a full store would cause new vLLM pauses to fail and roll back.

### Customer experience and API

Pause and resume are two new actions on an AIRuntime:

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause` | Saves the runtime's memory, including GPU memory, releases the GPU and stops compute billing |
| `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume` | Restores the runtime on a free GPU of the same model and continues from where it was paused |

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

Both actions take no request body and return `202`. The work continues in the
background, and the customer follows it through the runtime's status. Repeating a
request while it is in progress returns the current state. Delete is accepted in
every pause state and removes the checkpoint with the runtime. The existing get and
list responses return the new statuses and pause details.

**Restore mode.** The restore mode is decided by the platform, not chosen by the
customer. The platform always saves both the memory and the GPU (CUDA) state, and it
suspends the GPU state before the checkpoint. The result restores on the original GPU
card or on any other free GPU of the same model, so this single mode covers both
cases a customer could ask for. A "memory only" mode would restore only onto the exact
card the runtime was paused on, which may already be taken by another workload, and
an "automatic" choice between the two would need both checkpoints to be taken at every
pause. The response reports the mode used and whether the checkpoint was restored
from the node's local copy or from object storage.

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

### Security and tenancy

A checkpoint contains the customer's model weights, prompts and KV cache, and is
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

The light snapshot makes vLLM checkpoints much smaller and faster, but adds a
dependency on Redis and on the weights source, and a resume on a new node waits for the weights to be
pre-warmed. Eager mode makes vLLM restorable at some cost in throughput. Having no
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
- How much Redis capacity is needed for paused vLLM KV caches, and should it be
  persisted to survive a Redis restart? (infrastructure)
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
