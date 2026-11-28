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
- **BuildDescriptor** records the exact configuration under which the snapshot
  was captured: GPU model, driver version, GPU count, container resources
  (CPU/memory), and runtime version. On resume, it ensures the workload is
  restored into an identical environment, preventing hardware mismatches and
  runtime failures.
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
4. **airuntime-operator & airuntime-service:** Once the `SnapshotJob` completes (`Ready`), `airuntime-operator` deletes the pod to release the GPU card. `airuntime-service` then stops compute billing, starts snapshot storage billing, and updates status to `Paused`.

The snapshot process is driven by a single node-level Custom Resource that `sandbox-sr-operator` reconciles:

- **`SnapshotJob` CR (`snapshotjobs.sandbox.neevcloud.com`):** Created by `airuntime-operator` on the GPU node. The node agent (`sandbox-sr-operator`) reconciles this job to suspend GPU state via `cuda-checkpoint`, run the container checkpoint via `runsc`, and stream the snapshot to S3 object storage. No separate freeze CR is required.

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

The snapshot then holds only the small state that remains. Because the weights are not
in the snapshot, a resume on another node first downloads them from S3 into that node's
cache (see Resume flow, step 4).

```mermaid
sequenceDiagram
    participant A as sandbox-snapshot-agent<br/>(GPU node)
    participant V as vLLM engine
    participant C as Node-local<br/>model cache
    participant S3 as Object storage (S3)
    participant R as Redis

    A->>A: 1. pre-check
    A->>V: 2. /pause (drain in-flight requests)
    A->>C: 3. confirm weights present (by digest)
    A->>S3: 3. upload weights once if S3 has no copy
    V->>R: 4. offload KV cache
    A->>V: 5. /sleep?level=2 (free weights and KV cache from GPU)
    A->>A: 6. freeze container
    A->>A: 7. CUDA suspension (cuda-checkpoint)
    A->>A: 8. runsc checkpoint
    A->>S3: 9. upload checkpoint
    A->>A: 10. report, job Ready
```

1. **Pre-check.** The agent confirms three things before touching the workload:
   - the engine's control API answers;
   - the pod's memory limit can hold the guest's memory plus the GPU memory left after
     sleep;
   - the node has enough scratch disk for the checkpoint.

   If any check fails, the job fails and the runtime keeps serving.
2. **Pause the engine.** The agent calls `/pause`. vLLM stops accepting new requests,
   completes the requests already in flight within the drain timeout (default
   60 seconds), and stops scheduling. From here the engine does no new work, so its
   state can be moved safely.
3. **Offload the weights to the node-local cache.** The engine loaded its weights from
   the node-local model cache, a host directory on the GPU node that the pod mounts. The
   agent confirms that the cache holds those weights, identified by their sha256 digest.
   It then makes sure S3 also holds a copy, so a different node can be pre-warmed on
   resume:
   - weights already in S3, which every catalog model is through the aimodels-service
     regional cache, are not uploaded again;
   - otherwise the agent uploads them once, keyed by digest.
4. **Offload the KV cache to Redis.** The engine's KV cache is written to the region's
   Redis under a key scoped to this runtime and this checkpoint, so it can be restored on
   any node.
5. **Sleep the engine.** The agent calls `/sleep?level=2`. vLLM discards the weights and
   the KV cache from GPU memory. The engine process stays alive and holds only a small
   amount of GPU memory.
6. **Freeze.** The agent freezes the container (`ctr task pause` on the pod sandbox).
   From this point nothing in the container runs or writes to the volume.
7. **CUDA suspension.** For every process in the container that holds a GPU context,
   NVIDIA `cuda-checkpoint` first **locks** the process, so its running GPU work finishes
   and no new GPU work can start. It then **checkpoints** the process: the small
   remaining GPU memory is copied into the process's host memory, and its GPU context
   and its handles to the GPU card are released. The container then no longer depends on
   the physical GPU.
8. **runsc checkpoint.** Only after every CUDA process is suspended does the agent run
   `runsc checkpoint --leave-running`. runsc writes the container's CPU state and memory,
   including the copied GPU memory, to a local checkpoint directory. Because the weights
   and KV cache were moved out first, this checkpoint is small. Because of
   `--leave-running`, the frozen container is still present, so a failed pause can be
   rolled back on the same GPU.
9. **Upload.** The checkpoint is compressed with zstd, streamed to the
   `airuntime-snapshots` bucket as a multipart upload with a sha256, and kept as a local
   copy on the node. The checkpoint is small, so this step is short.
10. **Report.** The agent records:
    - the GPU model, driver version and `runsc` version;
    - the checkpoint's location, size and sha256;
    - the weights digest and their S3 location;
    - the Redis key of the KV cache.

    It then marks the job `Ready`. airuntime-service stores these details in the
    checkpoint record, where resume reads them. The container stays frozen until
    airuntime-operator deletes the pod.

##### PyTorch, TensorFlow, Triton, Jupyter and Ubuntu-based workloads: suspend and checkpoint

For these workloads, nothing is moved out of GPU memory first. The whole GPU memory,
including model weights and any training state, is captured in the snapshot.

1. **Pre-check.** The agent confirms that the pod's memory limit can hold the guest's
   memory plus all of the GPU memory in use, because the whole GPU memory is copied into
   the pod's memory in step 3. It also confirms that the node has enough scratch disk
   for the checkpoint. If either check fails, the job fails and the runtime keeps
   running.
2. **Freeze.** The agent freezes the container (`ctr task pause` on the pod sandbox).
   From this point nothing in the container runs or writes to the volume, so a training
   job or server stops exactly where it is.
3. **CUDA suspension.** For every process in the container that holds a GPU context,
   including every worker of a multi-process server such as Triton, NVIDIA
   `cuda-checkpoint` first **locks** the process, so its running GPU work finishes and
   no new GPU work can start. It then **checkpoints** the process: all of its GPU memory
   is copied into the process's host memory, and its GPU context and its handles to the
   GPU card are released. The GPU card then holds nothing for the workload, which is
   what allows the runtime to be restored later onto any GPU of the same model and
   driver.
4. **runsc checkpoint.** Only after every CUDA process is suspended does the agent run
   `runsc checkpoint --leave-running`. runsc writes the container's CPU state and all of
   its memory, including the full copy of the GPU memory, to a local checkpoint
   directory. Because of `--leave-running`, the frozen container is still present, so a
   failed pause can be rolled back on the same GPU.
5. **Upload.** The checkpoint is compressed with zstd, streamed to the
   `airuntime-snapshots` bucket as a multipart upload with a sha256, and kept as a local
   copy on the node.

   This checkpoint carries the whole GPU memory, so it is large, and the upload is the
   slowest part of the pause. Two changes are needed:
   - **Agent:** send many parts in parallel, grow the part size with the checkpoint, and
     use stronger compression.
   - **Network:** give GPU nodes a faster, dedicated path to object storage. They
     currently share a 1 Gbps link with other traffic.
6. **Report.** The agent records the GPU model, driver version and `runsc` version,
   together with the checkpoint's location, size and sha256, and marks the job `Ready`.
   The container stays frozen until airuntime-operator deletes the pod.

In both cases the agent passes `--cuda-checkpoint-path` to `runsc checkpoint`, so runsc
runs the CUDA suspension itself immediately before it writes the checkpoint, within the
same call. The order is always CUDA suspension first, then the runsc checkpoint.

#### Volume consistency

A checkpoint taken while the workload keeps writing to its volume leaves the volume
newer than the saved memory, which is the drift seen in PR #2409. The checkpoint runs
with `--leave-running`, so an unfrozen container would keep writing after its memory is
saved.

This design closes that gap at both ends. The container is frozen before the checkpoint
(the freeze step) and stays frozen until airuntime-operator deletes the pod. At deletion the sandbox is
killed rather than thawed, and the pod is deleted only after the upload succeeds.

Only volumes attached to this runtime alone are eligible, and the volume cannot be
attached elsewhere while the runtime is paused. The restored pod mounts the same volume,
and nothing is cloned.

#### Timeout and rollback

The capture runs within the job's `deadline`. If any step fails or the deadline passes,
the agent reverses what it has done:

1. **Remove partial artifacts.** It deletes the partial checkpoint and any partial
   upload.
2. **Unfreeze.** It thaws the container. Because the checkpoint was taken with
   `--leave-running`, the GPU state is already back on the same GPU.
3. **Wake the engine (vLLM offloading only).** It wakes the engine in the required order:
   1. `/wake_up?tags=weights`;
   2. `/collective_rpc` with `reload_weights`;
   3. `/wake_up?tags=kv_cache`, refilled from Redis;
   4. `/resume`.

   It then deletes the Redis key.
4. **Fail the job.** It marks the job `Failed` with a reason.

airuntime-operator then sets the serving condition back to true. airuntime-service keeps the
runtime `Running` on the same GPU with the reason recorded, and billing does not change.

If the agent restarts mid-capture, `reclaimInterrupted` runs before any retry. It is
extended to unfreeze the container and, for vLLM offloading, to wake the engine, so a
runtime is never left frozen or asleep.

### Resume flow and scheduling

A resume moves through the same components in reverse: airuntime-service checks and
reserves, the airuntime-operator rebuilds the pod, the checkpoint CSI driver delivers
the checkpoint, and the SnapshotJobReconciler restores the GPU state.

**1. Request (airuntime-service).** The user clicks **Resume**, which calls
`POST .../airuntimes/{airuntime_id}/resume`. airuntime-service verifies the caller's
permission, confirms the runtime is `Paused` and checks that the organization has
funds.

**2. Compatibility check (BuildDescriptor).** Before reserving anything, the service
reads the checkpoint's **BuildDescriptor** from the checkpoint record and runs the
descriptor's existing restorability checks, extended with the GPU block:

- the descriptor format and runtime class are still supported by this region;
- at least one node in the region has the recorded GPU model, driver version and
  `runsc` version, because GPU state cannot be restored under a different driver or
  `runsc` build;
- the recorded GPU count matches the runtime (one GPU at launch).

If any check fails, the resume is refused with `400 checkpoint_incompatible` and the
runtime stays `Paused`. An incompatible checkpoint is therefore refused at the
request, never after a GPU is reserved or a checkpoint is downloaded.

**3. Reservation (airuntime-service).** The service reserves a GPU through inventory,
limited to nodes that match the **BuildDescriptor**'s GPU model, driver and `runsc`
version,
and preferring the node the runtime was paused on. If no matching GPU is free, the
resume is refused with `400 insufficient_resources` and nothing changes. Otherwise
the service moves the runtime to `Resuming`, writes an audit entry, sets
`spec.restore` on the AIRuntime resource with the checkpoint's location, checksum and
descriptor, and returns `202`.

**4. Weights pre-warm, before the pod is created (vLLM offloading only).** The
snapshot of a vLLM runtime does not contain the model weights, and the engine reloads
them from the node-local model cache when it wakes. The target node must therefore hold
the weights before the restore pod exists. airuntime-operator does not create the pod
until this step has finished:

1. The operator creates a pre-warm SnapshotJob on the reserved node, carrying the weights
   digest and S3 location from the BuildDescriptor.
2. The agent on that node checks its local model cache for that digest.
   - **Same node, or a node that already has the weights:** the job completes at once.
   - **Different node without the weights:** the agent downloads them from S3 into the
     node-local cache, verifies the sha256 and marks the job `Ready`.
3. Only when the pre-warm job is `Ready` does the operator go on to build the restore
   pod. If the download fails or times out, the resume fails as described under
   **Failure**. The runtime stays `Paused`, and no pod is ever started without its
   weights.

For a model stored on the runtime's own volume, the same volume is attached to the
restored pod, so no pre-warm is needed. Runtimes captured with CUDA suspension alone
skip this step, because their weights are inside the snapshot.

```mermaid
sequenceDiagram
    participant S as airuntime-service
    participant O as airuntime-operator
    participant A as sandbox-snapshot-agent<br/>(target node)
    participant S3 as Object storage (S3)
    participant P as Restore pod

    S->>O: spec.restore (GPU reserved on target node)
    O->>A: pre-warm SnapshotJob (weights digest, S3 location)
    alt weights already in node-local cache
        A-->>O: Ready
    else not in cache
        A->>S3: download weights
        A->>A: verify sha256, write to node-local cache
        A-->>O: Ready
    end
    O->>P: create restore pod (restore gate, node affinity)
    Note over P: checkpoint delivered by CSI driver,<br/>runsc restore, then engine wake-up
```

**5. Pod rebuild (airuntime-operator, BuildDescriptor and restore gate).** The
operator builds the pod from the runtime's spec and adds a node affinity for the
reserved node. It then prepares the restore:

- **Restore gate.** It sets the pod's restore-gate volume, served by the checkpoint
  CSI driver (`checkpoint.csi.neev.io`), to point at this checkpoint: the checkpoint
  object, its checksum and a restore ID unique to this restore. It adds the restore
  annotation that tells gVisor to start the container from a checkpoint rather than
  from the image. Both carry the same restore ID, so the path the driver publishes to
  and the path gVisor reads from always match. This reuses the sandbox restore gate
  as is; the only change is that it targets the `airuntime` container instead of the
  sandbox's `agent` container.
- **Shape check.** It compares the rebuilt pod with the shape recorded in the
  **BuildDescriptor**: image digest, CPU, memory, mounts and runtime class. A mismatch
  fails the resume before the pod is created, instead of creating a pod that gVisor
  cannot restore into.

**6. Checkpoint delivery (checkpoint CSI driver).** When the pod is scheduled on the
reserved node, the kubelet asks the checkpoint CSI driver to publish the restore-gate
volume before the container starts. The driver:

1. uses the node's local copy of the checkpoint if the pod landed on the node where
   the runtime was paused;
2. otherwise downloads the checkpoint from the `airuntime-snapshots` bucket;
3. verifies it against the checksum in the gate volume, and fails the mount if it
   does not match;
4. places it in a scratch directory scoped to the runtime's namespace and restore ID,
   so it is published only to a pod of the same runtime in the same namespace.

The container then starts, and gVisor restores it from that directory with
`runsc restore`. When the pod is later deleted, the driver removes the directory. The
driver itself is used unchanged from sandboxes.

**7. GPU restore (SnapshotJobReconciler).** The operator creates a restore SnapshotJob.
The SnapshotJobReconciler restores the GPU state of each recorded process onto the
newly allocated GPU with `cuda-checkpoint`, and the processes continue. For a runtime
captured with CUDA suspension alone, this completes the restore: the GPU memory,
weights included, is back exactly as it was. For vLLM offloading, the reconciler then
wakes the engine in the following fixed order:

1. `/wake_up?tags=weights`;
2. `/collective_rpc` with `reload_weights`, loading the weights from the node-local
   cache that step 4 pre-warmed. This call is required: without it the model produces
   garbage after a level 2 sleep;
3. `/wake_up?tags=kv_cache`, refilled from Redis;
4. `/resume`.

The Redis key is deleted once the engine is serving.

**8. Return to service (airuntime-operator and airuntime-service).** When the
template's readiness check passes, the operator sets the serving condition to true,
and the Service sends traffic to the pod again at the same address. airuntime-service
moves the runtime to `Running`, records whether the checkpoint came from the local
copy or object storage, and sends `RESUME` to billing.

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
- **Model weights (vLLM).** They are not in the checkpoint. The pre-warm step downloads
  them from S3 into the new node's local model cache before the pod is created
  (step 4). The engine then reloads them from that cache with `reload_weights`.
- **KV cache (vLLM).** It is held in the region's Redis, not on the node, so the engine
  on the new node reads it back from Redis when it wakes (step 7).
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

### Checkpoint lifecycle

Checkpoints live in the region's object storage (Ceph RGW), in a dedicated
`airuntime-snapshots` bucket, separate from the sandbox bucket so that quotas and
lifecycle rules are independent. A checkpoint never leaves its region and can only be
restored there.

Each runtime keeps one checkpoint; a new pause replaces the previous one only after
the new one is stored. A checkpoint is kept for as long as the runtime is paused,
with no expiry, and is deleted 30 minutes after a successful resume, which leaves
room to recover if the workload fails right after resuming. The node's local copy is
removed after 24 hours or when the node's disk fills. When the runtime is deleted,
its checkpoint, its local copy and, for a light snapshot, its KV cache in Redis are
deleted with it.

A checkpoint does not survive a change of driver or `runsc` version and cannot be
converted. Because the BuildDescriptor records both, every resume is checked against
them up front, and operations can count the paused runtimes that depend on each
version before an upgrade. Node pools are upgraded one at a time, and a pool on the
old versions is kept in the region until every paused runtime that needs it has
resumed. An alert warns when a planned upgrade would leave a checkpoint without a
compatible node.

### Reuse of the sandbox snapshot path

The pause and resume flows above reuse three components that sandboxes already run in
production: the SnapshotJob and SnapshotJobReconciler, the BuildDescriptor, and the
checkpoint CSI driver with its restore gate. The BuildDescriptor and the CSI driver
are described where they are used, in the pause and resume flows. This section
summarises the changes to the SnapshotJob and its reconciler.

#### SnapshotJob CR and SnapshotJobReconciler (sandbox-sr-operator)

Today, a sandbox pause creates a `SnapshotJob` CR (`snapshotjobs.sandbox.neevcloud.com`),
and the `sandbox-sr-operator` (running as the `sandbox-snapshot-agent` DaemonSet on the
node) checkpoints the container with `runsc checkpoint`, uploads it through the snapshot
store with compression and a checksum, and reports the result on the job. It already
handles retries after an interrupted capture, memory checks before a capture, and
cleanup of stored objects when the job is deleted. aiagent-service mirrors the job's
status into its own snapshot records.

AIRuntime uses the same SnapshotJob resource and the same node reconciler. The
airuntime-operator creates the job, and airuntime-service mirrors its status into a
new `airuntime_checkpoints` table in the same way aiagent-service does for sandboxes.
The job gains a few optional fields: a capture profile (`standard` or `vllm`), the
vLLM control endpoint, a deadline, and the list of GPU processes to restore. A job
without them is processed as before, so sandbox pauses are unaffected. The
reconciler gains the GPU steps around its existing checkpoint call (vLLM quiesce and sleep,
`cuda-checkpoint`, freeze, rollback), a restore mode that runs `cuda-checkpoint`
restore after `runsc restore`, and a pre-warm mode for vLLM weights.

#### What is GPU-specific

The GPU-specific parts are the `cuda-checkpoint` steps before the checkpoint and after
the restore, the freeze until pod deletion, the rollback that restores GPU state onto
the same GPU, the light snapshot for vLLM with its weights pre-warm, the GPU block in the
descriptor, GPU-aware placement on resume, and the pause and resume API, eligibility
and storage billing on the control plane.

### Billing

A runtime is charged for compute while `Running` and while `Pausing`, because the GPU
is held until the upload completes. No compute is charged while `Paused` or
`Resuming`. In those states, the customer pays only for checkpoint storage, charged
per GB-month on the stored checkpoint size.

Pause and resume reuse the existing `PAUSE` and `RESUME` billing events, so compute
billing needs no new event type. Checkpoint storage is a new usage type, metered
hourly. Events carry the custom resource's generation and the time of the transition,
and billing applies an event only if it is newer than the last one applied for that
runtime, so events that arrive out of order cannot reopen a closed charge. Deleting a
runtime in any pause state closes its storage charge, a late `Paused` event that
arrives after a delete is ignored, a failed pause leaves billing unchanged, and a
preemption during a pause wins over the pause.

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

## Launch constraints

Each known limitation is either handled by the design or excluded at launch.

- **Restoring on a different GPU card** is handled: the GPU state is suspended with
  `cuda-checkpoint` before the checkpoint, so it is not tied to one card.
- **Multi-GPU runtimes** are excluded at launch through eligibility.
- **A change of GPU count** is excluded: the descriptor pins the GPU count, and resume
  only places on the same count.
- **Multi-process vLLM** (API server and engine in separate processes) is handled: the
  engine is paused through its control API before the checkpoint and resumed after,
  and every process holding a GPU context is suspended and restored.
- **Host memory sizing** is handled: the pod must have room for the GPU memory copied
  into it, checked at eligibility and again on the node before the capture.
- **Volume consistency** is handled: the container is frozen until the pod is deleted,
  and only unshared volumes are eligible.
- **CUDA graphs**, which do not survive a restore on another card, are handled by
  running pausable vLLM templates in eager mode.
- **Different GPU models, drivers or regions** are excluded, as in the non-goals.

## Implementation stories

1. **airuntime-service: API, statuses and eligibility.** Pause and resume endpoints,
   the new statuses, eligibility stored on each runtime, checkpoint records and audit
   entries. Done when the e2e tests for pause, resume, refusals and delete pass in
   staging.
2. **Shared BuildDescriptor.** Move the descriptor to a shared package and add the GPU
   block. Done when sandbox tests pass unchanged and a descriptor with a GPU block
   round-trips.
3. **Pod setup and templates.** Restore gate, serving readiness condition and
   `cuda-checkpoint` tool on pausable pods, and the vLLM template changes. Done when a
   new runtime serves with the condition true and stops receiving traffic when it is
   false.
4. **Capture in the SnapshotJobReconciler.** GPU capture, full and light snapshot, freeze and
   rollback. Done when a standard and a vLLM runtime are captured in staging and a
   fault at every step leaves the runtime running on its GPU.
5. **Restore in the SnapshotJobReconciler.** GPU restore, vLLM reload and weights
   pre-warm. Done when a runtime resumes on another GPU of the same model and a vLLM
   runtime returns the same output before and after.
6. **airuntime-operator.** Pause, GPU release, restore with the CSI gate, shape check
   and return to service. Done when a runtime is paused and resumed on another node in
   staging and every failure path ends in `Running` or `Paused`.
7. **Billing.** Storage usage type and event ordering. Done when tests cover delete in
   every pause state, a late event after delete and a failed pause.
8. **Console.** Pause and resume actions, the disabled button with its reason, and
   the stage display.
9. **Observability.** Metrics, traces, dashboard and alerts.
10. **Snapshot network upgrade.** Done when the measured upload rate is recorded and
    the size budget is raised without a code change.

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

- What is the checkpoint storage price per GB-month? (billing)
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
