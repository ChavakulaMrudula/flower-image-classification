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
            AG -->|"Suspends CUDA & checkpoints"| P1["Source Pod"]
        end

        subgraph TargetNode["Target GPU Node (Resume)"]
            direction TB
            CSI["Checkpoint CSI Driver<br/>(DaemonSet Plugin)"] -->|"Mounts volume before start"| P2["Restored Pod<br/>(runsc restore)"]
        end

        AO -->|"1. Creates SnapshotJob CR"| SJ
        AO -->|"1. Schedules pod with CSI volume"| P2
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    CR -->|"Watches CR"| AO
    AG -->|"Uploads checkpoint"| S3
    S3 -.->|"Downloads checkpoint when scheduled"| CSI
```

### Eligibility

Not every runtime can be paused safely, so eligibility is decided up front rather than
discovered at resume. airuntime-service evaluates the rules below when a runtime is
created and stores the result on the runtime as `pausable`, with `pausableReason`
when it is not. The console uses this to enable or disable the **Pause** button. A
pause request for an ineligible runtime is rejected immediately with
`400 airuntime_not_pausable` and the reason, before the workload is touched, so a
runtime can never be paused into a state it cannot resume from.

A runtime is pausable only when all of the following hold:

- **GPU type.** It runs on a GPU model on the region's pause allowlist.
- **Single GPU.** It uses exactly one whole GPU. Multi-GPU runtimes and shared or
  sliced GPUs are excluded, because the checkpoint carries the state of one dedicated
  GPU.
- **Runtime.** It runs on gVisor (`runsc`) with nvproxy, as a Pod, since only gVisor
  can checkpoint the container.
- **Image.** Its template version is on the pause allowlist. For vLLM, the template
  must run in eager mode, with its developer control API and sleep mode enabled,
  and with KV-cache offload to Redis configured.
- **Plan.** It is on an on-demand plan.
- **Storage.** Its network volume is attached to this runtime only, because a shared
  volume could change while it is paused.
- **Memory.** Its pod memory limit can hold the GPU memory that is copied into it
  during the pause.
- **Size.** The estimated checkpoint fits the region's size budget, which is derived
  from the measured upload rate and the pause timeout, so the upload always finishes
  in time.

The memory and size rules depend on live usage, so the SnapshotJobReconciler checks
them again on the node before it touches the workload.

### Pause flow

#### Responsibilities

A pause involves four platform components and, for vLLM, the inference engine
itself. Each has one clearly bounded responsibility:

- **airuntime-service** (control plane) accepts the pause request, validates it,
  records the pause, and on completion releases the GPU reservation and switches
  billing. It never talks to the node directly; it updates `spec.paused` on the
  `AIRuntime` custom resource.
- **airuntime-operator** (data plane, per region) runs the `AIRuntimeReconciler`
  which watches the `AIRuntime` CR and reacts to `spec.paused`. It takes the pod
  out of service, creates the `SnapshotJob` CR (`snapshotjobs.sandbox.neevcloud.com`)
  with the runtime's capture profile, and when the job finishes either deletes the
  pod and releases the GPU, or returns the pod to service.
- **sandbox-sr-operator / SnapshotJobReconciler** (node agent, running as the
  `sandbox-snapshot-agent` DaemonSet on every GPU node) watches and executes the
  `SnapshotJob` CR for its node. It performs every step that touches the workload,
  following the capture profile: the vLLM quiesce and sleep, the GPU suspend via
  `cuda-checkpoint`, the container freeze, the checkpoint via `runsc`, the upload
  to S3 object storage, the BuildDescriptor, and the rollback if anything fails.
- **vLLM engine** (light snapshot only) exposes its developer control API, which the
  reconciler calls to stop serving, offload the KV cache and release its GPU memory.
- **Storage.** Object storage (Ceph RGW) holds the checkpoint. Redis holds the vLLM
  KV cache. The node's local disk holds a local copy of the checkpoint.

#### Capture approaches

There are two ways to capture a runtime. The platform chooses one per runtime, from
the template and where the model weights come from, and records it as the runtime's
capture profile. The customer does not choose.

| | Full snapshot (`standard`) | Light snapshot (`vllm`) |
|---|---|---|
| Used for | every allowlisted template: PyTorch, TensorFlow, Triton, Jupyter, Ubuntu-based, and vLLM when its weights cannot be reloaded | vLLM whose weights can be reloaded: catalog models from the aimodels-service regional cache, or models stored on the runtime's own volume |
| What the checkpoint holds | the whole GPU memory, including weights and KV cache | only the small GPU state left after the engine sleeps |
| Template changes | none | eager mode, developer control API, sleep mode, KV-cache offload to Redis |

**Full snapshot (standard templates).** This is the default and works for any
workload without changes to the template. The whole GPU memory is captured:

1. **Wait for GPU work.** The pod is already out of the Service, so no new requests
   arrive. The GPU suspend in the next step waits for running GPU work to finish.
2. **Suspend GPU state.** `cuda-checkpoint` locks and checkpoints every process that
   holds a GPU context, including multi-process servers such as Triton. All of each
   process's GPU memory, including model weights, is copied into its host memory and
   its handles to the GPU card are closed.
3. **Freeze and checkpoint.** The container is frozen and written with
   `runsc checkpoint`. The checkpoint holds the whole workload, including the weights.
4. **Upload.** The checkpoint is compressed, uploaded and verified.

On resume, `runsc restore` restores the container, and `cuda-checkpoint` restores and
unlocks each process on the new GPU, copying the GPU memory back. The workload
continues exactly where it stopped; nothing is reloaded. Because the whole GPU memory
is in the checkpoint, these runtimes need the most pod memory and produce the largest
checkpoints, which is what the memory and size eligibility rules guard.

**Light snapshot (vLLM).** A vLLM runtime's GPU memory is almost entirely model
weights and KV cache. When the weights can be reloaded from outside the checkpoint,
both are moved out of GPU memory first, and only the small remaining state is
captured:

1. **Pause the engine.** The reconciler calls vLLM `/pause`. The engine stops
   accepting new requests, completes the requests in flight within the drain timeout
   (default 60 seconds), and stops scheduling. Pausing through vLLM also makes the
   API server and engine processes safe to checkpoint together.
2. **Offload the KV cache to Redis.** The KV cache is written to the region's Redis
   under a key owned by this runtime and checkpoint, so it can be restored on any
   node.
3. **Put the engine to sleep.** The reconciler calls vLLM `/sleep?level=2`, which
   discards the weights and the KV cache from GPU memory. The engine process stays
   alive with only a small amount of GPU memory in use.
4. **Capture the residual state.** The full-snapshot steps then run (GPU suspend,
   freeze, checkpoint, upload) on a container whose GPU memory is now small, so the
   checkpoint, the memory needed and the upload time all shrink.

On resume, after `runsc restore` and the `cuda-checkpoint` restore, the reconciler
brings the engine back in a fixed order:

1. `/wake_up?tags=weights` reallocates GPU memory for the weights.
2. `/collective_rpc` with `reload_weights` loads the weights into that memory, from
   the node's model cache (catalog models) or from the runtime's volume (customer
   models). This step is required: after a level 2 sleep, waking the weights only
   maps the memory back, and without the reload the model produces garbage.
3. `/wake_up?tags=kv_cache` reallocates the KV cache, which is then filled from Redis.
4. `/resume` returns the engine to serving.

A vLLM runtime whose weights come from anywhere else uses the full snapshot instead,
still with `/pause` before the capture and `/resume` after it.

#### Steps

**airuntime-service: accept the request**

1. The user clicks **Pause** in the console, which calls
   `POST .../airuntimes/{airuntime_id}/pause`.
2. The service verifies the caller's permission and loads the runtime.
3. It confirms the runtime is `Running` and stored as `pausable`; otherwise it returns
   `400 invalid_status` or `400 airuntime_not_pausable` with the reason.
4. It moves the runtime to `Pausing` with a conditional update, so two concurrent
   requests cannot both start a pause.
5. It creates the checkpoint record, writes the audit entry, sets `spec.paused` on the
   AIRuntime resource, and returns `202`.

**airuntime-operator: prepare the pod**

6. It sees `spec.paused` and sets the pod's serving readiness condition to false. The
   pod leaves the Service endpoints, so no new connections reach it. The Service and
   public IP are kept, so the endpoint URL is unchanged.
7. It creates a **SnapshotJob** on the pod's node with the container, the capture
   profile (`standard` or `vllm`), the vLLM control endpoint and the pause deadline.
   This is the same SnapshotJob resource a sandbox pause creates; the profile, control
   endpoint and deadline are new optional fields, so sandbox jobs are unaffected.

   The pod being paused already carries the **restore-gate volume** of the checkpoint
   CSI driver. The operator adds it to every pausable pod when the pod is created,
   because gVisor requires the restored pod to have exactly the same mounts as the pod
   that was checkpointed. While the pod runs, the gate is mounted but unused.

**SnapshotJobReconciler: capture on the node**

8. **Pre-check.** It confirms the pod has memory headroom for the GPU memory, the node
   has free memory and scratch disk, and the estimated checkpoint fits the size
   budget. If not, it fails the job before touching the workload.
9. **Light snapshot only.** It pauses vLLM with `/pause`, writes the KV cache to
   Redis and puts the engine to sleep with `/sleep?level=2`. A full snapshot skips
   this step.
10. **Suspend GPU state.** It runs `cuda-checkpoint` on every process that holds a GPU
    context. Each process's GPU memory (all of it for a full snapshot, the small
    remainder for a light snapshot) is copied into its host memory and its
    handles to the GPU card are closed, so the container no longer depends on that
    card.
11. **Freeze.** It freezes the container, which stays frozen until the pod is deleted,
    so nothing writes to the volume after this point.
12. **Checkpoint.** It writes the container's state with `runsc checkpoint`, through
    the same checkpoint step sandboxes use.
13. **Upload.** The snapshot store compresses the checkpoint, uploads it to the
    `airuntime-snapshots` bucket and verifies its checksum. A local copy stays on the
    node for a faster resume on the same node.
14. **Record the BuildDescriptor.** It writes the checkpoint's **BuildDescriptor**,
    the record of everything a restore must match. This is the descriptor sandbox
    restores already use, moved to a shared package so airuntime-service and the
    airuntime-operator can read it. It holds:
    - the pod's shape and its hash, the image digest, CPU, memory and command, and
      the runtime class and `runsc` version, as for sandboxes;
    - a new **GPU block**: the GPU model, driver version, GPU count and capture
      profile, and for a light snapshot the weights source and the Redis key of the
      KV cache.

    It marks the job `Ready` with the checkpoint's location, size, checksum and
    descriptor.

**airuntime-operator: release the GPU**

15. It sees the job `Ready`, deletes the pod and its GPU claim, keeps the Service and
    IP, and reports the runtime as `Paused`.

**airuntime-service: complete the pause**

16. It copies the job's result, including the BuildDescriptor, into the
    `airuntime_checkpoints` record, the same way aiagent-service mirrors sandbox
    snapshot jobs. From this point the descriptor is the source of truth for every
    later resume decision.
17. It releases the GPU reservation in inventory and moves the runtime to `Paused`.
18. It sends `PAUSE` to billing, which stops compute billing and starts checkpoint
    storage billing, and writes the `paused` audit entry.

#### Volume consistency

A checkpoint taken while the workload keeps writing to its volume leaves the volume
newer than the saved memory, which is the drift seen in PR #2409. The freeze in step
11 prevents this: nothing in the container writes to the volume after its memory is
saved, and the pod is deleted only after the upload succeeds. Only volumes attached
to this runtime alone are eligible, and the volume cannot be attached elsewhere while
the runtime is paused. The restored pod mounts the same volume; nothing is cloned.

#### Timeout and rollback

The capture has a deadline. If any step fails or the deadline passes, the
SnapshotJobReconciler undoes its work in reverse order: it unfreezes the container,
restores the GPU state onto the same GPU and, for a light snapshot, wakes the engine
and reloads its weights and KV cache in the same order as a resume, then calls
`/resume`. It removes the
partial upload and the Redis keys, and marks the job `Failed`. The operator returns
the pod to service, and airuntime-service keeps the runtime `Running` on the same GPU
with the reason recorded. Billing is unchanged. If the node agent restarts
mid-capture, the reconciler's existing interrupted-capture handling runs the same
rollback first, so a runtime is never left frozen or asleep.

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

**4. Weights pre-warm (SnapshotJobReconciler, light snapshot only).** A light
snapshot does not contain the weights, so they must be available on the target node
before the engine wakes. For a catalog model, the operator creates a pre-warm
SnapshotJob on the reserved node, and the SnapshotJobReconciler there makes sure the
node's model cache holds the weights recorded in the descriptor. On the original node,
or any node that already has them, it completes immediately; otherwise it downloads
them from the aimodels-service regional cache in object storage and verifies them.
For a model stored on the runtime's volume, no pre-warm is needed, because the same
volume is attached to the restored pod. A full snapshot skips this step.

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
newly allocated GPU with `cuda-checkpoint`, and the processes continue. For a full
snapshot, this completes the restore: the GPU memory, weights included, is back
exactly as it was. For a light snapshot, the reconciler then wakes the engine in the
order described under Capture approaches: `/wake_up?tags=weights`, `reload_weights`,
`/wake_up?tags=kv_cache` filled from Redis, and `/resume`. The Redis keys are deleted
once the engine is serving.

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

**Waiting for a GPU and no capacity.** At launch, a resume does not wait or queue: it
reserves a GPU immediately or is refused, and the customer retries. The runtime stays
`Paused` with its checkpoint in either case.

**Failure.** If any step fails or the resume exceeds its timeout (default 10
minutes), the operator deletes the pod, the GPU reservation is released and the
runtime returns to `Paused` with its checkpoint kept and the reason recorded. A
resume never falls back to a fresh start, so saved state is never silently lost.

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
without them behaves exactly as today, so sandbox pauses are unaffected. The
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
