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

AIRuntime pause and resume extends the snapshot and restore path that sandboxes
already run in production, rather than introducing a new one. Three existing
components carry most of the work:

- **SnapshotJob and SnapshotJobReconciler** capture the checkpoint on the GPU node,
  upload it to object storage, and roll the runtime back if the capture fails. The
  same reconciler also restores the GPU state after a resume.
- **BuildDescriptor** records, at capture time, everything a restore must match: the
  pod's shape, the runtime version and, new in this design, the GPU model, driver
  version and GPU count. It is checked before every resume.
- **Checkpoint CSI driver** delivers the checkpoint to the restored pod on the target
  node, from the node's local copy or from object storage, and verifies it before the
  container starts.

The new work is GPU-specific. Before the checkpoint is taken, the GPU state of every
process is suspended with NVIDIA `cuda-checkpoint`. This detaches the workload from
the physical GPU card, so the checkpoint can be restored on any available GPU of the
same model. For vLLM, the model weights and KV cache are first moved out of GPU
memory, which keeps the checkpoint small.

The control plane is airuntime-service, which owns the API, eligibility, GPU
reservation, checkpoint records and billing events. The data plane is the
airuntime-operator, which manages the pod and creates SnapshotJobs, and the
SnapshotJobReconciler and CSI driver on each GPU node.

```mermaid
flowchart LR
    U["Customer"] -->|"pause / resume"| S["airuntime-service<br/>API, eligibility,<br/>GPU reservation"]
    S -->|"spec.paused / spec.restore"| O["airuntime-operator<br/>pod, Service,<br/>SnapshotJob"]
    O -->|"capture / restore job"| N["SnapshotJobReconciler<br/>on the GPU node"]
    N -->|"upload"| R[("Object storage<br/>airuntime-snapshots")]
    R -->|"download if not local"| C["Checkpoint CSI driver<br/>on the target node"]
    C -->|"checkpoint for runsc restore"| P["Restored pod"]
    S -->|"PAUSE / RESUME,<br/>storage usage"| B["Billing"]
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
  must run in eager mode, expose its control API and support offloading the weights
  and KV cache.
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

A pause moves through four components: airuntime-service accepts the request, the
airuntime-operator prepares the pod, the SnapshotJobReconciler takes the checkpoint,
and the operator and service complete the pause.

**1. Request (airuntime-service).** The user clicks **Pause** in the console, which
calls `POST .../airuntimes/{airuntime_id}/pause`. airuntime-service verifies the
caller's permission, confirms the runtime is `Running` and stored as `pausable`, and
moves it to `Pausing` with a conditional update, so two concurrent requests cannot
both start a pause. It creates a checkpoint record, writes an audit entry, sets
`spec.paused` on the runtime's AIRuntime custom resource and returns `202`.

**2. Preparation (airuntime-operator).** The operator sees `spec.paused` and sets the
pod's serving readiness condition to false. The pod is removed from the Service
endpoints, so no new connections reach it, while the Service and public IP are kept.
The operator then creates a **SnapshotJob** for the pod. The job names the
container, the node, the capture profile (`standard` or `vllm`), the vLLM control
endpoint and the pause deadline. This is the same resource a sandbox pause creates;
the profile and deadline are new optional fields.

**3. Capture (SnapshotJobReconciler).** The SnapshotJobReconciler on the pod's node
picks up the job and runs the capture in order:

1. **Pre-check.** It confirms that the pod has memory headroom for the GPU memory,
   that the node has free memory and scratch disk, and that the estimated checkpoint
   fits the size budget. If not, the pause is refused before the workload is touched.
2. **Quiesce (vLLM only).** It pauses the engine through its control API. In-flight
   requests finish within the drain timeout (default 60 seconds) and the engine stops
   scheduling.
3. **Offload (vLLM only).** It releases the model weights from the GPU; they stay in
   the node's local model cache and are copied once to object storage if not already
   there, so another node can be pre-warmed on resume. It saves the KV cache to
   Redis.
4. **Suspend GPU state.** It runs `cuda-checkpoint` on every process that holds a GPU
   context. Each process's GPU memory is copied into its host memory and its handles
   to the GPU card are closed, so the container no longer depends on that card.
5. **Freeze.** It freezes the container. The container stays frozen until the pod is
   deleted, so nothing writes to the volume after this point.
6. **Checkpoint.** It writes the container's state, which now includes the GPU memory,
   with `runsc checkpoint`, through the same checkpoint step sandboxes use.
7. **Upload.** The existing snapshot store compresses the checkpoint, uploads it to
   the `airuntime-snapshots` bucket and verifies its checksum. A local copy stays on
   the node for a faster resume on the same node.
8. **Record.** It writes the **BuildDescriptor** for the checkpoint, including the GPU
   model, driver version, GPU count, capture profile and, for vLLM, the weights
   digest, and marks the job `Ready` with the checkpoint's location, size and
   checksum.

**4. Completion (airuntime-operator and airuntime-service).** When the job is
`Ready`, the operator deletes the pod and its GPU claim, keeping the Service and IP,
and reports the runtime as `Paused`. airuntime-service copies the job's result,
including the BuildDescriptor, into the checkpoint record, releases the GPU
reservation, moves the runtime to `Paused` and sends `PAUSE` to billing, which stops
compute billing and starts checkpoint storage billing.

**Volume consistency.** A checkpoint taken while the workload keeps writing to its
volume leaves the volume newer than the saved memory, which is the drift seen in
PR #2409. The freeze in step 5 prevents this: nothing in the container writes to the
volume after its memory is saved, and the pod is deleted only after the upload
succeeds. Only volumes attached to this runtime alone are eligible, and the volume
cannot be attached elsewhere while the runtime is paused. The restored pod mounts the
same volume; nothing is cloned.

**Timeout and rollback.** The capture has a deadline. If any step fails or the
deadline passes, the SnapshotJobReconciler undoes its work in reverse order: it
unfreezes the container, restores the GPU state onto the same GPU and, for vLLM,
reloads the weights and KV cache and resumes the engine. It removes the partial
upload and marks the job `Failed`. The operator puts the pod back into service, and
the runtime remains `Running` on the same GPU with its state intact and the reason
recorded. Billing is unchanged. If the node agent restarts mid-capture, the
reconciler's existing interrupted-capture handling runs the same rollback first, so a
runtime is never left frozen.

### Resume flow and scheduling

A resume moves through the same components in reverse: airuntime-service checks and
reserves, the airuntime-operator rebuilds the pod, the checkpoint CSI driver delivers
the checkpoint, and the SnapshotJobReconciler restores the GPU state.

**1. Request (airuntime-service).** The user clicks **Resume**, which calls
`POST .../airuntimes/{airuntime_id}/resume`. airuntime-service verifies the caller's
permission, confirms the runtime is `Paused` and checks that the organization has
funds.

**2. Compatibility check (BuildDescriptor).** Before reserving anything, the service
reads the checkpoint's **BuildDescriptor** from the checkpoint record. The
descriptor's format and runtime version must still be supported, and at least one
node in the region must have the recorded GPU model, driver version and `runsc`
version. If not, the resume is refused with `400 checkpoint_incompatible` and the
runtime stays `Paused`. This uses the descriptor's existing restorability checks,
extended with the GPU block.

**3. Reservation (airuntime-service).** The service reserves a GPU through inventory,
limited to nodes that match the descriptor's GPU model, driver and `runsc` version,
and preferring the node the runtime was paused on. If no matching GPU is free, the
resume is refused with `400 insufficient_resources` and nothing changes. Otherwise
the service moves the runtime to `Resuming`, writes an audit entry, sets
`spec.restore` on the AIRuntime resource with the checkpoint's location, checksum and
descriptor, and returns `202`.

**4. Weights pre-warm (SnapshotJobReconciler, vLLM only).** For vLLM, the weights are
not in the checkpoint, so the target node must have them before the pod starts. The
operator creates a pre-warm SnapshotJob on the reserved node. The
SnapshotJobReconciler there checks the node's model cache for the weights digest from
the descriptor. On the original node, or any node that already has them, the job
completes immediately. Otherwise it downloads the weights from object storage and
verifies them.

**5. Pod rebuild (airuntime-operator and BuildDescriptor).** The operator builds the
pod from the runtime's spec, adds the restore gate and a node affinity for the
reserved node, and compares the pod's shape with the shape in the **BuildDescriptor**.
A mismatch fails the resume before the pod is created, instead of creating a pod that
cannot be restored.

**6. Checkpoint delivery (checkpoint CSI driver).** When the pod is scheduled, the
kubelet asks the checkpoint CSI driver to publish the restore-gate volume before the
container starts. The driver uses the node's local copy of the checkpoint if it has
one, otherwise downloads it from object storage, verifies its checksum and places it
in a directory scoped to the runtime's namespace. gVisor then restores the container
from it with `runsc restore`.

**7. GPU restore (SnapshotJobReconciler).** The operator creates a restore SnapshotJob.
The SnapshotJobReconciler restores the GPU state of each recorded process onto the
newly allocated GPU with `cuda-checkpoint`, and the processes continue. For vLLM, it
reloads the weights from the node's cache and the KV cache from Redis, and resumes
the engine through its control API.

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
its checkpoint, its local copy and, for vLLM, its KV cache and stored weights are
deleted with it.

A checkpoint does not survive a change of driver or `runsc` version and cannot be
converted. Because the BuildDescriptor records both, every resume is checked against
them up front, and operations can count the paused runtimes that depend on each
version before an upgrade. Node pools are upgraded one at a time, and a pool on the
old versions is kept in the region until every paused runtime that needs it has
resumed. An alert warns when a planned upgrade would leave a checkpoint without a
compatible node.

### Reuse of the sandbox snapshot path

#### SnapshotJob and SnapshotJobReconciler

Today, a sandbox pause creates a SnapshotJob, and the SnapshotJobReconciler on the
sandbox's node checkpoints the container with `runsc checkpoint`, uploads it through
the snapshot store with compression and a checksum, and reports the result on the
job. It already handles retries after an interrupted capture, memory checks before a
capture, and cleanup of stored objects when the job is deleted. aiagent-service
mirrors the job's status into its own snapshot records.

AIRuntime uses the same SnapshotJob resource and the same reconciler. The
airuntime-operator creates the job, and airuntime-service mirrors its status into a
new `airuntime_checkpoints` table in the same way aiagent-service does for sandboxes.
The job gains a few optional fields: a capture profile (`standard` or `vllm`), the
vLLM control endpoint, a deadline, and the list of GPU processes to restore. A job
without them behaves exactly as today, so sandbox pauses are unaffected. The
reconciler gains the GPU steps around its existing checkpoint call (vLLM offload,
`cuda-checkpoint`, freeze, rollback), a restore mode that runs `cuda-checkpoint`
restore after `runsc restore`, and a pre-warm mode for vLLM weights.

#### BuildDescriptor

The BuildDescriptor is the record, taken at capture time, of what the restored pod
must match: the pod's shape and its hash, the runtime class and version, and the pod's
CPU, memory, image digest and command. Sandbox restores already use it to refuse a
restore that would not match, through its existing restorability checks.

AIRuntime uses the same descriptor and the same checks. It is moved to a shared
package so that airuntime-service and airuntime-operator can use it, with aliases so
sandbox code does not change. It gains one optional GPU block that records the GPU
model, driver version, GPU count and capture profile, and for vLLM the digest of the
model weights. The reconciler writes the descriptor at capture. airuntime-service
reads it at resume to decide whether the checkpoint can be restored in the region and
which nodes match. The operator compares it with the rebuilt pod before creating it.
A sandbox descriptor has no GPU block and is read exactly as before.

#### Checkpoint CSI driver and restore gate

A restored pod carries a small CSI volume, the restore gate, served by the checkpoint
CSI driver (`checkpoint.csi.neev.io`). The volume names the checkpoint object, its
checksum and a restore ID unique to this restore. Before the container starts, the
kubelet asks the driver to publish the volume. The driver uses the node's local copy
of the checkpoint if it has one, otherwise downloads it from object storage, verifies
its checksum and places it in a scratch directory under the runtime's namespace.
gVisor reads the checkpoint from that path through the restore annotation on the pod.
When the pod is torn down, the driver removes the directory. A checkpoint is
published only to a pod of the same runtime in the same namespace.

AIRuntime uses the driver unchanged. The only change is that the gate helpers take
the name of the container to restore, which is `airuntime` instead of the sandbox's
`agent`. The gate volume is also added to every pausable AIRuntime pod when it is
created, because a restored pod must have the same set of mounts as the pod that was
checkpointed.

#### What is GPU-specific

The GPU-specific parts are the `cuda-checkpoint` steps before the checkpoint and after
the restore, the freeze until pod deletion, the rollback that restores GPU state onto
the same GPU, the vLLM offload and pre-warm of weights, the GPU block in the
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
4. **Capture in the SnapshotJobReconciler.** GPU capture, vLLM offload, freeze and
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

The vLLM offload makes checkpoints much smaller and faster, but adds a dependency on
Redis and the stored weights, and a resume on a new node waits for the weights to be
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
- Are stored vLLM weights billed as checkpoint storage? (billing)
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
  would duplicate the SnapshotJob, reconciler and BuildDescriptor that already run in
  production for sandboxes.
- **vLLM sleep mode instead of offload.** It leaves most weights on the GPU, so the
  GPU cannot be released.
- **Keeping vLLM weights and KV cache in the checkpoint.** They make up most of the
  GPU memory, so the checkpoint and the upload would be several times larger.
