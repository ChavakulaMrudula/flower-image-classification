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

```mermaid
sequenceDiagram
    autonumber
    actor U as Customer (console)
    participant S as airuntime-service
    participant O as airuntime-operator
    participant A as sandbox-snapshot-agent<br/>(GPU node)
    participant V as vLLM engine
    participant R as Redis
    participant B as Object storage<br/>(airuntime-snapshots)

    U->>S: POST .../airuntimes/{id}/pause
    S->>S: validate, Running → Pausing, checkpoint row, BuildDescriptor
    S->>O: spec.paused = true
    S-->>U: 202 Pausing
    O->>O: serving condition false (pod leaves Service)
    O->>A: create SnapshotJob
    A->>A: pre-check memory, GPU memory, scratch disk
    opt Light snapshot (vLLM)
        A->>V: /pause (drain)
        V->>R: KV cache offload
        A->>V: /sleep?level=2
    end
    A->>A: freeze container
    A->>A: runsc checkpoint (cuda-checkpoint)
    A->>B: compressed multipart upload + sha256
    A->>O: SnapshotJob Ready (location, size, sha256, GPU facts)
    O->>O: delete pod and GPU claim, phase Paused
    O->>S: status sync sees Paused
    S->>S: complete BuildDescriptor, release reservation
    S->>S: PAUSE to billing, audit
```

#### 1. Full snapshot (normal workloads)

The full snapshot is the default capture. It applies to every allowlisted template
(PyTorch, TensorFlow, Triton, Jupyter and Ubuntu-based) and to vLLM runtimes whose
weights cannot be reloaded. The whole GPU memory, including model weights, is captured
inside the checkpoint, and the template does not change.

**At creation: preparing a runtime to be pausable**

A runtime can be paused only if it was created in a capturable form, so this is decided
when the runtime is created, not when it is paused.

airuntime-service evaluates the eligibility rules and stores `pausable`,
`pausable_reason` and `capture_profile` (`standard` or `vllm`) on the runtime. The API
returns `pausable`, so the console can enable or disable **Pause** with the reason. This
needs a new migration (`v0.10.0_04_schema`) on `airuntimes` and an evaluation step in
the create handler in `service/airuntimes.go`. `cr_builder.go` copies `pausable` onto
the AIRuntime resource.

airuntime-operator then builds a pausable pod with three additions in
`podForAIRuntime`:

- **gVisor runtime class.** It sets `runtimeClassName` to the region's gVisor nvproxy
  class, since only gVisor can checkpoint the container.
- **Restore-gate volume.** It adds the checkpoint CSI driver's restore-gate volume
  (`ckpt-gate`), using `EnsureGateVolume` from the restore-gate package. gVisor
  restores only into a pod with the same mounts as the one it captured, so the volume
  must be present from the first run. It stays mounted but unused while the runtime
  runs.
- **Readiness gate and label.** It adds a readiness gate, `platform.neev.ai/serving`,
  and a label marking the pod as a pausable AIRuntime pod.

**airuntime-service: accept the request**

1. **Request.** The user clicks **Pause** in the console, which calls
   `POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause`.
   The operation (`pauseAIRuntime`) is added to `apis/openapi.yaml`. Its handler lives
   in a new `service/pause_resume.go`, following the existing lifecycle handlers and
   reusing `patchAIRuntimeCR` and their audit helper.
2. **Validation.** The service checks the caller's permission, then loads the runtime
   and confirms it is `Running` and `pausable`. Otherwise it returns `400 invalid_status`
   or `400 airuntime_not_pausable` with the reason. A repeated request for a runtime
   already `Pausing` or `Paused` returns `202` with its current state, so a client retry
   is safe. This adds:
   - the `pause` and `resume` actions to `db/authz.rego`;
   - the error codes to `pkg/errors`;
   - the statuses `Pausing`, `Paused` and `Resuming` to `pkg/status/airuntime.go`,
     pinned to the API enum in a test.
3. **Record.** The service moves the runtime to `Pausing` with a conditional update
   that applies only while it is `Running`, so two concurrent requests cannot both start
   a pause. In the same transaction it creates an `airuntime_checkpoints` row and stores
   the first part of the **BuildDescriptor**. That part is the pod shape, built with the
   same `Current(pod)` builder sandboxes use. The BuildDescriptor moves from
   `services/aiagent-service/pkg/sandboxrestore` to a shared package under `pkg/`, with
   type aliases left behind so aiagent-service is unchanged, and it gains an optional GPU
   block. The service then sets `spec.paused: true` on the AIRuntime resource, writes
   the audit entry and returns `202`.

**airuntime-operator: prepare the pod**

4. **Detect the pause.** `AIRuntimeSpec` gains `Paused` (and `Restore`, used by resume),
   and the phase list gains `Pausing` and `Paused`. Both are in
   `api/v1alpha1/airuntime_types.go`, and the CRD is regenerated. The reconciler calls a
   new `reconcilePause` before the normal pod reconcile, so a paused runtime's pod is
   never recreated.
5. **Leave service.** The operator sets the pod's `platform.neev.ai/serving` condition to
   false. The pod drops out of the Service endpoints and receives no new connections,
   while the Service, the public IP and the volume are kept. This needs RBAC on
   `pods/status`.
6. **Request the capture.** The operator creates a `SnapshotJob` named
   `sj-<checkpoint id>` in the runtime's namespace, with the blob-GC finalizer. It is the
   same resource and contract sandbox pauses use. It sets:
   - `containerID` of the `airuntime` container;
   - `nodeName`;
   - `runtimeClass`;
   - `orgID` and `projectID`;
   - `sandboxID`, set to the AIRuntime id, which scopes the object key;
   - `memoryLimitBytes`;
   - `hasGPU: true`;
   - the new optional fields `captureProfile: standard` and `deadline`.

   The operator gains the `snapshotjobtypes` scheme, and RBAC to create, watch and delete `snapshotjobs.sandbox.neevcloud.com`. The new SnapshotJob fields are optional, so existing sandbox jobs are unaffected.

**sandbox-snapshot-agent: capture on the node**

7. **Pre-check.** Before touching the workload, the agent confirms that the capture can
   succeed. `refuseIfMemoryTight` compares the guest's memory use with the pod
   limit. A GPU capture also copies the GPU memory into that same pod memory, so for
   a GPU job the check adds the GPU memory in use, read on the node through
   `nvidia-smi`. A scratch-disk check on the checkpoint directory is added beside it,
   with a new failure reason, `insufficient_scratch_disk`. A failed pre-check fails the
   job, and the runtime keeps running.
8. **Freeze.** As part of the job, the agent pauses the pod sandbox
   (`ctr task pause`), reusing the node helper in `internal/freeze`. From this point
   nothing in the container writes to the volume. No separate freeze resource is
   needed: the SnapshotJob owns the container's lifecycle for the whole capture.
9. **Checkpoint CPU and GPU state.** The agent runs
   `runsc checkpoint --leave-running --cuda-checkpoint-path` on the frozen container.
   Inside the checkpoint, runsc calls NVIDIA `cuda-checkpoint` for every CUDA process:
   it locks the process, copies its GPU memory into host memory and closes its handles
   to the GPU card. It then writes the whole container, GPU memory included, to the
   checkpoint directory. Because of `--leave-running`, the container is still present
   and frozen, and can continue on the same GPU if the pause is rolled back.

   This needs:
   - a `hasGPU` spec field on the SnapshotJob;
   - the `--cuda-checkpoint-path` argument in `internal/runsc/runsc.go`;
   - the `CUDA_CHECKPOINT_BINARY` setting and the `/opt/cuda-checkpoint` host mount in
     `deployments/app/sandbox-sr-operator-manifest.yaml`.

   The checkpoint timeout in `Checkpoint` is taken from the job's `deadline`,
   because a large GPU memory takes longer to write.
10. **Upload.** The snapshot store packs the checkpoint as tar + zstd and streams it to
    object storage as a multipart upload, computing its sha256 as it goes. A local seed
    stays on the node for a faster resume there. AIRuntime jobs are written to the
    `airuntime-snapshots` bucket, so the store resolves the bucket from the job instead
    of using a single fixed bucket.

    **Upload throughput must be increased.** For a full snapshot, the upload is the
    longest step of the pause. The checkpoint carries the whole GPU memory, so it is
    tens of gigabytes. Ceph RGW
    throughput is per connection, and the GPU nodes reach it over a 1 Gbps link shared
    with other VLANs. The upload rate therefore sets the pause deadline and the
    eligibility size budget. Two changes raise it:

    - **Agent.** The following changes go into `internal/snapshotstore/s3.go` and the
      DaemonSet manifest:
      - many more parts in flight;
      - a part size that grows with the checkpoint, so any size fits under S3's
        10,000-part limit;
      - a memory budget for the in-flight part buffers;
      - more zstd workers and a stronger compression level, which sends fewer bytes
        while the network is the bottleneck;
      - CPU and memory limits on the agent raised to match;
      - an upload duration and rate metric, with a warning when an upload exceeds its
        target.

    - **Network.** GPU nodes get a dedicated, higher-bandwidth path to object storage,
      with enough RGW gateways to absorb parallel uploads. The agent changes can only
      fill the link that exists. Once the link is faster, concurrency is raised and the
      compression level lowered, both through configuration.
11. **Report.** The agent reads the node's GPU model, driver version and `runsc` version
    and writes them to a new `status.gpu` field on the job. In the same status update
    that sets `Ready`, it records the checkpoint's location, size and sha256. The
    container stays frozen.

**airuntime-operator: release the GPU**

12. **Release.** When the job is `Ready`, `reconcilePause` deletes the pod and its GPU
    `ResourceClaim` through the existing release path, keeps the Service, public IP,
    NetworkPolicy and volume, and sets the phase to `Paused`. A frozen gVisor pod cannot
    be deleted as is, so the agent kills the frozen sandbox during deletion instead of
    thawing it. The workload therefore never runs again after its memory was saved.

**airuntime-service: complete the pause**

13. **Complete the record.** The status-sync reconciler sees the `Paused` phase and
    copies the job's location, size, sha256 and `status.gpu` into the
    `airuntime_checkpoints` row. This completes the BuildDescriptor, and the row becomes
    the source of truth for every later resume.
14. **Release and bill.** The reconciler then:
    - releases the GPU reservation through its existing `releaseReservation`;
    - moves the runtime to `Paused`;
    - emits `PAUSE` through `emitLifecycleEvent`, which ends compute billing and starts
      storage billing on the checkpoint size;
    - writes the `paused` audit entry.

    The billing client gains the `PAUSE` event and a checkpoint storage usage type.

#### 2. Light snapshot (vLLM workloads)

The GPU memory of a vLLM runtime is almost entirely model weights and KV cache. When
the weights can be reloaded on resume, both are moved out of GPU memory before the
checkpoint. The weights are reloadable when they come from the aimodels-service
regional cache (catalog models) or from the runtime's own volume (customer models). The
checkpoint then holds only the small GPU state that remains. The flow is the full
snapshot above, with the following differences.

**At creation.**

- **Template.** A new vLLM template version starts the engine:
  - with `--enforce-eager` and `--enable-sleep-mode`;
  - with `VLLM_SERVER_DEV_MODE=1`, so the control API is served (`/pause`, `/sleep`,
    `/wake_up`, `/collective_rpc` and `/resume`);
  - with KV-cache offload to the region's Redis.

  The template is flagged with `capture_profile: vllm` and its weights source.
- **Profile.** airuntime-service assigns `vllm` only to this template when the weights
  source is reloadable. Every other vLLM runtime is assigned `standard` and follows the
  full snapshot.

**SnapshotJob (step 6).** The operator sets three fields:

- `captureProfile: vllm`;
- `controlEndpoint`, the pod IP and the control port;
- `kvCacheKey`, a Redis key scoped to the runtime and the checkpoint.

The runtime's NetworkPolicy is extended so the node agent can reach the control port.

**Engine quiesce, between the pre-check (step 7) and the freeze (step 8).** The agent
drives the engine through its control API:

1. **Pause the engine.** `/pause` stops new requests, completes those in flight within
   the drain timeout (default 60 seconds) and stops scheduling.
2. **Offload the KV cache.** The KV cache is written to the region's Redis under
   `kvCacheKey`, so it can be restored on any node.
3. **Sleep.** `/sleep?level=2` discards the weights and KV cache from GPU memory. The
   engine process stays alive with only a small amount of GPU memory in use.

This needs:

- a small control client in a new `internal/vllm` package, called from `processJob`
  for `vllm` jobs;
- the regional Redis address and credentials on the DaemonSet, from a Secret;
- the failure reasons `engine_pause_failed` and `kv_offload_failed`.

The freeze, checkpoint and upload then run unchanged. Because the GPU memory is now
small, so are the checkpoint, the memory headroom it needs and the upload time, and a
light snapshot depends far less on upload throughput. In step 11 the agent also reports
the weights source and the KV key, which the service stores in the BuildDescriptor.

#### Volume consistency

A checkpoint taken while the workload keeps writing to its volume leaves the volume
newer than the saved memory, which is the drift seen in PR #2409. The checkpoint runs
with `--leave-running`, so an unfrozen container would keep writing after its memory is
saved.

This design closes that gap at both ends. The container is frozen before the checkpoint
(step 8) and stays frozen until the pod is deleted (step 12). At deletion the sandbox is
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
3. **Wake the engine (light snapshot only).** It wakes the engine in the required order:
   1. `/wake_up?tags=weights`;
   2. `/collective_rpc` with `reload_weights`;
   3. `/wake_up?tags=kv_cache`, refilled from Redis;
   4. `/resume`.

   It then deletes the Redis key.
4. **Fail the job.** It marks the job `Failed` with a reason.

airuntime-operator then sets the serving condition back to true. airuntime-service keeps the
runtime `Running` on the same GPU with the reason recorded, and billing does not change.

If the agent restarts mid-capture, `reclaimInterrupted` runs before any retry. It is
extended to unfreeze the container and, for a light snapshot, to wake the engine, so a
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
