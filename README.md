# RFC: AIRuntime GPU Pause and Resume

## Problem Statement

Stopping an AIRuntime releases the GPU and ends compute billing while keeping the CephFS
PVC (`/workspace`), but deleting the pod wipes everything installed in the container's
root filesystem (RootFS) — packages, binaries, and configuration files — forcing users to
reinstall and reconfigure on restart.

Taking a full CPU and GPU memory checkpoint produces large **18–39 GB** archives that are
slow to upload, store, and restore. Instead, AIRuntime pause takes a **filesystem-only
snapshot** (`runsc fscheckpoint`) of only the container's writable RootFS layer
(**46–164 MB** compressed), releasing the GPU while preserving installed software and
configuration across resume.

## Goals

- Preserve installed software, configuration, and PVC data across pause and resume.
- Release the GPU and stop compute billing while paused.
- Support all GPU templates with a single pause and resume flow.

## Future Goals

- Support full CPU and GPU memory snapshot and restore for `aimodel` workloads using `LMCache` and vLLM `/sleep?level=2`.

## Non-Goals

- **Workload Cloning:** Creating a clone of a running workload while keeping the original
  workload running is not supported.
- **Snapshot Versioning:** Only one snapshot is maintained per runtime. The snapshot is
  deleted after a successful restore. Multiple snapshots and rollback are not supported.

## Design

### Overview

AIRuntime pause and resume uses the existing snapshot reconciler (`snapshotType: filesystem`)
and Checkpoint CSI driver. On **Pause**, the container's RootFS layer is captured and
uploaded to S3 before the pod is deleted. On **Resume**, the Checkpoint CSI driver pulls
that snapshot from S3 onto **any available node** with a compatible GPU, so a paused
runtime is not tied to the node it originally ran on.

The architecture is structured around four components:

- **SnapshotJob CR and SnapshotJobReconciler (`sandbox-sr-operator`):** The `SnapshotJob`
  is a Kubernetes Custom Resource (`snapshotjobs.sandbox.neevcloud.com`), executed on the
  GPU node by `sandbox-sr-operator` (running as the `sandbox-snapshot-agent` DaemonSet).
  On pause, it runs `runsc fscheckpoint` on `/` and `/workspace` without capturing CPU RAM
  or GPU memory, verifies the capture is not empty, compresses it to `.tar.zst` and
  uploads it to S3. If any step fails, the workload is left running untouched.
- **BuildDescriptor:** A metadata document recording what the filesystem must be restored
  onto. It is created in two steps during pause:
  1. **Pod Specs (by `airuntime-service`):** the container image (pinned by digest),
     CPU/memory limits, entrypoint command and attached volumes.
  2. **Node facts (by `sandbox-sr-operator`):** the `runsc` version that took the
     capture, the GPU model and the GPU count.

  **On Resume:** `airuntime-service` reads this descriptor from the database *before*
  placing any reservation, to pick a node with a compatible GPU and `runsc` build. The
  restore pod is rebuilt from the same image digest.
- **Checkpoint CSI driver (`checkpoint.csi.neev.io`):** On resume, downloads the snapshot
  from S3, verifies its sha256, and provides it on the node before the container starts.
- **Model prefetch (`airuntime-operator`):** After the restored container starts, reads
  the model files cached on the PVC with four parallel streams, so they are in the page
  cache when the user's framework loads them.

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
            SJ["SnapshotJob CR<br/>(snapshotType: filesystem)"] -->|"Reconciles"| AG["sandbox-sr-operator<br/>(DaemonSet)"]
            AG -->|"1. runsc fscheckpoint<br/>(/ and /workspace, no memory)"| P1["Source Pod"]
            P1 -->|"2. capture written to scratch"| CKPT["Local filesystem snapshot"]
        end

        subgraph TargetNode["Target GPU Node (Resume)"]
            direction TB
            CSI["Checkpoint CSI Driver<br/>(DaemonSet Plugin)"] -->|"Provides snapshot before start"| P2["Restored Pod<br/>(fs-image-path restore,<br/>fresh processes)"]
            P2 -->|"4x parallel read"| PF["Model files on PVC<br/>→ page cache"]
        end

        AO -->|"Creates SnapshotJob CR"| SJ
        AO -->|"Creates restore pod,<br/>runs model prefetch"| P2
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    CR -->|"Watches CR"| AO
    CKPT -->|"3. .tar.zst upload"| S3
    S3 -.->|"Downloads snapshot when scheduled"| CSI
```

### What Is Preserved

| Preserved on resume | Lost on resume (starts fresh) |
|---|---|
| RootFS: installed binaries, applications, system libraries, Python packages, configuration files | Running processes |
| CephFS PVC (`/workspace`): workspace files, model cache, training checkpoints | CPU RAM |
| Runtime identity: name, ports, plan, template, GPU count | GPU memory: model weights, KV cache, tensors |

### Eligibility and Pre-requisites

For a runtime to support pause and resume, it must meet the following requirements:

1. **gVisor Runtime Environment (`runsc`):** The pod must run under gVisor with the
   `runsc-root-self` RuntimeClass (NVIDIA GPU support with `nvproxy`, root overlay held by
   gVisor with `overlay2 = "root:self"`). `runsc fscheckpoint` captures the filesystem
   that gVisor holds; standard container runtimes (such as `runc`) have no equivalent.
2. **Supported Billing Plans:** Both On-Demand and Reserved plans are supported:
   - *On-Demand:* GPU compute billing freezes to **$0.00** upon pause, and the GPU is released to the shared pool.
   - *Reserved:* The user can still pause/resume their workload; existing committed reservation terms continue under their contract.

There is no GPU memory requirement. In the PoC, runtimes using 18–31 GB of GPU memory were
paused and resumed.

---

### Pause Flow

The pause flow is the same for every template.

When a user triggers Pause (`POST .../airuntimes/{id}/pause`), the runtime is paused as follows:

1. **User Request & Validation:**
   The customer calls `/pause`. `airuntime-service` checks permissions, verifies the
   runtime is in `Running` phase and eligible, creates a snapshot record with status
   `pending` in the database, and transitions runtime phase to `Pausing`.
2. **Spec Patch via Kubernetes API Server:**
   `airuntime-service` patches `spec.paused = true` on the `AIRuntime` Custom Resource
   (CR) in the **Kubernetes API Server**, returning `202 Pausing` to the user.
3. **SnapshotJob Creation (`airuntime-operator`):**
   `airuntime-operator` watches the `AIRuntime` CR. Upon detecting `spec.paused = true`,
   it creates the `SnapshotJob` CR and keeps it in the **Kubernetes API Server**:
   ```yaml
   apiVersion: sandbox.neevcloud.com/v1alpha1
   kind: SnapshotJob
   metadata:
     name: <snapshot-job-name>
     namespace: <org-project-namespace>
   spec:
     sandboxRef: <runtime-pod>
     mode: snapshot
     snapshotType: filesystem
     sandboxID: <sandbox-id>
   ```
4. **Filesystem Capture (`runsc fscheckpoint`):**
   `sandbox-sr-operator` (`sandbox-snapshot-agent`) watches the API server, claims the
   `SnapshotJob` on its worker node, and captures `/` and `/workspace` to the node's
   scratch directory. It does not capture CPU RAM or GPU memory. The capture took
   0.10–0.17 s in the PoC, and the workload keeps running on the GPU:
   ```bash
   runsc --root /run/containerd/runsc/k8s.io fscheckpoint \
     --image-path=/var/lib/neev-checkpoint-scratch/<namespace>/<snapshot-job-name>/checkpoint \
     --path / \
     --path /workspace \
     --direct \
     --leave-running \
     <container-id>
   ```
5. **Verify the Capture:**
   `runsc fscheckpoint` can exit cleanly and capture nothing. The reconciler checks that
   the archive holds at least one file, and otherwise fails the job with `empty_capture`.
6. **Upload to S3 & SnapshotJob Ready:**
   Compresses the capture with `zstd` to `.tar.zst` and uploads it to S3 bucket
   `airuntime-snapshots` (10.44–14.93 s in the PoC). Updates the `SnapshotJob` to `Ready`
   with `storageURI`, size, `sha256`, `runsc` version and GPU model.
7. **Pod Deletion, Database Record & Teardown:**
   - `airuntime-operator` sees `SnapshotJob` `Ready`, deletes the pod and GPU claim to
     release the physical GPU, and updates the `AIRuntime` phase to `Paused`. Compute
     billing stops ($0.00).
   - `airuntime-service` sees `Paused` phase, saves the S3 URI, size, sha256 and
     `build_descriptor` JSON (pod specifications + node facts) into the snapshot record in
     `airuntime_snapshots`, and sets its status to `ready`.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["airuntime-service"]
        DB[("airuntime-service DB")]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            CR["AIRuntime CR"]
            SJ["SnapshotJob CR<br/>(snapshotType: filesystem)"]
        end

        AO["airuntime-operator"]

        subgraph Node["GPU Node"]
            direction TB
            AG["sandbox-sr-operator"]
            C7["runsc fscheckpoint<br/>(/ and /workspace to node disk,<br/>workload keeps running)"]
            C8["verify capture is not empty"]
            AG -->|"7"| C7
            C7 -->|"8"| C8
        end
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    U -->|"1. POST /pause"| AS
    AS -->|"2. validate Running,<br/>create snapshot record,<br/>phase Pausing"| DB
    AS -->|"3. patch spec.paused = true<br/>(returns 202 Pausing)"| CR
    CR -->|"4. operator watches,<br/>sees spec.paused"| AO
    AO -->|"5. create SnapshotJob<br/>(stored in API server)"| SJ
    SJ -->|"6. agent watches,<br/>claims job for its node"| AG
    C8 -->|"9. zstd + upload"| S3
    AG -->|"10. update SnapshotJob Ready<br/>(URI, size, sha256, runsc version, GPU model)"| SJ
    SJ -->|"11. operator sees Ready"| AO
    AO -->|"12. delete pod + GPU claim,<br/>phase Paused"| CR
    CR -->|"13. status sync: Paused"| AS
    AS -->|"14. save build_descriptor,<br/>stop compute billing"| DB
```

#### Pause Failure

A pause fails only if the capture or the upload fails. The workload is never suspended,
so there is nothing to roll back: the runtime keeps running on the same GPU, and any
partial capture is removed.

| SnapshotJob failure reason | Cause |
|---|---|
| `checkpoint_failed` | `runsc fscheckpoint` returned an error. |
| `empty_capture` | `runsc fscheckpoint` exited cleanly but captured no file. |
| `store_failed` | The upload to S3 failed. |
| `timeout` | The job did not finish within its deadline. |

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["airuntime-service"]
        DB[("airuntime-service DB")]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            CR["AIRuntime CR"]
            SJ["SnapshotJob CR"]
        end

        AO["airuntime-operator"]

        subgraph Node["GPU Node"]
            direction TB
            AG["sandbox-sr-operator"]
            C5["fscheckpoint or upload fails"]
            C6["partial capture removed,<br/>workload untouched"]
            AG -->|"7"| C5
            C5 -->|"8"| C6
        end
    end

    U -->|"1. POST /pause"| AS
    AS -->|"2. validate Running,<br/>create snapshot record,<br/>phase Pausing"| DB
    AS -->|"3. patch spec.paused = true<br/>(returns 202 Pausing)"| CR
    CR -->|"4. operator watches,<br/>sees spec.paused"| AO
    AO -->|"5. create SnapshotJob<br/>(stored in API server)"| SJ
    SJ -->|"6. agent watches,<br/>claims job for its node"| AG
    AG -->|"9. update SnapshotJob Failed<br/>(checkpoint_failed, empty_capture,<br/>store_failed or timeout)"| SJ
    SJ -->|"10. operator sees Failed"| AO
    AO -->|"11. phase Running + PauseFailed,<br/>pod and GPU kept"| CR
    CR -->|"12. status sync: Running"| AS
    AS -->|"13. patch spec.paused = false"| CR
    AS -->|"14. mark snapshot record failed<br/>(failure_reason)"| DB
```

---

### Resume Flow

The resume flow is the same for every template.

When a user triggers Resume (`POST .../airuntimes/{id}/resume`), the runtime is restored as follows:

1. **User Request & Validation:**
   The customer calls `/resume`. `airuntime-service` checks permissions, verifies the
   runtime is in `Paused` phase, and loads the active snapshot record (object storage URI,
   sha256 checksum, size and `build_descriptor`).
2. **Compatibility Check & GPU Reservation:**
   `airuntime-service` compares the snapshot's `build_descriptor` with regional inventory
   to find a node with a free GPU of the same model and a compatible `runsc` build. It
   reserves the GPU on the target node via `inventory-service` and transitions runtime
   phase to `Resuming`.
3. **Spec Patch via Kubernetes API Server (`airuntime-service`):**
   `airuntime-service` patches the runtime's `AIRuntime` CR in the **Kubernetes API
   Server**. These are fields in the CR's `spec`, not labels:
   - `spec.paused = false`;
   - `spec.restore` (new field): the snapshot ID, object storage URI and sha256 checksum.

   ```yaml
   apiVersion: ai.neevcloud.com/v1alpha1
   kind: AIRuntime
   metadata:
     name: <runtime-name>
     namespace: <org-project-namespace>
   spec:
     paused: false
     restore:
       snapshotId: <snapshot_id>
       storageUri: s3://airuntime-snapshots/<namespace>/<runtime_id>/<snapshot_id>.tar.zst
       sha256: <recorded-sha256>
   ```

   `airuntime-service` then returns `202 Resuming` to the customer.
4. **Restore Pod Creation (`airuntime-operator`):**
   `airuntime-operator` watches the `AIRuntime` CR. Upon seeing `spec.restore` set, it
   builds the restore pod from the same image digest, attaches the GPU resource claim and
   the same CephFS PVC, adds the gVisor **filesystem** restore annotation
   (`dev.gvisor.internal.restore.fs-image-path`), and injects the Checkpoint CSI gate
   volume (`ckpt-gate`):
   ```yaml
   metadata:
     annotations:
       dev.gvisor.internal.restore.fs-image-path: /var/lib/neev-checkpoint-scratch/<namespace>/<snapshot-job-name>/checkpoint
   spec:
     runtimeClassName: runsc-root-self
     nodeName: <target-gpu-node>
     containers:
     - name: airuntime
       volumeMounts:
       - name: workspace
         mountPath: /workspace
       - name: ckpt-gate
         mountPath: /var/run/neev-checkpoint-gate
         readOnly: true
     volumes:
     - name: workspace
       persistentVolumeClaim:
         claimName: <same-pvc>
     - name: ckpt-gate
       csi:
         driver: checkpoint.csi.neev.io
         volumeAttributes:
           objectRef: s3://airuntime-snapshots/<namespace>/<runtime_id>/<snapshot_id>.tar.zst
           sha256: <recorded-sha256>
   ```
5. **Scheduling:** The restore pod carries `nodeName` for the reserved node, so it is bound
   directly to the target GPU worker node.
6. **CSI Snapshot Download (Before Container Creation):**
   Before the container is created, the Checkpoint CSI driver on the target node downloads
   the snapshot from S3 into the node's scratch path and verifies its sha256 checksum.
7. **Filesystem Restore & Container Start:**
   gVisor restores the filesystem from `fs-image-path` on top of the container image, and
   the container starts from its entrypoint with fresh processes and a fresh GPU context.
   Installed packages, configuration files and `/workspace` files are in place. The pod
   became Ready 13.97–17.97 s after it was created in the PoC.
8. **Ready:**
   When the pod is Ready, `airuntime-operator` sets phase `Running`. `airuntime-service`
   resumes compute billing, then deletes the snapshot from S3 and deletes the snapshot
   record.
9. **Model Prefetch (4 parallel streams, `airuntime-operator`):**
   Once the container is running, `airuntime-operator` runs the prefetch inside it through
   the Kubernetes exec API. It reads every cached model shard on the PVC with four
   parallel streams, which puts them in the page cache:
   ```bash
   find -L /workspace/.cache/huggingface/hub/models--*/snapshots -name "*.safetensors" \
     | xargs -P4 -I{} dd if={} of=/dev/null bs=16M status=none
   ```
   - It runs in the background and does not hold the runtime's `Running` phase; the
     runtime is usable while it runs, and a model load started during the prefetch reads
     the shards that are already warm from memory.
   - When it finishes, `airuntime-operator` sets the `ModelCacheWarm` condition on the
     `AIRuntime` status. A failed prefetch only leaves the condition unset; it never fails
     the resume.
   - It is skipped when the cached shards add up to more than half of the pod's memory
     limit, since the page cache counts against that limit.
   - A runtime with no cached models finds no files and does nothing.

#### Resume Flow Diagram

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["airuntime-service"]
        DB[("airuntime-service DB")]
        INV["inventory-service"]
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            CR["AIRuntime CR"]
            RP["Restore pod"]
        end

        AO["airuntime-operator"]

        subgraph Node["Target GPU Node"]
            direction TB
            KL["Restore pod bound to this node<br/>(kubelet prepares volumes,<br/>container not started yet)"]
            subgraph CSIPOD["Checkpoint CSI driver<br/>(DaemonSet pod running on this node)"]
                CSI["download snapshot from S3,<br/>verify sha256"]
            end
            R10["gVisor restores filesystem<br/>(fs-image-path)"]
            R11["Container starts from entrypoint<br/>(fresh processes, fresh GPU context,<br/>PVC re-attached)"]
            R12["Model prefetch<br/>(4 parallel streams,<br/>PVC → page cache)"]
            KL -->|"8. before container start,<br/>kubelet calls CSI driver"| CSI
            CSI -->|"10. snapshot ready,<br/>container can start"| R10
            R10 -->|"11"| R11
        end
    end

    S3[("S3 Object Storage<br/>airuntime-snapshots bucket")]

    U -->|"1. POST /resume"| AS
    AS -->|"2. validate Paused,<br/>load snapshot record"| DB
    AS -->|"3. check build_descriptor,<br/>reserve GPU"| INV
    AS -->|"4. patch spec.paused = false,<br/>spec.restore (snapshot ID, URI, sha256)<br/>(returns 202 Resuming)"| CR
    CR -->|"5. operator watches,<br/>sees spec.restore"| AO
    AO -->|"6. create restore pod<br/>(GPU claim, fs-image-path,<br/>CSI volume, same PVC)"| RP
    RP -->|"7. pod bound to<br/>target GPU node"| KL
    S3 -->|"9. download snapshot"| CSI
    R11 -->|"12. pod Ready"| AO
    AO -->|"13. phase Running"| CR
    CR -->|"14. status sync: Running,<br/>resume compute billing"| AS
    AS -->|"15. delete snapshot from S3"| S3
    AS -->|"16. delete snapshot record"| DB
    AO -->|"17. exec prefetch<br/>(background)"| R12
    R12 -->|"18. ModelCacheWarm"| CR
```

#### Why the Model Prefetch Is Needed

Model weights are not in the snapshot. In the PoC, the 15.23 GB
`Qwen/Qwen2.5-7B-Instruct` model was cached on the CephFS PVC, and the vLLM runtime
serving it produced a 453.6 MB snapshot (45.59 MB compressed). On resume the model is
loaded from the PVC with no download, but frameworks read the shards one at a time, and a
single stream read CephFS at only 55.5 MB/s (54.2 MB/s in `runc`, so gVisor is not the
limit). With that single-stream read, the vLLM resume (322.97 s) was slower than a cold
start that downloads the model from Hugging Face (308.15 s).

Reading the shards in parallel first puts them in the page cache:

| Streams | CephFS read rate |
|---|---|
| 1 | 55.5 MB/s |
| 2 | 96.7 MB/s |
| 3 | 116.6 MB/s |
| **4** | **104.4–125.7 MB/s** |

Four streams saturated the node's 1 Gbps (125 MB/s) ceiling; more streams gave no further
gain. After the four-stream prefetch, weight loading took **3.90 s** (vLLM) and **2.61 s**
(PyTorch), and the resume became faster than a cold start:

| Template | Cold start | Resume, 1 stream | Resume, 4-stream prefetch |
|---|---|---|---|
| vLLM | 308.15 s | 322.97 s | **224.49 s** |
| PyTorch | 381.17 s | 353.61 s | **205.27 s** |

---

# AIRuntime Pause and Resume APIs

## API Endpoints

| Operation | Method | Endpoint |
|---|---|---|
| Pause | `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause` |
| Resume | `POST` | `/api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume` |

Both endpoints identify the target AIRuntime through the request path.

---

## 1. Pause AIRuntime

Initiates the pause operation for a running AIRuntime.

**Endpoint**

```http
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/pause
```

**Immediate Response `(202 Accepted)`**

Returned immediately after `airuntime-service` patches `spec.paused = true`. The filesystem snapshot runs in the background:

```json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "project": "prj-7f3k2m9q",
  "templateID": "tpl-vllm",
  "templateName": "vLLM Inference Server",
  "gpuConfigID": "gpu-cfg-rtx5090-32gb",
  "planId": "gpu-rtx5090-on-demand",
  "gpuCount": 1,
  "status": "Pausing",
  "reason": null,
  "ports": [
    {
      "port": 8000,
      "protocol": "TCP",
      "exposureType": "Public"
    }
  ],
  ...
}
```

**Once Pause Completes (GET .../airuntimes/{id} -> 200 OK)**

After the filesystem snapshot is uploaded to S3, the pod is deleted and the GPU is freed:

```json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "project": "prj-7f3k2m9q",
  "templateID": "tpl-vllm",
  "templateName": "vLLM Inference Server",
  "gpuConfigID": "gpu-cfg-rtx5090-32gb",
  "planId": "gpu-rtx5090-on-demand",
  "gpuCount": 1,
  "status": "Paused",
  "reason": null,
  "ports": [
    {
      "port": 8000,
      "protocol": "TCP",
      "exposureType": "Public"
    }
  ],
  ...
}
```

**Error Responses**

| HTTP Status | Error Code | Description |
|---|---|---|
| `400` | `invalid_status` | The AIRuntime is not in the `Running` state. |
| `400` | `pause_not_supported` | The AIRuntime does not meet the pause eligibility requirements, such as not running under gVisor or using an unsupported plan. |
| `401` | `unauthorized` | The request is not authenticated or authorized. |
| `404` | `not_found` | The specified AIRuntime does not exist in the requested project. |
| `500` | `internal_server_error` | An unexpected error occurred while processing the request. |

**Asynchronous Pause Failure**

The pause request returns `202 Pausing` first; the snapshot is taken afterwards on the GPU node. If the capture or upload fails, the pause fails and is recorded as follows:

1. `sandbox-sr-operator` marks the `SnapshotJob` `Failed` with one of `checkpoint_failed`, `empty_capture`, `store_failed` or `timeout`.
2. `airuntime-operator` sets the AIRuntime phase back to `Running`. The workload was never interrupted.
3. `airuntime-service` updates the snapshot record created for this pause in `airuntime_snapshots`:

   | Column | Value |
   |---|---|
   | `status` | `failed` |
   | `failure_reason` | the SnapshotJob failure reason, e.g. `store_failed` |

## 2. Resume AIRuntime

Initiates the resume operation for a paused AIRuntime.

**Endpoint**

```http
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/airuntimes/{airuntime_id}/resume
```

**Immediate Response `(202 Accepted)`**

Returned immediately after a GPU is reserved and the `AIRuntime` CR is patched with `spec.restore`:

```json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "project": "prj-7f3k2m9q",
  "templateID": "tpl-vllm",
  "templateName": "vLLM Inference Server",
  "gpuConfigID": "gpu-cfg-rtx5090-32gb",
  "planId": "gpu-rtx5090-on-demand",
  "gpuCount": 1,
  "status": "Resuming",
  "reason": null,
  "ports": [
    {
      "port": 8000,
      "protocol": "TCP",
      "exposureType": "Public"
    }
  ],
  ...
}
```

**Once Resume Completes `(GET .../airuntimes/{id} -> 200 OK)`**

After the filesystem is restored, the container starts on the new GPU and passes its readiness check:

```json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "my-vllm-runtime",
  "region": "as-south-1",
  "project": "prj-7f3k2m9q",
  "templateID": "tpl-vllm",
  "templateName": "vLLM Inference Server",
  "gpuConfigID": "gpu-cfg-rtx5090-32gb",
  "planId": "gpu-rtx5090-on-demand",
  "gpuCount": 1,
  "status": "Running",
  "reason": null,
  "ports": [
    {
      "port": 8000,
      "protocol": "TCP",
      "exposureType": "Public"
    }
  ],
  "storage": {
    "type": "persistent-network",
    "capacityGb": 100,
    "volumeId": "vol-cephfs-7f3k2m9q"
  },
  "ipAddress": "10.244.3.42",
  "uiAccess": {
    "url": "https://my-vllm-runtime.prj-7f3k2m9q.neevcloud.ai"
  },
  "sshAccess": {
    "host": "ssh.as-south-1.neevcloud.ai",
    "port": 30255,
    "username": "root"
  },
  "createdAt": "2026-11-20T10:30:00Z",
  "updatedAt": "2026-11-30T08:55:28Z"
}
```

**Error Responses**

| HTTP Status | Error Code | Description |
|---|---|---|
| `400` | `invalid_status` | The AIRuntime is not in the `Paused` state. |
| `400` | `snapshot_incompatible` | No node in the region has the required GPU model and a `runsc` build that can apply the snapshot. |
| `400` | `insufficient_resources` | No matching GPU resources are currently available. The AIRuntime remains paused and can be resumed when resources become available. |
| `401` | `unauthorized` | The request is not authenticated or authorized. |
| `404` | `not_found` | The specified AIRuntime does not exist in the requested project. |
| `500` | `internal_server_error` | An unexpected error occurred while processing the request. |

---

### Database Schema

Snapshot records are tracked in `airuntime_snapshots`. One record is created for every pause attempt:

```sql
CREATE TABLE airuntime_snapshots (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    airuntime_id UUID NOT NULL REFERENCES airuntimes(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    status VARCHAR(16) NOT NULL,          -- pending, ready, failed
    failure_reason VARCHAR(64),           -- checkpoint_failed, empty_capture, store_failed, timeout, resume_failed
    storage_uri TEXT,                     -- set when ready
    size_bytes BIGINT,                    -- set when ready
    sha256 TEXT,                          -- set when ready
    build_descriptor JSONB,               -- set when ready
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_airuntime_snapshots_airuntime_id ON airuntime_snapshots(airuntime_id);
```

- **Status:** a record is created `pending` when the pause is accepted. It becomes `ready` when the snapshot is uploaded, with `storage_uri`, `size_bytes`, `sha256` and `build_descriptor` filled in, or `failed` when the pause fails, with only `failure_reason` set. These columns are nullable because a failed attempt has no snapshot.
- **Failure reason:** the reason a pause failed is stored only here, in `failure_reason`. It is not stored on the runtime.

**Example: how one snapshot record is filled** (size from the PoC vLLM snapshot; hashes are illustrative)

| Request / event | id | airuntime_id | name | status | failure_reason | storage_uri | size_bytes | sha256 | build_descriptor | created_at | updated_at |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `POST /pause` accepted | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `pending` | `NULL` | `NULL` | `NULL` | `NULL` | `NULL` | `10:00:00` | `10:00:00` |
| Pause succeeded | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `ready` | `NULL` | `s3://airuntime-snapshots/.../sj-9f1c.tar.zst` | 45.59 MB | `3a7bd3e2...` | `{"image": "...@sha256:...", "runscVersion": "runsc-20261109", "gpuModel": "RTX 5090", "gpuCount": 1, ...}` | `10:00:00` | `10:00:15` |
| Pause failed (upload) | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `failed` | `store_failed` | `NULL` | `NULL` | `NULL` | `NULL` | `10:00:00` | `10:00:15` |
| Resume failed | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `ready` | `resume_failed` | `s3://airuntime-snapshots/.../sj-9f1c.tar.zst` | 45.59 MB | `3a7bd3e2...` | `{"image": "...@sha256:...", ...}` | `10:00:00` | `12:05:00` |
| Resume succeeded | record deleted | | | | | | | | | | |

A pause ends as either `ready` or `failed`, never both. A `ready` record is deleted only after a successful resume.
- **Automatic Cleanup (`ON DELETE CASCADE`):** If the customer deletes the AIRuntime, all associated snapshots are automatically pruned.
- **Fast Pre-check:** `build_descriptor` stores the image digest, `runsc` version and GPU model for compatibility validation during resume, before any GPU is reserved.

---

### Billing

Billing follows strict event ordering:

**GPU Compute Billing Freezes Immediately on Pause:**
- As soon as the `SnapshotJob` completes and the pod is deleted, `airuntime-service` sends `lifecycle_action: "pause"` to `billing-service`.
- The GPU compute charge drops to **$0.00 immediately**.

**Snapshot Storage Billed Without Grace Period:**
- Once uploaded, snapshot size (`capacity_gb`) is sent to `billing-service` (`product_id: "storage"`, `storage_type: "snapshot"`, `lifecycle_action: "create"`).
- Storage is billed hourly for as long as the snapshot exists. PoC snapshots were 46–164 MB compressed.
- The CephFS PVC keeps being billed at its own network-storage rate while the runtime is paused, as it is today for a stopped runtime.

**Billing when Pause Fails:**
- The runtime remains in `Running` status; normal compute billing continues unchanged since the workload was not interrupted.

**Billing on Resume:**
- Compute charges resume once the new pod is Ready. The snapshot is deleted from S3, terminating snapshot storage charges.

---

### Infrastructure Changes

The infrastructure requirements needed on GPU nodes running pausable runtimes:

1. **Configure `runsc` (`runsc-root-self` RuntimeClass) with:**
   - `nvproxy = "true"`
   - `overlay2 = "root:self"`
2. **Filesystem capture in `sandbox-sr-operator`:**
   - `snapshotType: filesystem` runs `runsc fscheckpoint` with `--path /` and `--path /workspace`, verifies the capture is not empty, and uploads the `.tar.zst` to S3.
3. **Checkpoint CSI driver (`checkpoint.csi.neev.io`):**
   - Deployed on every GPU node that can receive a resume.
4. **`airuntime-operator` exec permission:**
   - RBAC for `pods/exec` in runtime namespaces, to run the model prefetch in the restored container.
5. **GPU Device Bind Mount:**
   - The GPU Operator creates the GPU device files under `/run/nvidia/driver/dev`, but `runsc` looks for them in host `/dev`. Bind-mount `/run/nvidia/driver/dev/nvidia*` to host `/dev/nvidia*` on each GPU node so the sandbox can access the GPU.

`cuda-checkpoint` is not needed on the nodes or mounted into runtime pods.

---

### Security and Tenancy

- **Encryption:** Snapshots are encrypted at rest (S3 SSE) and in transit (TLS).
- **Integrity:** The CSI driver verifies the snapshot's sha256 before the container starts.
- **Tenant Isolation:** Snapshots are strictly scoped to their organization, project, and region.
- **Access Control:** Only authenticated, authorized users with access to the runtime can trigger pause or resume.
- **Audit Logging:** Every lifecycle transition is recorded in the platform audit log.

---

### Trade-offs

- **In-memory state is not preserved:** running processes, loaded models, KV cache and in-progress training steps are lost. Resume behaves like a start with the user's installed environment already in place. Training jobs continue only from checkpoints they wrote to `/workspace`.
- **Model reload on resume:** models are loaded again from the PVC. The four-stream prefetch keeps the resume faster than a cold start (224.49 s vs 308.15 s for vLLM), but the first model load still waits for the CephFS read, which is capped at the node's ~125 MB/s.
- **Prefetch uses pod memory:** the prefetched shards sit in the page cache, which counts against the pod's memory limit. The prefetch is skipped when the shards exceed half of that limit.
- **Writes after the capture are lost:** the capture runs with `--leave-running`, so RootFS changes made between the capture and the pod deletion are not in the snapshot. Writes to the PVC are not affected.
- **Snapshot size grows with RootFS writes:** a user who installs many large packages produces a larger snapshot and a longer upload.

---

### PoC Results

PoC report: `poc/gvisor-gpu/FILESYSTEM_ONLY_SNAPSHOT_POC_REPORT.md`.

| | |
|---|---|
| **Environment** | Dev cluster (`gpu-gvisor-poc`) |
| **Runtime** | `runsc-root-self` (`runsc-20261109`) |
| **Nodes** | `stg-nc-workload1-worker-4` (RTX PRO 6000 Blackwell 96 GB), `stg-nc-workload1-worker-3` (RTX 5090 32 GB) |
| **Model** | `Qwen/Qwen2.5-7B-Instruct`, 15.23 GB, cached on the CephFS PVC |

**Steps:** deploy the workload under `runsc-root-self` with CephFS at `/workspace`; write a
marker file to the RootFS (`/root/test_rootfs.txt`) and to `/workspace`
(`/workspace/test_pvc.txt`) and install `jq`; create a `SnapshotJob` with
`snapshotType: filesystem`; delete the source pod to release the GPU; create the restore
pod with the `fs-image-path` annotation and the CSI gate volume; verify the marker files
and `jq --version` in the restored pod.

| Template | VRAM used | Cold start | Snapshot (on disk / compressed) | Capture + upload | Pod Ready after restore | Resume, 1 stream | Resume, 4-stream prefetch | Restore in another workload | Result |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| PyTorch Ubuntu 24.04 | 18,417 MB | 381.17 s | 827.3 MB / 164.25 MB | 0.17 s + 14.93 s | 16.02 s | 353.61 s | **205.27 s** | ✅ | **Pass** |
| vLLM | 31,040 MB | 308.15 s | 453.6 MB / 45.59 MB | 0.13 s + 10.44 s | 13.97 s | 322.97 s | **224.49 s** | ✅ | **Pass** |
| Triton (vLLM backend) | 22,469 MB | 151.6 s | 381.4 MB / 56.01 MB | 0.10 s + 13.40 s | 17.97 s | not measured | not measured | ✅ | **Pass** |

---

### Open Questions

- **Pause/Resume Support for Reserved Plans:** Since customers on Reserved plans have committed contracts where billing continues regardless of runtime state, should pause/resume be allowed for reserved instances, or restricted strictly to On-Demand plans?
- **Restoring on Different GPU Models:** A filesystem snapshot holds no GPU state, so it could technically resume on a different GPU model (for example RTX 5090 to RTX PRO 6000). Do we allow this, given that plans are priced per GPU model, or keep resume pinned to the same model?
- **Resume Queueing:** If all matching GPUs are currently allocated during resume, should the request be queued automatically or rejected with `400 insufficient_resources`?
- **Snapshot Retention Policy:** What is the maximum duration a paused snapshot is retained before being flagged for deletion?
- **Freezing before capture:** Should the workload be frozen from the start of the capture until the pod is deleted, so no RootFS write is lost in between, at the cost of stopping the workload a few seconds earlier?
- **Prefetch beyond Hugging Face:** The prefetch reads the Hugging Face cache. Should it also cover other model locations on the PVC (for example Ollama or ComfyUI model directories)?

---

### Rejected Approaches

#### 1. Full Memory + CUDA Checkpoint (`cuda-checkpoint` + `runsc checkpoint`)

- **Overview:** Lock CUDA with `cuda-checkpoint --action lock`, copy GPU memory into CPU RAM with `--action checkpoint`, run `runsc checkpoint` to capture CPU RAM and the copied GPU state, and upload it to S3. On resume, `runsc restore` and `cuda-checkpoint --action restore` / `--action unlock` on the new GPU.

**Why It Was Rejected:**
- **Snapshot size:** memory snapshots produce much larger archives (**18–39 GB**) that take significantly more time and bandwidth to upload and store in S3, against 46–164 MB compressed for a filesystem snapshot.
- **GPU memory threshold:** keeping uploads practical needs a VRAM cap (5 GB was proposed), which excludes almost every inference server with a loaded model.
- **Template-specific steps:** vLLM needs `POST /pause` and `POST /sleep` before capture and `/wake_up` and `/resume` after restore; the filesystem snapshot needs no template-specific steps.
- **Node requirements:** every node needs `cuda-checkpoint` installed and mounted into pods, and the GPU model and driver version must match on resume.

#### 2. Summary of Other Rejected Approaches

| Rejected Approach | Overview | Why It Was Rejected |
|---|---|---|
| **vLLM & Triton Weight Offload via PVC** | Drop weights and KV cache from VRAM through the server's API (vLLM `/sleep?level=2`, Triton `/unload`), take a small process snapshot (~124 MB) with `cuda-checkpoint` + `runsc checkpoint`, and reload weights from the PVC on resume. | - Works only for templates with an unload API.<br/>- Still needs `cuda-checkpoint` and a matching GPU and driver.<br/>- Still reloads weights on resume, which the filesystem snapshot also does, for every template. |
| **Re-downloading Models from Central S3 (`validated-models`)** | Clear the model from GPU memory, take a small process snapshot (< 500 MB), and reload weights from the platform's model library on resume. | - Applies only to models from the platform library.<br/>- Same `cuda-checkpoint` and same-GPU requirements as above. |
| **CPU-Only Snapshot (skipping `cuda-checkpoint`)** | `runsc checkpoint` of CPU RAM only, on a running GPU workload. | - gVisor panics (`nvproxy: object handle is not restorable`) while processes hold the GPU.<br/>- The restored process would have no GPU memory or CUDA context. |
| **External KV Cache Offload (LMCache / Redis)** | Offload the KV cache to an external regional Redis cluster. | - Requires managing Redis clusters in every region; reserved for `aimodel` serving-level cache sharing. |
