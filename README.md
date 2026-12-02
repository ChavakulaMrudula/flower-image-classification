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

The architecture is structured around three components:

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
        end

        AO -->|"Creates SnapshotJob CR"| SJ
        AO -->|"Creates restore pod"| P2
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

---

### Implementation Plan

#### Overview

On pause, the container's RootFS (installed packages, binaries and configuration) is
saved to S3 with `runsc fscheckpoint`, the pod is deleted and the GPU is released. On
resume, a new pod starts on any node with the same GPU model, the RootFS is restored on
top of the same image, and the same CephFS PVC is attached again. Only running processes
and memory start fresh.

The CephFS PVC (`NEEV_WORKSPACE_DIR`) holds the user's files and every template's model
and package caches. It is kept across pause and never copied into the snapshot, so the
snapshot stays small (45.59–164.25 MB in the PoC, with 15.23 GB of models on the PVC).

Because models stay on CephFS, nothing is downloaded again on resume, but the model files
must be read back from CephFS when the model is loaded. Frameworks read these files one
after another over a single stream at about 55.5 MB/s, so a resumed runtime can take
longer to load its model than a cold start that downloads it. To fix this, a small background
program runs inside the runtime. When the user starts loading a
model, it reads the model's files 4 at a time instead of one by one, which is about twice
as fast (104.4–125.7 MB/s). The files are then already in memory when the framework
needs them, and the model loads faster than in a cold start. If the user does not load a
model, the program stays idle and uses no memory.

#### Part 1: Filesystem Capture (`runsc fscheckpoint`)

**Today.** `sandbox-sr-operator` runs `runsc fscheckpoint` with only `--path /workspace`.
The RootFS is not captured, so everything the user installed is lost when the pod is
deleted.

**Change.** `fsCheckpointArgs` passes both paths:

```bash
runsc --root /run/containerd/runsc/k8s.io fscheckpoint \
  --image-path=/var/lib/neev-checkpoint-scratch/<namespace>/<snapshot-job-name>/checkpoint \
  --path / \
  --path /workspace \
  --direct \
  --leave-running \
  <container-id>
```

| Flag | Why |
|---|---|
| `--path /` | Captures the RootFS writable layer: packages, binaries, configuration. |
| `--path /workspace` | Keeps the existing workspace path in the capture. The 15 GB of weights on the PVC stay on CephFS, so the snapshot stays small. |
| `--direct` | Writes `multitar.img` with `O_DIRECT` when the scratch filesystem supports it, so the capture does not fill the container's page cache while the workload runs. |
| `--leave-running` | The workload keeps running on the GPU during the capture (0.10–0.17 s in the PoC). If anything fails, the runtime is untouched. |

#### Part 2: Model Prefetch

**Problem.** After a resume, the model files are already on the PVC, so the model does not
have to be downloaded again. However, a large model is split into several shard files,
and frameworks read them one at a time over a single CephFS connection. This reads at only
**55.5 MB/s**, so loading a model from the PVC can take longer than a cold start that
downloads it from the internet.

**What the PoC showed.** Reading all the shards at the same time, with 4 parallel
streams, raised the read speed to **104.4–125.7 MB/s**, about twice as fast. With the
shards read this way before loading, resume became faster than a cold start.

**Implementation.** `airuntime-operator` adds a new volume to every runtime pod that has a
PVC and keeps a small background program in that volume. When the container starts, this
background program starts running.

This program watches the processes running in the container: every 2 seconds it looks at
which files each process has opened. On resume, when the user tries to load a model stored
on the PVC, the framework opens the model's first file, and the program sees it. It then
finds the other files of the same model and reads all of them from the PVC into RAM with
4 parallel streams, so the framework finds them already in RAM and the model loads
faster. Until a model is loaded, the program reads nothing. It does not load all the
cached files into RAM at resume, because that would waste RAM if the user does not load a
model.

Step by step:

1. **Idle watcher.** The program runs in the background in every AIRuntime pod
   that has a PVC (`NEEV_WORKSPACE_DIR`). Every 2 s it checks `/proc/<pid>/fd` and
   `/proc/<pid>/maps`. While no model is loaded it reads nothing from storage and uses no
   memory for cache.
2. **Load detection.** When a process starts reading a model file stored on the PVC, the
   watcher notices it and finds all the other files that belong to the same model.
3. **4-stream read.** It reads the model's files from the PVC into RAM with **4 parallel
   streams**, so the framework finds them already in memory.
4. **50% memory guard.** Before reading, the model's total size is checked against the
   pod's memory limit. A model larger than **50%** of the limit is skipped, to keep RAM
   headroom and avoid OOM kills.
5. Each model is read once per pod. Nothing is stored in the database.

---

### Pause Flow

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
   it creates the `SnapshotJob` CR in the **Kubernetes API Server**:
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


When a user triggers Resume (`POST .../airuntimes/{id}/resume`), the runtime is restored as follows:

1. **User Request & Validation:** The customer calls `/resume`. `airuntime-service` checks permissions, verifies the runtime is in `Paused` phase, and loads the active snapshot record (object storage URI, sha256 checksum, size, `snapshot_type`, and `build_descriptor`).

2. **Compatibility Check & GPU Reservation:** `airuntime-service` compares the snapshot's `build_descriptor` with regional inventory to find a node with a free GPU of the same model and a compatible `runsc` build. It reserves the GPU on the target node via `inventory-service` and transitions runtime phase to `Resuming`.

3. **Spec Patch via Kubernetes API Server (`airuntime-service`):** `airuntime-service` patches the runtime's `AIRuntime` CR in the Kubernetes API Server of the region's data-plane cluster (fields in `spec`, not labels). The patch sets:
   - `spec.paused = false`;
   - `spec.restore` (new field): snapshot ID, object storage URI, and sha256 checksum.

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

   The updated CR is saved in the Kubernetes API Server, where `airuntime-operator` watches it. `airuntime-service` then returns `202 Resuming` to the customer.

4. **Pod Creation & Resource/Gate Attachment (`airuntime-operator`):** `airuntime-operator` watches the `AIRuntime` CR from the API server. Upon seeing `spec.restore` set, it builds the restore pod from the same image digest, attaches the GPU resource claim and CephFS PVC, adds the gVisor filesystem restore annotation (`dev.gvisor.internal.restore.fs-image-path`), and injects the Checkpoint CSI gate volume (`ckpt-gate`):

   ```yaml
   metadata:
     annotations:
       dev.gvisor.internal.restore.fs-image-path: /var/lib/neev-checkpoint-scratch/<namespace>/<snapshot-job-name>/checkpoint
   spec:
     nodeName: <target-gpu-node>
     volumes:
     - name: ckpt-gate
       csi:
         driver: checkpoint.csi.neev.io
         volumeAttributes:
           objectRef: s3://airuntime-snapshots/<namespace>/<runtime_id>/<snapshot_id>.tar.zst
           sha256: <recorded-sha256>
   ```

   `airuntime-operator` submits this restore pod to the Kubernetes API Server.

5. **Scheduling:** `airuntime-reconciler` reads the restore pod from the Kubernetes API Server and schedules it onto the reserved GPU worker node (`nodeName`).

6. **CSI Snapshot Download (Before Container Creation):** Before starting the container, the Checkpoint CSI driver (`checkpoint.csi.neev.io`) on that node downloads the snapshot from S3 into `/var/lib/neev-checkpoint-scratch/<namespace>/<snapshot-job-name>/checkpoint/` and verifies its sha256 checksum.

7. **`runsc` Filesystem Restore & Container Startup:** gVisor restores the container's RootFS from the checkpoint directory (`fs-image-path`), re-attaches the PVC, and starts the container fresh with the background prefetch watcher running. Once the pod is Ready, compute billing resumes and the S3 snapshot is deleted.

8. **Model Reload & Prefetch:** When the user reloads the model, it reads from the PVC instead of re-downloading from the internet. As soon as the first shard opens, the prefetch watcher reads the remaining shards across 4 parallel streams into RAM (unless the model exceeds 50% of pod memory), so those shards load from RAM rather than a slow single CephFS stream.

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
```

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
    snapshot_type VARCHAR(16) NOT NULL DEFAULT 'filesystem', -- filesystem (future: memory/full)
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

- **Snapshot type:** records whether the snapshot is `filesystem` (used in v1) or a future full CPU/GPU memory snapshot, so resume restores it with the matching mode.
- **Status:** a record is created `pending` when the pause is accepted. It becomes `ready` when the snapshot is uploaded, with `storage_uri`, `size_bytes`, `sha256` and `build_descriptor` filled in, or `failed` when the pause fails, with only `failure_reason` set. These columns are nullable because a failed attempt has no snapshot.
- **Failure reason:** the reason a pause failed is stored only here, in `failure_reason`. It is not stored on the runtime.

**Example: how one snapshot record is filled** (size from the PoC vLLM snapshot; hashes are illustrative)

| Request / event | id | airuntime_id | name | snapshot_type | status | failure_reason | storage_uri | size_bytes | sha256 | build_descriptor | created_at | updated_at |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `POST /pause` accepted | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `filesystem` | `pending` | `NULL` | `NULL` | `NULL` | `NULL` | `NULL` | `10:00:00` | `10:00:00` |
| Pause succeeded | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `filesystem` | `ready` | `NULL` | `s3://airuntime-snapshots/.../sj-9f1c.tar.zst` | 45.59 MB | `3a7bd3e2...` | `{"image": "...@sha256:...", "runscVersion": "runsc-20261109", "gpuModel": "RTX 5090", "gpuCount": 1, ...}` | `10:00:00` | `10:00:15` |
| Pause failed (upload) | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `filesystem` | `failed` | `store_failed` | `NULL` | `NULL` | `NULL` | `NULL` | `10:00:00` | `10:00:15` |
| Resume failed | `9f1c...` | `a1b2...` | `snap-my-vllm-runtime-pause` | `filesystem` | `ready` | `resume_failed` | `s3://airuntime-snapshots/.../sj-9f1c.tar.zst` | 45.59 MB | `3a7bd3e2...` | `{"image": "...@sha256:...", ...}` | `10:00:00` | `12:05:00` |
| Resume succeeded | record deleted | | | | | | | | | | | |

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
2. **NVIDIA `cuda-checkpoint` Tooling:**
   - Install NVIDIA `cuda-checkpoint` on each node (`/opt/cuda-checkpoint/`) and mount it into runtime pods to freeze CUDA kernels and detach/re-attach GPU memory.
3. **GPU Device Bind Mount:**
   - The GPU Operator creates the GPU device files under `/run/nvidia/driver/dev`, but `runsc` looks for them in host `/dev`. Bind-mount `/run/nvidia/driver/dev/nvidia*` to host `/dev/nvidia*` on each GPU node so the sandbox can access the GPU.

---

### Security and Tenancy

- **Encryption:** Snapshots are encrypted at rest (S3 SSE) and in transit (TLS).
- **Integrity:** The CSI driver verifies the snapshot's sha256 before the container starts.
- **Tenant Isolation:** Snapshots are strictly scoped to their organization, project, and region.
- **Access Control:** Only authenticated, authorized users with access to the runtime can trigger pause or resume.
- **Audit Logging:** Every lifecycle transition is recorded in the platform audit log.

---

### Trade-offs

- **In-memory state is not preserved:** Running processes, loaded model weights in VRAM,
  KV cache, and in-progress training steps are not saved. On resume, workloads restart from
  their entrypoint with RootFS packages, configs, and PVC data intact, and resume training
  from checkpoints written to `/workspace`.


### Open Questions

- **Support Pause/Resume on Reserved Plans?** Reserved customers already reserve a GPU for
  a fixed term (multiple months) and pay regardless of runtime state, so pausing only
  releases the GPU without saving on compute billing. Should pause and resume be enabled for
  Reserved plans, or limited to On-Demand plans only?

---

### Rejected Approaches

| Rejected Approach | Why It Was Rejected |
|---|---|
| **Full Memory + CUDA Checkpoint (`cuda-checkpoint` + `runsc checkpoint`)** | - **Snapshot size:** produces **18–39 GB** archives (slow upload/storage) vs **46–164 MB** compressed for a filesystem snapshot.<br/>- **GPU memory cap:** practical uploads require a ~5 GB VRAM limit, excluding almost every inference server.<br/>- **Template-specific steps:** vLLM requires `/pause` + `/sleep` before capture and `/wake_up` + `/resume` on restore.<br/>- **Node/GPU coupling:** requires `cuda-checkpoint` on every node and pod, plus matching GPU model and driver on resume. |
| **vLLM & Triton Weight Offload via PVC** | - Works only for templates with an unload API.<br/>- Still needs `cuda-checkpoint` and a matching GPU and driver.<br/>- Still reloads weights on resume, which the filesystem snapshot also does, for every template. |
| **Re-downloading Models from Central S3 (`validated-models`)** | - Applies only to models from the platform library.<br/>- Same `cuda-checkpoint` and same-GPU requirements as above. |
| **CPU-Only Snapshot (skipping `cuda-checkpoint`)** | - gVisor panics (`nvproxy: object handle is not restorable`) while processes hold the GPU.<br/>- The restored process would have no GPU memory or CUDA context. |
