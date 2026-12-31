# RFC: Pause and Resume for AI Models

**Status:** Draft

## Summary

Add pause and resume for AI model deployments. Pause saves the running vLLM process to S3 as a checkpoint, releases the GPU and stops compute billing. Resume restores the same vLLM process on any available GPU of the same type and loads the model weights from S3, so vLLM continues from its saved state instead of starting again. The endpoint URL and configuration stay the same.

Pause and resume are available only for deployments where the user opts in at creation.

## Problem Statement

Deployed AI models keep all their GPUs reserved until they are deleted, and compute billing continues even while they are idle. Deleting a model releases the GPUs and ends compute billing, but the running vLLM process, endpoint URL and configuration are lost. Users must then deploy the model again, wait for it to start from the beginning, and update their applications with the new endpoint.

This RFC adds **pause** and **resume** for AI models. Pause saves the running vLLM process, releases the GPUs and stops compute billing, while the endpoint URL and configuration are kept. Resume restores the saved vLLM process on any free GPU of the same type, with no change needed in the user's applications.

To preserve the running state, pause takes a **checkpoint** of the vLLM process, including its **CUDA memory**, **CPU memory** and **container files**, and stores it in S3. Model weights are excluded, because they are already stored in S3 and are loaded from there on resume. This keeps the checkpoint small.

Pause and resume are an option the user enables while creating the model deployment (`persist_model_state`). When enabled, the model runs under gVisor (`runsc`) and its running vLLM process is preserved across pause and resume. When not enabled, it runs under `runc` as today, and pause and resume are not available.

## Goals

- **Pause and resume:** Let users pause a model when it is not needed and resume it later.
- **Release GPU:** Release the GPU while the model is paused.
- **Same deployment:** Keep the endpoint URL and deployment configuration unchanged after resume.
- **Opt-in pause and resume:** Let users choose, while creating the model deployment, whether it can be paused and resumed.
- **Saved state:** Save the running vLLM process on pause and restore it on resume.
- **Any available GPU:** Resume on any free GPU of the same type, not only the original one.
- **Pause failure:** If a pause fails, keep the model running, show an error message in the console and send an email. The user can try again.
- **Resume failure:** If a resume fails, keep the model paused, do not charge for it, show an error message in the console and send an email. The user can try again.

## Non-Goals

- **Node-local weight cache** or pre-warming a node before resume.
- **Changing the GPU type, GPU count or config** while paused.
- **Pause and resume for deployments that did not opt in**, including deployments that already run today on `runc`.
- **Pause and resume for Bring your own models.** Their weights are not stored in our S3, and saving them would add significant latency and storage.

## Future Goals

- Keep the KV cache across pause and resume. For now, the model starts with a fresh KV cache after resume.
- Support pause and resume for Bring your own models.
- Pause a model automatically when it is idle, and resume it automatically on the first request.
- Use golden snapshots: build one checkpoint for each combination of model, GPU type and version ahead of time, so that pause does not need to save anything.

## Requirements

### Functional

| # | Requirement |
|---|---|
| F1 | `POST /pause` on a `ready` model first sets the status to `pausing` and returns `202`. The running vLLM process is saved to S3. The status becomes `paused` only when no pod and no GPU claim are left |
| F2 | `POST /resume` on a `paused` model first sets the status to `resuming`, before any GPU is reserved, and returns `202` once a GPU is reserved. The saved vLLM process is restored from S3. The status becomes `ready` only when the model is healthy, with the same endpoint URL, configuration and replica count |
| F3 | Pause and resume are idempotent. Duplicate or concurrent requests return `202` but never start a second pause or resume |
| F4 | Only a running model (status `ready`) that opted in at creation can be paused. Other requests are rejected with a clear error message, except for the duplicates in F3 |
| F5 | Resume requires enough credits, a free GPU of the same type, and the model weights in S3. If any of these is missing, the request is rejected with a clear error message and the model stays `paused` |
| F6 | If a pause fails, the model keeps running and its status returns to `ready`. The user sees the reason in the console and gets an email |
| F7 | If the checkpoint cannot be restored, resume starts a new vLLM process and loads the weights from S3. If the resume still fails, the model stays `paused`. The user sees the reason in the console and gets an email |
| F8 | Pause and resume are not available for deployments that did not opt in, or for Bring your own models. The request is rejected with a clear error message |
| F9 | `persist_model_state` is set at creation, is `false` by default and cannot be changed later. When enabled, the model runs under gVisor (`runsc`) and can be paused and resumed. When not enabled, it runs under `runc`, and pause and resume are not available |

### Non-functional

| # | Area | Requirement |
|---|---|---|
| N1 | Pause time | The GPU is released within 5 minutes of the pause request |
| N2 | Resume time | The model is `ready` within 30 minutes of the resume request. Otherwise it goes back to `paused` |
| N3 | Billing | After a successful pause, the user is not charged from the pause request until the model is `ready` again, even if billing-service is down for some time |
| N4 | Security | A customer can never read another customer's checkpoint or call vLLM's internal endpoints |
| N5 | GPU availability | A model can resume on any free GPU of the same type in its region, not only on the original GPU |
| N6 | Monitoring | Metrics show how long pause and resume take, the checkpoint size, how many pauses fail and why, and how many resumes start without the saved state and why |

## Design

### What is saved and restored

| State | On pause | On resume |
|---|---|---|
| CUDA memory (without weights and KV cache) | Saved | Restored |
| CPU memory (the vLLM process) | Saved | Restored |
| Container files | Saved | Restored |
| Model weights | Dropped | Loaded again from S3 |
| KV cache | Dropped | Starts empty and fills again with new requests |

### Opt in at creation

While creating the model deployment, the user chooses whether it can be paused and resumed, by setting persist_model_state. The default is false, and it cannot be changed after creation.

| `persist_model_state` | Container runtime | Pause and resume |
|---|---|---|
| `false` (default) | `runc` | Not available |
| `true` | gVisor (`runsc`) | Pause saves the running vLLM process. Resume restores it and loads the weights from S3 |

**Bring your own models** do not support pause and resume. Their weights are not stored in our S3, and saving them would add significant latency and storage.

### Pause flow

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]:::store

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["aimodels-service"]:::cp
        DB[("aimodels-service DB<br/>aimodels,<br/>aimodel_snapshots")]:::store
        BS["billing-service"]:::cp
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            SJ["SnapshotJob CR"]:::dp
            LI["LLMInferenceService CR<br/>(model, vLLM settings,<br/>GPU claim template name)"]:::dp
        end
        KC["KServe controller"]:::dp

        subgraph Node["GPU node"]
            direction TB
            AG["sr-agent"]:::dp
            V2["vLLM paused<br/>(running requests finished,<br/>no new requests)"]:::dp
            V3["vLLM asleep<br/>(weights and KV cache dropped)"]:::dp
            V4["CUDA checkpoint<br/>(CUDA memory to CPU,<br/>GPU detached)"]:::dp
            V5["gVisor checkpoint<br/>(vLLM process to node disk)"]:::dp
            RC["vLLM pod and its ResourceClaim"]:::dp
            AG -->|"5. pause vLLM"| V2
            V2 -->|"6. sleep level 2"| V3
            V3 -->|"7. lock and checkpoint"| V4
            V4 -->|"8. runsc checkpoint"| V5
        end
    end

    S3[("S3 Object Storage<br/>aimodel-snapshots bucket")]:::star

    U -->|"1. POST /pause"| AS
    AS -->|"2. check model is ready,<br/>status pausing<br/>(returns 202)"| DB
    AS -->|"3. create snapshot record (pending)<br/>and SnapshotJob"| SJ
    SJ -->|"4. sr-agent picks up the job"| AG
    V5 -->|"9. compress and upload"| S3
    AG -->|"10. job Ready<br/>(location, size, sha256)"| SJ
    AS -->|"11. snapshot record ready,<br/>set stop annotation"| LI
    LI -->|"12. controller watches,<br/>sees stop annotation"| KC
    KC -->|"13. remove pod; its ResourceClaim<br/>is deleted, GPU released"| RC
    AS -->|"14. pause event"| BS
    AS -->|"15. status paused"| DB

    classDef cp fill:#e7e6fb,stroke:#6b6be0,color:#20233a
    classDef dp fill:#cdeee7,stroke:#12a594,color:#10302b
    classDef star fill:#ffe6a7,stroke:#d99a1c,stroke-width:2px,color:#3a2c07
    classDef store fill:#e6e9ef,stroke:#5b6472,color:#20233a
```

1. **User request and validation:** The user calls `POST /pause`. `aimodels-service` checks that pause is enabled for the model (`persist_model_state = true`), the model is `ready`, and no benchmark is running. It then sets the status to `pausing` and returns `202`. If the same request is sent again, no second pause is started.
2. **SnapshotJob creation:** `aimodels-service` adds a snapshot record with status `pending` to the database and creates a `SnapshotJob` for the model's pod. `sr-agent`, which runs on the same GPU node as the pod, picks up the job and starts the checkpoint.
3. **Prepare vLLM:** `sr-agent` first pauses vLLM, which waits up to 60 seconds for the running requests to finish. It then puts vLLM to sleep. Sleep level 2 drops the model weights and the KV cache from GPU memory.
   ```http
   POST /pause?mode=wait
   POST /sleep?level=2
   ```
4. **CUDA checkpoint:** `sr-agent` runs `cuda-checkpoint` on each vLLM process that uses a GPU. This copies the remaining CUDA memory to CPU memory and detaches the process from the GPU. If the model uses several GPUs, all of them are detached.
   ```bash
   cuda-checkpoint --action lock --pid <pid>
   cuda-checkpoint --action checkpoint --pid <pid>
   ```
5. **gVisor checkpoint:** `sr-agent` runs `runsc checkpoint` to save the vLLM process to the node's disk. The checkpoint includes the CPU memory, the CUDA memory copied in step 4, and the container files. The container is kept running (`--leave-running`), so the model can be recovered if the upload fails.
   ```bash
   runsc checkpoint \
     --image-path=<node scratch directory> \
     --exclude-committed-zero-pages \
     --leave-running \
     <container-id>
   ```
6. **Upload to S3:** `sr-agent` compresses the checkpoint and uploads it to a new S3 bucket, `aimodel-snapshots`. The bucket is private, so customers cannot access it directly. `sr-agent` then marks the `SnapshotJob` `Ready` with the location, size and `sha256`.
7. **Pod deletion and GPU release:** `aimodels-service` marks the snapshot record `ready`, saves the gVisor class, driver version and image digest with it, and sets KServe's stop annotation:
   ```yaml
   serving.kserve.io/stop: "true"
   ```
   KServe deletes the model pod, which releases the GPU. The endpoint URL and configuration are kept.
8. **Billing and final status:** After the pod is deleted, `aimodels-service` sends a `pause` event to `billing-service`. Once billing accepts the event, the status changes to `paused`. Compute charges stop from the time the user requested the pause.

The pod is deleted only after the upload succeeds. If the pause fails, the model returns to `ready` and billing continues.

The model does not serve requests from the start of the checkpoint until the pause is complete, or until the model is back after a failed pause.

#### Pause failures

A pause can fail after `POST /pause` is accepted. The model then goes back to `ready` on the same GPU, and the user sees the error in the console and gets an email.

| Error | When it occurs | Message shown to the user |
|---|---|---|
| `checkpoint_failed` | vLLM sleep, the CUDA checkpoint or the gVisor checkpoint exits with an error | Pause failed while saving the model's state. The model is still running. Please retry; contact support if this keeps happening. |
| `store_failed` | The upload to S3 fails after its retries | Pause failed while storing the model's saved state. The model is still running. Please retry; contact support if this keeps happening. |
| `timeout` | The `SnapshotJob` is not `Ready` within 10 minutes of the pause | Pause timed out before the model's state was saved. The model is still running. Please retry. |
| `insufficient_memory_headroom` | The node does not have enough memory to take the checkpoint | Pause failed because there was not enough memory to save the model's state. The model is still running. Please retry later; contact support if this keeps happening. |

**Pause failure flow**

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]:::store

    subgraph CP["Control Plane (CP)"]
        direction TB
        AS["aimodels-service"]:::cp
        DB[("aimodels-service DB<br/>aimodels,<br/>aimodel_snapshots")]:::store
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            SJ["SnapshotJob CR"]:::dp
        end

        subgraph Node["GPU node (pod and GPU are kept)"]
            direction TB
            AG["sr-agent"]:::dp
            X1["Checkpoint or upload fails"]:::fail
            X2["Partial checkpoint removed"]:::dp
            X3["CUDA restored<br/>(GPU attached again)"]:::dp
            X4["Weights loaded from S3<br/>(new empty KV cache)"]:::dp
            X5["Model left in<br/>running state"]:::dp
            AG -->|"5. pause, sleep,<br/>checkpoint, upload"| X1
            X1 -->|"6. clean up"| X2
            X2 -->|"7. restore and unlock"| X3
            X3 -->|"8. wake up and<br/>reload weights"| X4
            X4 -->|"9. resume vLLM"| X5
        end
    end

    U -->|"1. POST /pause"| AS
    AS -->|"2. check model is ready,<br/>status pausing<br/>(returns 202)"| DB
    AS -->|"3. create snapshot record (pending)<br/>and SnapshotJob"| SJ
    SJ -->|"4. sr-agent picks up the job"| AG
    X5 -->|"10. sr-agent marks job Failed<br/>(error code)"| SJ
    SJ -->|"11. sees job Failed,<br/>checks the model works"| AS
    AS -->|"12. snapshot record failed,<br/>status ready, save error message"| DB
    AS -->|"13. show error in console,<br/>email organization owners"| U

    classDef cp fill:#e7e6fb,stroke:#6b6be0,color:#20233a
    classDef dp fill:#cdeee7,stroke:#12a594,color:#10302b
    classDef store fill:#e6e9ef,stroke:#5b6472,color:#20233a
    classDef fail fill:#fdecea,stroke:#c62828,color:#5f1515
```

**Pause states**

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}}}%%
stateDiagram-v2
    direction LR

    state "Ready" as P1
    P1 : aimodels status = ready
    P1 : aimodel_snapshots status = none
    P1 : SnapshotJob = none
    P1 : vLLM pod = running, serving requests
    P1 : GPU = in use
    P1 : Billing = on

    state "Pause accepted" as P2
    P2 : aimodels status = pausing
    P2 : aimodel_snapshots status = pending
    P2 : SnapshotJob = Pending
    P2 : vLLM pod = running
    P2 : GPU = in use
    P2 : Billing = on

    state "Saving and uploading" as P3
    P3 : aimodels status = pausing
    P3 : aimodel_snapshots status = pending
    P3 : SnapshotJob = Running
    P3 : vLLM pod = asleep, not serving requests
    P3 : GPU = allocated
    P3 : Billing = on

    state "Checkpoint saved" as P4
    P4 : aimodels status = pausing
    P4 : aimodel_snapshots status = ready
    P4 : SnapshotJob = Ready
    P4 : vLLM pod = being deleted
    P4 : GPU = being released
    P4 : Billing = on

    state "Paused" as P5
    P5 : aimodels status = paused
    P5 : aimodel_snapshots status = ready
    P5 : SnapshotJob = Ready
    P5 : vLLM pod = none
    P5 : GPU = released
    P5 : Billing = off, from the pause request time

    state "Pause failed" as F1
    F1 : aimodels status = pausing
    F1 : aimodel_snapshots status = pending
    F1 : SnapshotJob = Running
    F1 : vLLM pod = being brought back by sr-agent
    F1 : GPU = allocated
    F1 : Billing = on

    state "Ready with error" as F2
    F2 : aimodels status = ready, status_reason = error message
    F2 : aimodel_snapshots status = failed
    F2 : SnapshotJob = Failed
    F2 : vLLM pod = running, serving requests
    F2 : GPU = in use
    F2 : Billing = on

    [*] --> P1
    P1 --> P2 : 1. POST /pause (aimodels-service)
    P2 --> P3 : 2. checkpoint started (sr-agent)
    P3 --> P4 : 3. uploaded to S3, job Ready (sr-agent)
    P4 --> P5 : 4. pod deleted (KServe), billing accepts pause (aimodels-service)
    P5 --> [*] : final state = paused (pause succeeded)

    P3 --> F1 : F1. checkpoint or upload failed, or took over 10 minutes
    F1 --> F2 : F2. model is back, job Failed (sr-agent), user emailed (aimodels-service)
    F2 --> [*] : final state = ready (pause failed)

    classDef ok fill:#e8f5e9,stroke:#2e7d32
    classDef fail fill:#fdecea,stroke:#c62828
    class P2,P3,P4,P5 ok
    class F1,F2 fail
```

### Resume flow

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 90, "padding": 20}}}%%
flowchart LR
    U["Customer"]:::store

    subgraph CP["Control Plane (CP)"]
        direction TB
        INV["inventory-service"]:::cp
        AS["aimodels-service"]:::cp
        DB[("aimodels-service DB<br/>aimodels,<br/>aimodel_snapshots")]:::store
        BS["billing-service"]:::cp
    end

    subgraph DP["Data Plane (DP - Regional Kubernetes Cluster)"]
        direction LR
        subgraph API["Kubernetes API server"]
            direction TB
            LI["LLMInferenceService CR<br/>(model, vLLM settings,<br/>GPU claim template name)"]:::dp
            CT["ResourceClaimTemplate<br/>(GPU type and count)"]:::dp
            RC["ResourceClaim<br/>(the new GPU for this pod)"]:::dp
        end
        KC["KServe controller"]:::dp

        subgraph Node["GPU node (same GPU type)"]
            direction TB
            R4["Checkpoint CSI driver<br/>(downloads checkpoint,<br/>verifies sha256)"]:::dp
            R5["gVisor restore<br/>(vLLM process is back,<br/>still asleep)"]:::dp
            R6["CUDA restore<br/>(attached to the new GPU)"]:::dp
            R7["Weights loaded<br/>(new empty KV cache)"]:::dp
            R8["vLLM pod Ready<br/>(test prompt passed)"]:::dp
            R4 -->|"11. restore process"| R5
            R5 -->|"12. restore and unlock<br/>(sr-agent)"| R6
            R6 -->|"13. wake up and<br/>reload weights (sr-agent)"| R7
            R7 -->|"15. resume vLLM (sr-agent)"| R8
        end
    end

    S3C[("S3 Object Storage<br/>aimodel-snapshots bucket")]:::star
    S3W[("S3 Object Storage<br/>validated-models bucket")]:::star

    U -->|"1. POST /resume"| AS
    AS -->|"2. check model is paused,<br/>status resuming,<br/>check credits and weights"| DB
    AS -->|"3. reserve GPU"| INV
    AS -->|"4. update for the reserved GPU<br/>(returns 202)"| CT
    AS -->|"5. compare versions,<br/>add restore details,<br/>remove stop annotation"| LI
    LI -->|"6. controller watches,<br/>sees the change"| KC
    KC -->|"7. create pod<br/>(through a Deployment)"| R4
    CT -->|"8. Kubernetes creates<br/>the claim for the pod"| RC
    RC -->|"9. GPU assigned"| R4
    S3C -->|"10. download checkpoint"| R4
    S3W -->|"14. stream weights to GPU"| R7
    R8 -->|"16. pod Ready"| AS
    AS -->|"17. resume event"| BS
    AS -->|"18. status ready"| DB

    classDef cp fill:#e7e6fb,stroke:#6b6be0,color:#20233a
    classDef dp fill:#cdeee7,stroke:#12a594,color:#10302b
    classDef star fill:#ffe6a7,stroke:#d99a1c,stroke-width:2px,color:#3a2c07
    classDef store fill:#e6e9ef,stroke:#5b6472,color:#20233a
```

1. **User request and validation:** The user calls `POST /resume`. `aimodels-service` checks that the model is `paused` and sets the status to `resuming`. If the same request is sent again, no second resume is started. It then checks that the organization has enough credits for one hour and that the model weights are still in S3 ([Checking the weights in S3](#checking-the-weights-in-s3)).
2. **GPU reservation:** `aimodels-service` reserves a GPU of the same type and count in `inventory-service`, and updates the `ResourceClaimTemplate` and node selector to match. Kubernetes creates the `ResourceClaim` for the new pod from this template. The model may get a different GPU than before. It then returns `202`. If a check in step 1 or 2 fails, the status goes back to `paused`, and the error is returned to the user.
3. **Pod creation:** `aimodels-service` compares the gVisor class, driver version and image digest saved with the checkpoint with those of the new pod. If they match, it adds the restore annotation and the checkpoint volume. It then removes KServe's stop annotation, and KServe creates the pod from the same `LLMInferenceService` and template. The pod must have the same shape as before, because a checkpoint cannot be restored into a different one.
4. **Checkpoint download:** The checkpoint CSI driver downloads the checkpoint from S3 to the node and verifies its `sha256`. The container cannot start before this is done.
5. **gVisor restore:** gVisor restores the CPU memory and container files. The vLLM process is back, but it is still asleep and has no weights.
6. **CUDA restore:** `sr-agent` runs `cuda-checkpoint` for every CUDA process, which attaches the process to the new GPU.
   ```bash
   cuda-checkpoint --action restore --pid <pid>
   cuda-checkpoint --action unlock --pid <pid>
   ```
7. **Weight loading:** `sr-agent` tells vLLM to load the weights again. They are streamed directly from S3 to the GPU with `runai_streamer`, the loader vLLM already uses at deploy. The calls allocate GPU memory for the weights, load the weights, and create an empty KV cache.
   ```http
   POST /wake_up?tags=weights
   POST /collective_rpc   {"method": "reload_weights"}
   POST /wake_up?tags=kv_cache
   ```
   The S3 endpoint and credentials come from the checkpoint. If they changed while the model was paused, this step fails.
8. **Health check:** `sr-agent` calls `POST /resume` on vLLM and sends a test prompt. The pod is marked ready only if the answer is correct, because vLLM only logs a warning if some weights are missing.
9. **Billing and final status:** `aimodels-service` sends the billing `resume` event, releases the GPU reservation and sets the status to `ready`. The user is charged from this point.

**If the versions do not match or any of steps 4 to 8 fails**, the pod is replaced by one that starts a new vLLM process without the saved state and loads the weights from S3. This happens within the same 30-minute limit.

**If the model is not `ready` within 30 minutes**, the pod is stopped, the GPU is released and the status goes back to `paused` ([Resume failures](#resume-failures)).

#### Resume failures

A resume can fail after `POST /resume` is accepted. The model then goes back to `paused`, and the error is shown in the same way: in `status_reason`, in the console and by email.

| Error | When it occurs | Message shown to the user |
|---|---|---|
| `resume_timeout` | The model is not `ready` within 30 minutes of the resume | Resume failed because the model did not start in time. The model is paused and you are not charged. Please retry; contact support if this keeps happening. |

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}}}%%
stateDiagram-v2
    direction LR

    state "Paused" as R1
    R1 : aimodels status = paused
    R1 : vLLM pod = none
    R1 : GPU = none
    R1 : Checkpoint = in S3
    R1 : Billing = off

    state "Resume accepted" as R2
    R2 : aimodels status = resuming
    R2 : vLLM pod = none
    R2 : GPU = reserved, same type
    R2 : Checkpoint = in S3
    R2 : Billing = off

    state "Restoring" as R3
    R3 : aimodels status = resuming
    R3 : vLLM pod = created, process being restored
    R3 : GPU = allocated
    R3 : Checkpoint = downloaded to the node
    R3 : Billing = off

    state "Loading weights" as R4
    R4 : aimodels status = resuming
    R4 : vLLM pod = process restored, loading weights from S3
    R4 : GPU = attached to vLLM
    R4 : Checkpoint = restored
    R4 : Billing = off

    state "Ready" as R5
    R5 : aimodels status = ready
    R5 : vLLM pod = running, serving requests
    R5 : GPU = in use
    R5 : KV cache = empty, fills with new requests
    R5 : Billing = on

    state "New vLLM process" as N1
    N1 : aimodels status = resuming
    N1 : vLLM pod = new process, loading weights from S3
    N1 : GPU = allocated
    N1 : Checkpoint = not used
    N1 : Billing = off

    state "Paused with error" as F1
    F1 : aimodels status = paused, status_reason = error message
    F1 : vLLM pod = none
    F1 : GPU = released
    F1 : Checkpoint = kept in S3 for the next resume
    F1 : Billing = off

    [*] --> R1
    R1 --> R2 : 1. POST /resume, GPU reserved (aimodels-service)
    R2 --> R3 : 2. versions match, pod created (KServe)
    R3 --> R4 : 3. gVisor and CUDA restored (sr-agent)
    R4 --> R5 : 4. test prompt passed, billing accepts resume
    R5 --> [*] : final state = ready (resume succeeded)

    R2 --> N1 : N1. versions differ
    R3 --> N1 : N1. restore failed
    R4 --> N1 : N1. weight load or test prompt failed
    N1 --> R5 : N2. model healthy, billing accepts resume

    N1 --> F1 : F1. not ready in 30 minutes, user emailed
    F1 --> [*] : final state = paused (resume failed)

    classDef ok fill:#e8f5e9,stroke:#2e7d32
    classDef fail fill:#fdecea,stroke:#c62828
    classDef warn fill:#fff8e1,stroke:#f9a825
    class R2,R3,R4,R5 ok
    class F1 fail
    class N1 warn
```

1. The reconciler stops the pods and releases the GPU. Compute was never charged.
2. It sets the status to `paused` and saves the message in `status_reason`. The message stays until the next resume, which clears it.
3. The checkpoint is kept, so the next resume can use it again.
4. The organization owners are emailed once, and an `AI Model Resume Failed` audit entry is written.

| Email part | Text |
|---|---|
| Subject and headline | AI Model Resume Failed |
| Summary | AI model '`<name>`' could not be resumed. It is still paused. |
| Reason | The message from the table above |

If only the checkpoint cannot be restored, a new vLLM process starts and the resume continues. No error is shown and no email is sent. It is logged and counted in metrics.

Requests that are rejected before the resume starts, for example for low credits or no free GPU, return the errors in Appendix A.3. The model stays `paused` and no email is sent.

### Checking the weights in S3

`model_cache.status = ready` says the copy finished once. It does not prove the files are there now. So:

- **On pause**, save the list of files and sizes under `s3://<bucket>/<model_id>/` in the deployment row.
- **On resume**, list the same prefix and compare. This reads only names and sizes, not the weights.
- **If a file is missing or has a different size**, return `model_weights_unavailable`, set the `model_cache` row to `pending` so the hydrator copies the model again, and stay `paused`. No GPU is reserved.

If listing the files fails on pause, the pause continues without a list, and resume checks only that the prefix has files.

### Billing

The billing API already accepts `pause` and `resume` events. `usage_airuntime` handles them, but the aimodels processor drops them as unknown.

- **Pause** stops charging from the time of the pause request, as AIRuntime stop does.
- **Resume** starts charging when the deployment is `ready`. Loading the model is not charged, and a failed resume is never charged.
- **While paused**, compute is not charged.
- **Checkpoints** are not charged. The platform covers their storage, so they need no billing change.

Changes in billing-service, following the `usage_airuntime` queries:

1. Handle `pause` and `resume` in `processAIModelsEvent`.
2. On pause, keep the time since the last metering run in `unbilled_runtime_ms`. Otherwise those minutes are lost.
3. On resume, move the metering position to the resume time. Otherwise the paused time is charged.
4. On delete of a paused row, do not charge from pause to delete. The aimodels delete query does not handle this today.

Changes in aimodels-service:

1. **Events must not be lost.** Today a failed billing event is only logged. A lost `pause` event would charge a customer for a paused model. So the status moves to `paused` or `ready` only after billing accepts the event, and the next sweep retries it. Retries use the same event ID, built from the deployment ID, the action and the request time.
2. **Reaching `ready` from `resuming`** sends `resume`, not `create`.
3. **Delete** sends its billing event for `pausing`, `paused` and `resuming` too. Today it sends it only for `ready`.

**billing-service must be deployed before aimodels-service.** The current version drops the new events, so paused models would still be charged.

### What has to be built

| Component | Already does | Change |
|---|---|---|
| `sr-operator` | gVisor checkpoint and S3 upload | Call vLLM and `cuda-checkpoint` before the capture and after the restore. Support KServe pods: today a `SnapshotJob` can only point to a Sandbox |
| Checkpoint CSI driver | Downloads and verifies a checkpoint before the container starts | Run on GPU nodes, with read access to the `aimodel-snapshots` bucket |
| LLM template | vLLM 0.34 with the S3 loader | New version with the required settings (Appendix C), used only for deployments that opt in |
| `aimodels-service` | Deploy, scale and delete | Accept and check `persist_model_state`, create the `SnapshotJob`, set the restore annotation and checkpoint volume, turn failure codes into messages, and send emails |
| Console | Shows the deployment status | Add the opt-in to the deploy form, labelled "Enable pause and resume". Show `status_reason` as an error, and offer retry. Show pause and resume only for deployments that opted in |
| Readiness | `/health` only | A pod being restored is not ready until the test prompt passes |
| Pod restarts | - | A restarted pod restores the checkpoint again, so keep it while the deployment runs from it |
| Database | - | `persist_model_state` column and `aimodel_snapshots` table (Appendix B) |

### Security

- **Block vLLM's internal endpoints.** Our route sends every path to vLLM, so with `VLLM_SERVER_DEV_MODE=1` a customer could call `/sleep` or `/collective_rpc`. The new template must not be used until the route allows only the public inference paths.
- **Keep checkpoints private.** They contain process memory, which can include customer prompts and the S3 credentials in the pod's environment. They must not go in the public-read `validated-models` bucket.
- **Delete checkpoints** when the deployment is deleted.

## Alternatives Considered

Sizes and speeds are from our PoC with a 7B model: 19 GB checkpoint with weights and 3.3 GB without, 20 MB/s upload and about 100 MB/s download. Times are calculated from them, using about 16 GB of weights.

| Approach | Downloaded on resume | For | Against | Decision |
|---|---|---|---|---|
| **Checkpoint without weights** | 3.3 GB (33 s) + weights (160 s) | Skips the vLLM engine start. Can restore on another GPU | `sr-operator` work, new template, no CUDA graphs | Proposed |
| **No checkpoint, new vLLM process on every resume** | weights (160 s) | Least to build. Works for every model with today's template | Does not keep the running vLLM process. Full engine start on every resume | Used only when a checkpoint cannot be restored |
| **Checkpoint with weights** | 19 GB (190 s) | One download, KV cache could be kept | Upload takes about 950 s on every pause. Needs enough RAM to hold the GPU memory | Rejected |
| **`runsc` with `--cuda-checkpoint-path`** | Same as proposed | gVisor runs the CUDA step itself | Restores only on the same physical GPU (`status=0x1f` on another card) | Rejected |
| **Weights kept on the node** | 0 when resuming on the same node | Fastest | Works only on that node, and uses its disk | Rejected |
| **Scale to 0 replicas** | - | Uses the existing scale path | Leaves the scheduler pod running and overwrites the replica count. Billing ignores 0 replicas | Rejected |
| **Delete and recreate the `LLMInferenceService`** | - | No KServe feature needed | Must rebuild the whole spec. A failure in between loses the deployment | Rejected |

## Compatibility and Migration

Every API and schema change is an addition. Existing calls and fields keep their meaning.

| Consumer | Effect |
|---|---|
| Deployments running today | No change. `persist_model_state` is `false` for them, so they cannot be paused. To use pause and resume, the user creates a new deployment and opts in |
| billing-service, old version | Drops `pause` and `resume` events, so paused models would still be charged. **Deploy it first** |
| aimodels-service, old version | Its reconciler would mark a `paused` model `failed`. Keep the pause API disabled by a config flag until every replica runs the new version |
| Console and API clients | See three new `status` values and three new fields. Clients that handle only the old values must treat an unknown status as not ready |
| `public-specs/aimodels.yaml` | Regenerated with the two new endpoints and the new deploy field |
| Credit-based auto-stop in billing | Acts only on `ready` models, so paused models are not touched |

**Rollout**

1. Deploy billing-service with its migration.
2. Deploy the `sr-operator` changes and the checkpoint CSI driver on GPU nodes, then the new LLM template.
3. Deploy aimodels-service with its migration and the pause API disabled.
4. Enable the pause API on staging, run the tests in Appendix E, then enable it in production.

**Rollback:** disable the pause API, resume or delete every model in a new status, then roll back aimodels-service. The new columns can stay.

## Risks and Trade-offs

| Risk | Effect | Handling |
|---|---|---|
| CUDA graphs are turned off for users who opt in | Inference can be slower all the time, not only after a resume | It is off by default. Measure it and tell the user in the deploy form |
| The template changes while a model is paused | The old checkpoint may not fit the new pod | A template in use is never edited or deleted. A change is released as a new template version (Appendix C) |
| No GPU is free on resume | The customer cannot resume until one is | Clear error, the model stays `paused`. We do not hold a GPU for paused models |
| Driver or gVisor is upgraded while paused | The checkpoint cannot be restored | Versions are compared first, then the model starts without restoring the saved state |
| A checkpoint fails | The user cannot pause and keeps paying for the GPU | The model stays running and the user can try again. Failed pauses are counted by reason and alerted on |
| S3 endpoint or credentials change while paused | Weight reload fails, because the old values are in the checkpoint | The model starts without restoring the saved state, with the new values |
| Checkpoint storage grows | 3.3 GB per paused model, so 100 paused models use about 330 GB (calculated) | Delete checkpoints after a time limit (open question 1) |

### Not proven yet

Each part has worked in our PoC, but not all together. The PoC used vLLM 0.19 and pods outside KServe.

| To prove | What we know today |
|---|---|
| Sleep level 2 with a manual CUDA checkpoint restores on **another GPU and another node** | The 3.3 GB test used `--cuda-checkpoint-path`, which works only on the same GPU. The manual method passed on another GPU, but with a 19 GB checkpoint and on the same node |
| vLLM 0.34 can be checkpointed inside a KServe pod | Not tested |
| `reload_weights` loads from S3 | Supported in the vLLM 0.34 code, not run on a GPU |
| Inference speed with `--enforce-eager` and gVisor | Compare with today's template on the same model |

**Limits of this design:** the checkpoint covers one replica. Several replicas would need one checkpoint and one restore per pod, so that is the first thing to change.

## Open Questions

1. **How long can a model stay paused?** AIRuntime keeps a stopped GPU instance for 7 days. *Proposal:* no limit on the pause, but delete the checkpoint after 7 days. Resume then starts the model without restoring the saved state.
2. **Should a resumed model get today's price or the original one?** Metering uses the price from when the deployment was created. *Proposal:* keep that.

## Appendix A: APIs

The pause and resume endpoints are asynchronous, return `202` with the existing `AIModelResponse`, and use the same roles as scale: organization owner or admin, project admin or member.

### A.1 Deploy

The deploy API for catalog models gets one new optional field:

| Field | Type | Default | Description |
|---|---|---|---|
| `persist_model_state` | boolean | `false` | Allows the model to be paused and resumed. Pause saves its running state (memory and files), and resume restores it. Inference can be slower. It cannot be changed after creation |

| HTTP | Code | When | Message |
|---|---|---|---|
| `400` | `invalid_config` | Not supported for the model: it is an image or video model, uses speculative decoding, or its weights are not ready in S3 | Pause and resume are not supported for this model or configuration |
| `400` | `invalid_config` | The region has no GPU nodes ready for it | Pause and resume are not available in this region |
| `400` | `invalid_config` | Scale above 1 replica with `persist_model_state: true` (scale API) | A deployment with pause and resume enabled can have only 1 replica |

### A.2 Pause

```http
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/aimodels/{model_id}/pause
```

`operationId: pauseDeployedAIModel`. Calling it on a deployment that is already `pausing` or `paused` returns `202` and changes nothing.

| HTTP | Code | When | Message |
|---|---|---|---|
| `400` | `invalid_state` | Not `ready` | Cannot pause deployment in '`<status>`' state |
| `400` | `pause_not_supported` | The deployment did not opt in, or is a Bring your own model | Pause and resume are not enabled for this deployment |
| `400` | `invalid_state` | A benchmark is running | Cannot pause while a benchmark is running |
| `404` | `not_found` | No such deployment in the project | Deployment not found |
| `500` | `internal_error` | The status could not be saved. The model keeps running | Failed to pause deployment |

### A.3 Resume

```http
POST /api/v1beta1/orgs/{org_id}/projects/{project_id}/aimodels/{model_id}/resume
```

`operationId: resumeDeployedAIModel`. Calling it on a deployment that is already `resuming` or `ready` returns `202` and changes nothing.

| HTTP | Code | When | Message |
|---|---|---|---|
| `400` | `invalid_state` | Not `paused` | Cannot resume deployment in '`<status>`' state |
| `400` | `insufficient_resources` | Not enough credits for one hour | Same message as deploy |
| `400` | `insufficient_resources` | No GPU of this type is free | Insufficient resources in the selected region |
| `404` | `not_found` | No such deployment in the project | Deployment not found |
| `503` | `model_weights_unavailable` | Weights are missing in S3 | The model files are being prepared. Try again later |
| `500` | `internal_error` | Any other failure | Failed to resume deployment |

### A.4 Response

`AIModelResponse` gets three new statuses (`pausing`, `paused` and `resuming`), `persist_model_state`, and two optional fields:

```json
{
  "id": "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3a4b5c6d",
  "name": "llama-8b",
  "status": "paused",
  "persist_model_state": true,
  "status_reason": "Resume failed because the model did not start in time. The model is paused and you are not charged. Please retry; contact support if this keeps happening.",
  "paused_at": "2026-12-28T10:30:00Z"
}
```

`status_reason` is cleared on the next pause or resume.

While a deployment is paused its route does not exist, so inference requests fail at the gateway with a general error, not a "model is paused" message.

## Appendix B: Database Schema and Audit

**`aimodels`:**

```sql
ALTER TABLE aimodels
    ADD COLUMN IF NOT EXISTS persist_model_state BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS status_reason TEXT,
    ADD COLUMN IF NOT EXISTS pause_requested_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS paused_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS resume_requested_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS weights_manifest JSONB;  -- files and sizes in S3 at pause
```

The `status` check constraint also gets `pausing`, `paused` and `resuming`. The statuses go in a new `pkg/status/aimodels.go`, with a test that matches them to the API enum.

**`aimodel_snapshots`** (new, follows `airuntime_snapshots`): one row per checkpoint.

```sql
CREATE TABLE IF NOT EXISTS aimodel_snapshots (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    aimodel_id UUID NOT NULL REFERENCES aimodels(id) ON DELETE CASCADE,
    requested_by UUID,
    status TEXT NOT NULL CHECK (status IN ('pending', 'ready', 'failed')),
    failure_reason TEXT,
    storage_uri TEXT,
    size_bytes BIGINT,
    sha256 TEXT,
    runtime_class TEXT,    -- gVisor RuntimeClass at pause
    driver_version TEXT,   -- NVIDIA driver on the node at pause
    image_digest TEXT,     -- vLLM image digest at pause
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_aimodel_snapshots_aimodel_id ON aimodel_snapshots (aimodel_id);
```

**`usage_aimodels`** (billing-service):

```sql
ALTER TABLE usage_aimodels
    ADD COLUMN IF NOT EXISTS unbilled_runtime_ms BIGINT NOT NULL DEFAULT 0;
```

**Audit events**

| Case | Event type |
|---|---|
| Pause accepted | `AI Model Paused` (new) |
| Resume accepted | `AI Model Resumed` (new) |
| Pause failed after `202` | `AI Model Pause Failed` (new) |
| Resume failed after `202` | `AI Model Resume Failed` (new) |

Failure entries are written by the reconciler, so they run under a system actor, as the audit contract requires.

## Appendix C: vLLM Settings for Checkpointing

This is a memory-only checkpoint. vLLM first drops the weights and KV cache, `cuda-checkpoint` moves the remaining GPU state into CPU memory and detaches the GPU, and gVisor saves CPU memory and container files. No GPU handle is left in the checkpoint, so it is not tied to specific physical GPUs.

vLLM reads these only when it starts, so they must be set at **deploy**, not at pause. They go in a new version of the LLM template, used only when `persist_model_state` is `true`.

| Setting | Why it is needed |
|---|---|
| `--enable-sleep-mode` | Turns on `/sleep` and `/wake_up`. Without it vLLM cannot drop the weights and KV cache |
| `--enforce-eager` | Turns off CUDA graphs. A CUDA graph stores fixed GPU memory addresses, which may not be valid after a restore, and the model can crash |
| `VLLM_SERVER_DEV_MODE=1` | Opens the internal endpoints used in the pause and resume flows: `/pause`, `/sleep`, `/wake_up`, `/collective_rpc`, `/resume` |
| `runtimeClassName` for gVisor | `runsc checkpoint` works only on a gVisor container |
| `cuda-checkpoint` binary mounted | `sr-agent` runs it inside the container |

**Template versions:** each version is a separate template with its own name, such as `aimodels-llm-template-v0-34`. A deployment keeps the version it was created with, and new deployments use the latest one. A template must not be edited or deleted while a deployment uses it.

**Cost of these settings:** CUDA graphs make inference faster, so turning them off can lower speed for the whole life of the deployment, not only around a pause. That is why it is opt-in.

## Appendix D: Reconciler Rules

The reconciler reads KServe's `Ready` condition, which is misleading around a pause. New rules:

| Status | Rule |
|---|---|
| `pausing` | Ignore `Ready`: it can still be `True` from before the stop. Wait for the pods to go. If the `SnapshotJob` is `Failed` or times out, set `ready` only after the model answers a test prompt. If it does not, delete the pod so that KServe starts a new one |
| `paused` | Ignore `Ready`: it is `False` with reason `Stopped`. Never mark the deployment `failed` |
| `resuming` | `True` means `ready`. `False` means keep waiting, up to 30 minutes from `resume_requested_at` |

The resume limit must use `resume_requested_at`, not the condition's own timestamp. That timestamp can be days old after a long pause, and using it would fail the resume at once.

If the limit passes, the reconciler sets the stop annotation again, releases the reservation, returns the deployment to `paused` with a `status_reason`, and sends the email.

On every sweep the reconciler also sets or removes the annotation to match the status in the database. In `pausing` it sets the annotation only after the checkpoint has succeeded. In `resuming` it removes the annotation only after the new GPU reservation is saved. If the service stopped before that, it moves the row back to `paused`. This repairs a pause or resume that was interrupted halfway.

The endpoint URL stays in the database. KServe clears it from its own status while stopped, and the reconciler already ignores an empty value.

## Appendix E: Tests

| Test | Expected result |
|---|---|
| Pause a model that opted in | All pods and GPU claims are gone, status is `paused` |
| Resume while another workload holds the old GPU | Runs on a different GPU, same endpoint URL |
| Same prompt before and after, temperature 0 | Matching answers |
| Pause for longer than 30 minutes, then resume | Not marked `failed` |
| Remove one weight file, then resume | `model_weights_unavailable`, no GPU reserved |
| Resume with no free GPU | Error, stays `paused` |
| Resume that never becomes ready | Back to `paused`, GPU released, no charge |
| Billing down during pause | Stays `pausing`, then completes. Charged only up to the pause request |
| Pause, wait, delete | Paused time is not charged |
| Pause and resume with `persist_model_state: true`, on one GPU and on several GPUs | Checkpoint is restored, weights are reloaded, answers are correct |
| Pause with `persist_model_state: false` | `pause_not_supported`, the model keeps running and billing continues |
| Deploy an image model with `persist_model_state: true` | `400`, no GPU reserved |
| Scale to 2 replicas with `persist_model_state: true` | `400`, the model keeps running |
| Release a new template version while a model is paused, then resume | The pod uses its original template and the checkpoint is restored |
| Resume when the driver version is different | The checkpoint is skipped and a new vLLM process starts |
| Checkpoint or upload fails | Model returns to `ready` on the same GPU and answers correctly. Reason is in `status_reason`, one email is sent, billing continues |
| Checkpoint fails and the model cannot be woken | New pod without restoring the saved state, then `ready` |
| Restore fails | Resumes without restoring the saved state |
| Two pause calls together | One pause, one billing event |
| Two resume calls together | One GPU reservation, one billing event |
| Pause a Bring your own model | `pause_not_supported`, the model keeps running and billing continues |
