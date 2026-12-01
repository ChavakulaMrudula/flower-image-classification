# Filesystem-Only (RootFS) Snapshots for AIRuntime Pause & Resume Under gVisor: PoC Report

| | |
|---|---|
| **Environment** | Dev Cluster (`gpu-gvisor-poc`) |
| **Runtime** | `runsc-root-self` (`runsc-20261109`) |
| **Target Nodes** | `stg-nc-workload1-worker-4` (RTX PRO 6000 Blackwell 96 GB), `stg-nc-workload1-worker-3` (RTX 5090 32 GB) |
| **Status** | Active PoC — Operator (`SnapshotJob`) & CSI Gate (`checkpoint.csi.neev.io`) Live Execution |

---

## 1. Summary

When an AIRuntime GPU workload is paused and its pod is deleted to release GPU resources and stop compute billing, the attached **CephFS PVC (`/workspace`)** preserves the user's workspace files and data. However, installed binaries, applications, system libraries, Python packages, and configuration files live in the container's temporary **RootFS** rather than on CephFS, so they are wiped out whenever the pod is deleted.

This PoC evaluates taking a **Filesystem-Only (RootFS) snapshot** under gVisor (`runsc fscheckpoint`) to preserve the container's writable RootFS layer without capturing CPU RAM or GPU memory. CUDA memory snapshots produce much larger archives (**18–39 GB**) that take significantly more time and bandwidth to upload and store in S3, whereas a RootFS snapshot is much smaller, faster to store off-node (CephFS or S3), and allows the workload to resume on **any node** with a compatible GPU. On resume, running processes and GPU memory start fresh, while all installed binaries, applications, system configurations, and CephFS workspace files are preserved.

---

## 2. How We Tested (Steps)

1. **Deploy the workload on the source GPU**

Deploy a GPU workload under the gVisor runtime (`runsc-root-self`) with CephFS mounted at `/workspace` and wait until it is running.

2. **Install packages and write test files into RootFS (`/`) and CephFS (`/workspace`)**

Create marker files in RootFS and `/workspace`, and install a test package (`jq`) into the container's RootFS layer:

```bash
kubectl exec -n gpu-gvisor-poc <source-pod> -- bash -c '
  echo "rootfs-ok" > /root/test_rootfs.txt
  echo "pvc-ok" > /workspace/test_pvc.txt
  apt-get update -qq && apt-get install -y -qq jq
'
```

3. **Capture the filesystem-only snapshot (`SnapshotJob`)**

Create a `SnapshotJob` with `snapshotType: filesystem`. `sandbox-snapshot-agent` captures `/` and `/workspace` using `runsc fscheckpoint` (without capturing CPU RAM or GPU VRAM), compresses the archive to `.tar.zst`, and uploads it to S3:

```bash
cat << 'EOF' | kubectl apply -f -
apiVersion: sandbox.neevcloud.com/v1alpha1
kind: SnapshotJob
metadata:
  name: <snapshot-job-name>
  namespace: gpu-gvisor-poc
spec:
  sandboxRef: <source-pod>
  mode: snapshot
  snapshotType: filesystem
  sandboxID: <sandbox-id>
EOF

kubectl wait --for=jsonpath='{.status.phase}'=Ready snapshotjob/<snapshot-job-name> -n gpu-gvisor-poc --timeout=180s
```

4. **Terminate the source pod and release the GPU**

Delete the source pod to release the physical GPU and discard its ephemeral RootFS:

```bash
kubectl delete pod <source-pod> -n gpu-gvisor-poc --force --grace-period=0
```

5. **Deploy the restored pod**

Deploy the restored pod using the `storageURI` and `sha256` from the completed `SnapshotJob`, by adding the restore annotation and CSI gate volume (`checkpoint.csi.neev.io`):

```yaml
# Pod annotation
metadata:
  annotations:
    dev.gvisor.internal.restore.fs-image-path: /var/lib/neev-checkpoint-scratch/gpu-gvisor-poc/<snapshot-job-name>/checkpoint
```

```yaml
# CSI gate volume & mount
volumeMounts:
  - name: ckpt-gate
    mountPath: /var/run/neev-checkpoint-gate
    readOnly: true
volumes:
  - name: ckpt-gate
    csi:
      driver: checkpoint.csi.neev.io
      volumeAttributes:
        objectRef: <status.storageURI>
        sha256: <status.sha256>
```

6. **Check restored pod status and verify RootFS state**

Wait for the restored pod to become ready and verify its status:

```bash
kubectl wait --for=condition=Ready pod/<restore-pod> -n gpu-gvisor-poc --timeout=180s
kubectl get pod <restore-pod> -n gpu-gvisor-poc -o wide
```

Once the pod is ready,verify that the RootFS marker file, installed package (`jq`), and `/workspace` CephFS file are restored:

```bash
kubectl exec -n gpu-gvisor-poc <restore-pod> -- bash -c '
  cat /root/test_rootfs.txt /workspace/test_pvc.txt && jq --version
'
```

---

## 3. PoC Results Table

| # | Template (`id`) | VRAM Utilization | Cold Start Time | Checkpoint Size | Compressed Size | Checkpoint Time | Restore Time | Restore in Another Workload | Result |
|---:|---|---:|---:|---:|---:|---:|---:|:---:|---|
| 1 | **Pytorch Ubuntu 24.04** (`tpl-pytorch-ubuntu-24-04`) | 18,417 MB (15,448 MB PyTorch) | 75.13 s | 814.1 MB | 157.12 MB (`.tar.zst`) | 0.18 s capture + 9.05 s S3 upload | 65.76 s to Step 1 (16.02 s Pod Ready in local run) | ✅ | **PASS (Same-Node)** |
| 2 | **TensorFlow CUDA 12.9** (`tpl-tensorflow-cuda-12-9`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *Not Tested* | *Pending Run* |
| 3 | **vLLM Inference** (`tpl-vllm`) | 31,040 MB | 200.26 s | 541.0 MB | 87.55 MB (`.tar.zst`) | 0.12 s capture + 6.52 s S3 upload | 19.92 s Pod Ready / 96.79 s to 200 OK | ✅ | **PASS (Same-Node)** |
| 4 | **Triton Inference Server** (`tpl-triton-server-vllm`) | 22,469 MB | 151.6 s | 381.4 MB | 56.01 MB (`.tar.zst`) | 0.10 s capture + 13.40 s S3 upload | *TBD* | ✅ | *Restoring via CSI Gate* |
| 5 | **ComfyUI** (`tpl-comfyui`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *Not Tested* | *Pending Run* |
| 6 | **Ollama Open WebUI** (`tpl-ollama-openwebui`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *Not Tested* | *Pending Run* |
| 7 | **Axolotl LLM** (`tpl-axolotl`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *Not Tested* | *Pending Run* |
