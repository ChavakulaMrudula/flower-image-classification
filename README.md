# Filesystem-Only (RootFS) Snapshots for AIRuntime Pause & Resume Under gVisor: PoC Report

| | |
|---|---|
| **Environment** | Dev Cluster (`gpu-gvisor-poc`) |
| **Runtime** | `runsc-root-self` (`runsc-20261109`) |
| **Target Nodes** | `stg-nc-workload1-worker-4` (RTX PRO 6000 Blackwell 96 GB), `stg-nc-workload1-worker-3` (RTX 5090 32 GB) |
| **Status** | PoC Test Plan & Runbook (Ready for Live Execution) |

---

## 1. Summary

When an AIRuntime GPU workload is paused and its pod is deleted to release GPU resources and stop compute billing, the attached **CephFS PVC (`/workspace`)** preserves the user's workspace files and data. However, installed binaries, applications, system libraries, Python packages, and configuration files live in the container's temporary **RootFS** rather than on CephFS, so they are wiped out whenever the pod is deleted.

This PoC evaluates taking a **Filesystem-Only (RootFS) snapshot** under gVisor (`runsc fscheckpoint`) to preserve the container's writable RootFS layer without capturing CPU RAM or GPU memory. CUDA memory snapshots produce much larger archives (**18–39 GB**) that take significantly more time and bandwidth to upload and store in S3, whereas a RootFS snapshot is much smaller, faster to store off-node (CephFS or S3), and allows the workload to resume on **any node** with a compatible GPU. On resume, running processes and GPU memory start fresh, while all installed binaries, applications, system configurations, and CephFS workspace files are preserved.

---

## 2. How We Tested (Steps)

1. **Deploy GPU Workload:**
   Deploy the GPU pod under `runsc-root-self` (with CephFS PVC mounted at `/workspace`) and wait until it is running and ready.

2. **Install Binaries/Packages & Write Test Files to RootFS:**
   Install any packages or binaries (such as Python `pip`, Node.js, or `apt` tools) and write test files into RootFS (`/opt/marker`) and `/workspace` (CephFS PVC):
   ```bash
   kubectl exec -n gpu-gvisor-poc <source-pod> -- bash -c '
     echo "rootfs-ok" > /opt/marker && echo "pvc-ok" > /workspace/pvc_marker.txt
     apt-get update -qq && apt-get install -y -qq nodejs npm jq
     pip install --no-cache-dir -q cowsay
   '
   ```

3. **Capture RootFS Snapshot Locally:**
   Capture only the container's writable RootFS layer (`/`) to a local path (`/tmp/fs-ckpt`) on the node without capturing CPU RAM or GPU memory:
   ```bash
   CONTAINER_ID=$(crictl ps --name=<container-name> -s Running -q | head -n1)
   /opt/runsc-20261109/runsc --root /run/containerd/runsc/k8s.io fscheckpoint \
     --image-path=/tmp/fs-ckpt --path=/ --direct --leave-running "$CONTAINER_ID"
   du -sh /tmp/fs-ckpt
   ```

4. **Delete Source Pod & Release GPU:**
   Delete the source pod to free the physical GPU:
   ```bash
   kubectl delete pod <source-pod> -n gpu-gvisor-poc --force --grace-period=0
   ```

5. **Deploy Restored Pod:**
   Deploy the restored pod pointing to the local RootFS snapshot path via `dev.gvisor.internal.restore.fs-image-path`:
   ```yaml
   metadata:
     annotations:
       dev.gvisor.internal.restore.fs-image-path: /tmp/fs-ckpt
   ```

6. **Verify Preserved Environment & GPU Workload:**
   Confirm that all installed binaries/packages (`node`, `jq`, `cowsay`), `/opt/marker`, `/workspace/pvc_marker.txt`, and GPU execution work immediately without reinstalling anything:
   ```bash
   kubectl exec -n gpu-gvisor-poc <restore-pod> -- bash -c '
     cat /opt/marker /workspace/pvc_marker.txt && node -v && jq --version && python3 -c "import cowsay, torch; print(torch.cuda.is_available())"
   '
   ```

---

## 3. PoC Results Table

| # | Template (`id`) | Cold Start Time | Checkpoint Size | Checkpoint Time | Restore Time | Preserved on Resume | Lost / Restarted on Resume | Cross-Node | Result |
|---:|---|---:|---:|---:|---:|---|---|:---:|---|
| 1 | **Pytorch Ubuntu 24.04** (`tpl-pytorch-ubuntu-24-04`) | *TBD* | 780 MiB | 0.69 s (689 ms) | 16.02 s Pod Ready / 73.19 s to Step 1 | RootFS (`/root/test.txt`, `/opt/rootfs_marker.txt`, `/opt/train_lora.py`, `jq`, `tree`, `htop`, `cowsay`, `peft`, `transformers`, `datasets`, `accelerate`) + CephFS PVC (`/workspace`) | Running training process, CPU RAM, GPU VRAM tensors (14,731.9 MiB restarted cleanly from Step 1) | *TBD* | **PASS (Same-Node)** |
| 2 | **TensorFlow CUDA 12.9** (`tpl-tensorflow-cuda-12-9`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (`pip` packages, binaries, configs) + CephFS PVC (`/workspace`) | Running TF session, CPU RAM, GPU VRAM state | *TBD* | *Pending Run* |
| 3 | **vLLM Inference** (`tpl-vllm`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (installed binaries, `pip`/`apt`/Node.js packages, `/opt/marker`) + CephFS PVC (`/workspace`) | Running `vllm` process, CPU RAM, GPU VRAM weights, KV cache | *TBD* | *Pending Run* |
| 4 | **Triton Inference Server** (`tpl-triton-server-vllm`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (installed packages, binaries, configs) + CephFS PVC (`/workspace`) | Running Triton server, CPU RAM, GPU VRAM models | *TBD* | *Pending Run* |
| 5 | **ComfyUI** (`tpl-comfyui`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (custom nodes, `pip` packages, `/opt/marker`) + CephFS PVC (`/workspace`) | Running ComfyUI server, CPU RAM, GPU VRAM models | *TBD* | *Pending Run* |
| 6 | **H2O LLM Studio** (`tpl-h2ollmstudio`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (installed packages, binaries, configs) + CephFS PVC (`/workspace`) | Running H2O server, CPU RAM, GPU VRAM state | *TBD* | *Pending Run* |
| 7 | **Ollama Open WebUI** (`tpl-ollama-openwebui`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (installed packages, binaries, configs) + CephFS PVC (`/workspace`) | Running Ollama/WebUI process, CPU RAM, GPU VRAM models | *TBD* | *Pending Run* |
| 8 | **Axolotl LLM** (`tpl-axolotl`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (`pip` fine-tuning packages, SSH/configs) + CephFS PVC (`/workspace`) | Running fine-tune process, CPU RAM, GPU VRAM state | *TBD* | *Pending Run* |
| 9 | **Pytorch Ubuntu 22.04** (`tpl-pytorch-ubuntu-22-04`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (`pip` libraries, scripts, tools) + CephFS PVC (`/workspace`) | Running training process, CPU RAM, GPU VRAM tensors | *TBD* | *Pending Run* |
| 10 | **Ubuntu 22.04** (`tpl-ubuntu-22-04`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (installed binaries, packages, `/opt/marker`) + CephFS PVC (`/workspace`) | Running processes, CPU RAM, GPU VRAM | *TBD* | *Pending Run* |
| 11 | **Ubuntu 22.04 VSCode** (`tpl-ubuntu-vscode`) | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (extensions, packages, configs) + CephFS PVC (`/workspace`) | Running VSCode server, CPU RAM, GPU VRAM | *TBD* | *Pending Run* |
| 12 | **`neev/ubuntu-vscode`** | *TBD* | *TBD* | *TBD* | *TBD* | RootFS (extensions, packages, configs) + CephFS PVC (`/workspace`) | Running VSCode server, CPU RAM, GPU VRAM | *TBD* | *Pending Run* |
