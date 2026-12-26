#!/bin/bash
# Bring the whole test bench up on a FRESH Colab GPU runtime (A100 or L4) from the Drive folder, then publish it.
#   bash bringup.sh [apartment|factory]
# Drive: either mounted by the notebook at /content/drive/MyDrive (google.colab.drive.mount), or reachable with rclone.
# Takes ~10 min the first time (installs, gsplat compiles its CUDA kernels once, Qwen3-8B downloads ~16 GB).
set -x
SCENE=${1:-apartment}
B="Projects/Crack Robot Test Bench"
mkdir -p /content/logs /content/tb /content/scenes /content/models /content/runs
get() {   # get DRIVE_SUBPATH LOCAL_DIR
  if [ -d "/content/drive/MyDrive/$B" ]; then mkdir -p "$2" && cp -r "/content/drive/MyDrive/$B/$1/." "$2/"
  else rclone copy "gdrive:$B/$1" "$2" -q; fi
}
# 1 code, models, scene
if [ ! -d /content/capstone/basestation ]; then
  get code /content/code_dl && mkdir -p /content/capstone && tar xzf /content/code_dl/code.tgz -C /content/capstone
fi
cp /content/capstone/testbed/colab/*.sh /content/tb/
[ -d /content/models/crack_v3 ] || get models /content/models
mkdir -p /content/capstone/models && ln -sfn /content/models/crack_e3 /content/capstone/models/crack
[ -f /content/scenes/$SCENE/bench/splat.pt ] || get scenes/$SCENE /content/scenes/$SCENE/bench
# 2 packages: vLLM first (it pins torch), then gsplat (compiles against that torch on first use)
python -c "import vllm" 2>/dev/null || pip -q install vllm
pip -q install "gsplat==1.5.3" fastapi "uvicorn[standard]" timm pandas scikit-learn opencv-python-headless trimesh websockets 2>&1 | tail -1
python -c "import torch,gsplat;from gsplat import rasterization;print('torch',torch.__version__,'gsplat ok')"
# 3 dashboard build (Node 22)
if [ ! -f /content/capstone/dashboard/dist/index.html ]; then
  which node || (curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null 2>&1; apt-get install -y nodejs >/dev/null 2>&1)
  (cd /content/capstone/dashboard && npm ci --no-audit --no-fund >/dev/null 2>&1 && npm run build 2>&1 | tail -3)
fi
# 4 brain: Qwen3-8B on vLLM (about half of an A100 40 GB; on an L4 24 GB the FP8 checkpoint fits)
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
MODEL=Qwen/Qwen3-8B; UTIL=0.5
if [ "$GPU_GB" -lt 30000 ]; then MODEL=Qwen/Qwen3-8B-FP8; UTIL=0.45; fi
pkill -f "vllm serve"; sleep 2
nohup vllm serve $MODEL --served-model-name Qwen/Qwen3-8B --port 8000 --gpu-memory-utilization $UTIL --max-model-len 16384 \
  --reasoning-parser qwen3 --max-logprobs 10 > /content/logs/vllm.log 2>&1 &
for i in $(seq 1 180); do curl -s localhost:8000/v1/models >/dev/null && break; sleep 5; done
curl -s localhost:8000/v1/models | head -c 200; echo
# 5 base station (dashboard on :5173), world, public link
EQ_SERVE_DASHBOARD=1 bash /content/tb/svc.sh restart station /content/scenes/$SCENE/bench
sleep 25
bash /content/tb/svc.sh restart world /content/scenes/$SCENE/bench
sleep 10
bash /content/tb/tunnel.sh
echo "BENCH READY: $(cat /content/logs/url.txt)   (brain inspector: add /?view=inspector)"
