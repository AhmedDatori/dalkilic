#!/bin/bash
# 2D-mode test bench on a fresh Colab GPU runtime (no 3D reconstruction): a designed building + real crack photos.
#   bash flat_bringup.sh setup    code, textures, models, photo pack, packages; starts the brain (Qwen3-8B on vLLM)
#   bash flat_bringup.sh build    building, crack panels (held-out photos), validation, preview images -> Drive runs/flat_preview
#   bash flat_bringup.sh gate     calibrate the crack gate on this building (team training photos only)
#   bash flat_bringup.sh serve    base station + dashboard, world service, public link
set -x
B="gdrive:Projects/Crack Robot Test Bench"
S=/content/scenes/flat
mkdir -p /content/logs /content/tb /content/scenes /content/models /content/runs
which rclone >/dev/null || (curl -s https://rclone.org/install.sh | bash >/dev/null 2>&1)
case "$1" in
demo)
  # one-shot start on a fresh runtime from the Drive folder (mounted by Run_Demo_2D.ipynb, or rclone): ~10 min
  D="/content/drive/MyDrive/Projects/Crack Robot Test Bench"
  get() { if [ -d "$D" ]; then mkdir -p "$2" && cp -r "$D/$1/." "$2/"; else rclone copy "$B/$1" "$2" -q; fi; }
  if [ ! -d /content/capstone/basestation ]; then
    get code /content/code_dl && mkdir -p /content/capstone && tar xzf /content/code_dl/code.tgz -C /content/capstone
  fi
  cp /content/capstone/testbed/colab/*.sh /content/tb/
  [ -d /content/models/crack_v3 ] || get models /content/models
  mkdir -p /content/capstone/models && ln -sfn /content/models/crack_e3 /content/capstone/models/crack
  [ -f $S/scene_gate.npz ] || get scenes/flat $S
  ls $S | head -20
  python -c "import vllm" 2>/dev/null || pip -q install vllm 2>&1 | tail -1
  pip -q install fastapi "uvicorn[standard]" timm pandas scikit-learn opencv-python-headless scipy trimesh websockets 2>&1 | tail -1
  GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  MODEL=Qwen/Qwen3-8B; UTIL=0.5
  if [ "$GPU_GB" -lt 30000 ]; then MODEL=Qwen/Qwen3-8B-FP8; UTIL=0.68; fi
  pkill -f "vllm serve"; sleep 2
  setsid nohup vllm serve $MODEL --served-model-name Qwen/Qwen3-8B --port 8000 --gpu-memory-utilization $UTIL --max-model-len 16384 \
    --reasoning-parser qwen3 --max-logprobs 10 > /content/logs/vllm.log 2>&1 < /dev/null &
  [ -f /content/code_dl/dist.tgz ] && tar xzf /content/code_dl/dist.tgz -C /content/capstone/dashboard     # prebuilt dashboard
  if [ ! -f /content/capstone/dashboard/dist/index.html ]; then
    which node || (curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null 2>&1; apt-get install -y nodejs >/dev/null 2>&1)
    (cd /content/capstone/dashboard && npm ci --no-audit --no-fund >/dev/null 2>&1 && npm run build 2>&1 | tail -2)
  fi
  for i in $(seq 1 240); do curl -s localhost:8000/v1/models >/dev/null && break; sleep 5; done
  curl -s localhost:8000/v1/models | head -c 120; echo
  bash "$0" serve ;;
setup)
  rm -rf /content/capstone && mkdir -p /content/capstone
  rclone copy "$B/code/code.tgz" /content/ -q && tar xzf /content/code.tgz -C /content/capstone && echo CODE_OK
  cp /content/capstone/testbed/colab/*.sh /content/tb/
  [ -d /content/models/crack_v3 ] || rclone copy "$B/models" /content/models -q
  mkdir -p /content/capstone/models && ln -sfn /content/models/crack_e3 /content/capstone/models/crack
  if [ ! -f /content/pack/table.csv ]; then
    mkdir -p /content/pack_parts && rclone copy "$B/data/v3_pack_parts" /content/pack_parts -q && cat /content/pack_parts/v3part_* > /content/v3.tar && \
    mkdir -p /content/pack_x && tar xf /content/v3.tar -C /content/pack_x && rm /content/v3.tar && rm -rf /content/pack_parts && \
    mv /content/pack_x/v3_pack /content/pack && rmdir /content/pack_x
  fi
  wc -l /content/pack/table.csv && echo PACK_OK
  python -c "import vllm" 2>/dev/null || pip -q install vllm 2>&1 | tail -1
  pip -q install fastapi "uvicorn[standard]" timm pandas scikit-learn opencv-python-headless scipy trimesh websockets 2>&1 | tail -1
  python -c "import torch;print('torch',torch.__version__,torch.cuda.is_available())"
  # brain: Qwen3-8B (FP8 on a 24 GB L4, bf16 on an A100)
  GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  MODEL=Qwen/Qwen3-8B; UTIL=0.5
  if [ "$GPU_GB" -lt 30000 ]; then MODEL=Qwen/Qwen3-8B-FP8; UTIL=0.68; fi
  pkill -f "vllm serve"; sleep 2
  nohup vllm serve $MODEL --served-model-name Qwen/Qwen3-8B --port 8000 --gpu-memory-utilization $UTIL --max-model-len 16384 \
    --reasoning-parser qwen3 --max-logprobs 10 > /content/logs/vllm.log 2>&1 &
  # dashboard build (Node 22)
  which node || (curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null 2>&1; apt-get install -y nodejs >/dev/null 2>&1)
  (cd /content/capstone/dashboard && npm ci --no-audit --no-fund >/dev/null 2>&1 && npm run build 2>&1 | tail -3)
  for i in $(seq 1 180); do curl -s localhost:8000/v1/models >/dev/null && break; sleep 5; done
  curl -s localhost:8000/v1/models | head -c 200; echo
  echo SETUP_DONE ;;
build)
  cd /content/capstone/testbed
  python make_building.py $S
  python place_panels_view.py $S /content/pack --set test --count 227 --seed 0 --tries 80
  python validate_panels.py $S anchors.json
  rm -rf /content/runs/flat_preview && python preview_views.py $S /content/runs/flat_preview
  rclone copy /content/runs/flat_preview "$B/runs/flat_preview" -q
  rclone copy $S "$B/scenes/flat" -q --exclude "photos/**"
  echo BUILD_DONE ;;
gate)
  PLACER=place_panels_view.py PLACER_ARGS="--tries 80" bash /content/tb/fit_gate.sh $S flat
  rclone copy $S "$B/scenes/flat" -q --exclude "photos/**"
  rclone copy /content/runs "$B/runs" -q --include "flat_*"
  echo GATE_DONE ;;
serve)
  EQ_SERVE_DASHBOARD=1 bash /content/tb/svc.sh restart station $S
  sleep 25
  bash /content/tb/svc.sh restart world $S
  sleep 10
  bash /content/tb/tunnel.sh
  echo "BENCH READY: $(cat /content/logs/url.txt)" ;;
esac
