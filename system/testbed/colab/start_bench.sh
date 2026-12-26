#!/bin/bash
# Colab: start the whole test bench and publish the dashboard.
#   bash start_bench.sh SCENE_DIR
# 1 brain: Qwen3-8B (open weights, Apache-2.0) served by vLLM on :8000 (own venv), reasoning parser on
# 2 base station: basestation/server.py (planner, mapping, inspection, coordinator, dashboard on :5173)
#   with the crack gate + CrackNet v3 + memory for close-ups, and the coordinator pointed at the local model
# 3 world: testbed/world.py (splat camera images, floor-plan LiDAR and motion) on the simulator link :7777
# 4 public link: Cloudflare quick tunnel to :5173 (URL in /content/logs/url.txt and on Drive)
set -x
SCENE=${1:-/content/scenes/apartment/bench}
R=/content/capstone
mkdir -p /content/logs
QWEN=$(/content/vllm-env/bin/python -c "from huggingface_hub import snapshot_download as s;print(s('Qwen/Qwen3-8B'))")
pkill -f "vllm serv[e]"; pkill -f "basestation/server.p[y]"; pkill -f "testbed/world.p[y]"; pkill -f "cloudflared tunne[l]"
sleep 2
nohup /content/vllm-env/bin/vllm serve Qwen/Qwen3-8B --port 8000 --gpu-memory-utilization 0.55 --max-model-len 16384 \
  --reasoning-parser qwen3 --max-logprobs 10 > /content/logs/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -s localhost:8000/v1/models >/dev/null && break; sleep 5; done
curl -s localhost:8000/v1/models | head -c 300; echo
# dashboard build (once)
if [ ! -f $R/dashboard/dist/index.html ]; then
  which node || (curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && apt-get install -y nodejs >/dev/null)
  (cd $R/dashboard && npm ci --no-audit --no-fund >/dev/null 2>&1 && npm run build 2>&1 | tail -5)
fi
cd $R/basestation
EQ_LLM_BASE=http://127.0.0.1:8000/v1 EQ_LLM_MODEL=Qwen/Qwen3-8B EQ_LLM_CONFIG=$QWEN/config.json EQ_LLM_LICENCE=Apache-2.0 \
EQ_V3_DIR=/content/models/crack_v3 EQ_SERVE_DASHBOARD=1 EQ_STREAM=mjpeg ${EQ_EXTRA_ENV} \
  nohup python server.py > /content/logs/station.log 2>&1 &
sleep 8
cd $R/testbed && nohup python world.py $SCENE > /content/logs/world.log 2>&1 &
[ -x /content/cloudflared ] || (curl -sL -o /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared)
nohup /content/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:5173 > /content/logs/tunnel.log 2>&1 &
for i in $(seq 1 30); do grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" /content/logs/tunnel.log | head -1 > /content/logs/url.txt; [ -s /content/logs/url.txt ] && break; sleep 2; done
cat /content/logs/url.txt
rclone copy /content/logs/url.txt "gdrive:Projects/Crack Robot Test Bench/runs" -q
sleep 20; tail -5 /content/logs/station.log /content/logs/world.log
echo BENCH_STARTED
