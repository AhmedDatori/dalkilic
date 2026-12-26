#!/bin/bash
# Colab: one fresh, recorded and measured mission on the 2D-mode building (run detached; log /content/logs/run.log)
#   bash measured_run.sh NAME [MINUTES]
# -> /content/runs/NAME: timeline.jsonl, final.json, score/, brain_traces.json, mission.mp4, inspector.mp4, screenshots; copied to Drive runs/NAME
set -x
N=${1:-flat_run}; MIN=${2:-12}
S=/content/scenes/flat; O=/content/runs/$N; R=/content/capstone/testbed
mkdir -p $O /content/logs
if ! curl -s localhost:8000/v1/models >/dev/null; then
  GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  MODEL=Qwen/Qwen3-8B; UTIL=0.5
  if [ "$GPU_GB" -lt 30000 ]; then MODEL=Qwen/Qwen3-8B-FP8; UTIL=0.68; fi
  setsid nohup vllm serve $MODEL --served-model-name Qwen/Qwen3-8B --port 8000 --gpu-memory-utilization $UTIL --max-model-len 16384 \
    --reasoning-parser qwen3 --max-logprobs 10 > /content/logs/vllm.log 2>&1 < /dev/null &
  for i in $(seq 1 240); do curl -s localhost:8000/v1/models >/dev/null && break; sleep 5; done
fi
EQ_SERVE_DASHBOARD=1 bash /content/tb/svc.sh restart station $S
sleep 30
bash /content/tb/svc.sh restart world $S
sleep 15
pgrep -f "cloudflared tunnel" >/dev/null || bash /content/tb/tunnel.sh
cd $R
python record_demo.py $O --minutes $MIN > /content/logs/record.log 2>&1 &
REC=$!
sleep 12
python measure.py $O --seconds $((MIN * 60 - 20)) --every 10
python score.py $S --out $O/score > $O/score.txt 2>&1
curl -s 'localhost:8765/api/brain/traces?limit=500' > $O/brain_traces.json
cp /content/runtime_status.json $O/ 2>/dev/null; cp /content/capstone/runtime/testbed_*.json $O/
wait $REC
for v in mission inspector; do
  [ -f $O/$v.webm ] && ffmpeg -y -loglevel error -i $O/$v.webm -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p $O/$v.mp4
done
rclone copy $O "gdrive:Projects/Crack Robot Test Bench/runs/$N" -q
echo RUN_DONE
