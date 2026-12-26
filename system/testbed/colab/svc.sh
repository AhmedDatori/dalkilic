#!/bin/bash
# Colab service control (a script file, so pkill patterns never match the caller's own command line)
#   bash svc.sh restart world SCENE | restart station SCENE (uses SCENE/scene_gate.npz) | stop all | status
R=/content/capstone
case "$1 $2" in
  "restart world") pkill -f "world.py"; sleep 1; pkill -9 -f "world.py"; sleep 1; cd $R/testbed && nohup python world.py "$3" > /content/logs/world.log 2>&1 & ;;
  "restart station") pkill -f "server.py"; sleep 3; pkill -9 -f "server.py"; for i in 1 2 3 4 5 6 7 8 9 10; do ss -ltn | grep -q ":8765 " || break; sleep 1; done; cd $R/basestation && EQ_LLM_BASE=http://127.0.0.1:8000/v1 EQ_LLM_MODEL=Qwen/Qwen3-8B \
      EQ_LLM_CONFIG=$(ls -d /root/.cache/huggingface/hub/models--Qwen--Qwen3-8B*/snapshots/*/ 2>/dev/null | head -1)config.json EQ_LLM_LICENCE=Apache-2.0 \
      EQ_V3_DIR=/content/models/crack_v3 EQ_SERVE_DASHBOARD=${EQ_SERVE_DASHBOARD:-0} EQ_SCENE_GATE_FILE=${3:-/content/scenes/apartment/bench}/scene_gate.npz EQ_STREAM=mjpeg nohup python server.py > /content/logs/station.log 2>&1 & ;;
  "stop all") pkill -9 -f "world.py"; pkill -9 -f "server.py" ;;
  "status "*) ps aux | grep -E "python3? (world|server|simple_trainer)|vllm serve|cloudflared" | grep -v grep | cut -c1-160 ;;
esac
