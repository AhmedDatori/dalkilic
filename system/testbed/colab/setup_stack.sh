#!/bin/bash
# Colab: fetch the code, models and photo pack from Drive; install the base station deps; install vLLM in its own venv
# (keeps gsplat's torch untouched) and download the open-weights brain model. Detached; log /content/logs/setup_stack.log
set -x
B="gdrive:Projects/Crack Robot Test Bench"
mkdir -p /content/capstone /content/models /content/pack_parts
rclone copy "$B/code/code.tgz" /content/ -q && tar xzf /content/code.tgz -C /content/capstone && echo CODE_OK
rclone copy "$B/models" /content/models -q && ls -R /content/models | head -30 && echo MODELS_OK
# crack photo pack (team / student / external photos + table.csv)
if [ ! -f /content/pack/table.csv ]; then
  rclone copy "$B/data/v3_pack_parts" /content/pack_parts -q && cat /content/pack_parts/v3part_* > /content/v3.tar && \
  mkdir -p /content/pack_x && tar xf /content/v3.tar -C /content/pack_x && rm /content/v3.tar && rm -rf /content/pack_parts && \
  mv /content/pack_x/v3_pack /content/pack && rmdir /content/pack_x; wc -l /content/pack/table.csv && echo PACK_OK
fi
# base station dependencies (system python, shares torch with gsplat)
pip -q install fastapi "uvicorn[standard]" timm pandas scikit-learn opencv-python-headless trimesh 2>&1 | tail -1
# the crack models expect models/crack inside the repo
mkdir -p /content/capstone/models && ln -sfn /content/models/crack_e3 /content/capstone/models/crack
# vLLM in an isolated venv
pip -q install uv 2>&1 | tail -1
if [ ! -x /content/vllm-env/bin/vllm ]; then
  uv venv -q /content/vllm-env --python 3.12 && VIRTUAL_ENV=/content/vllm-env uv pip install -q vllm 2>&1 | tail -3
fi
/content/vllm-env/bin/python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)"
/content/vllm-env/bin/python -c "from huggingface_hub import snapshot_download as s;p=s('Qwen/Qwen3-8B');print(p)" 2>&1 | tail -1
echo SETUP_STACK_DONE
