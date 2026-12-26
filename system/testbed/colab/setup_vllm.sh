#!/bin/bash
# Colab: vLLM in its own virtual environment (its own torch build; the system torch used by gsplat stays untouched),
# then the open-weights brain model. Detached; log /content/logs/setup_vllm.log
set -x
pip -q install -U uv 2>&1 | tail -1
uv --version
rm -rf /content/vllm-env
uv venv /content/vllm-env --python 3.12 --seed
VIRTUAL_ENV=/content/vllm-env uv pip install vllm --torch-backend=auto 2>&1 | tail -5
/content/vllm-env/bin/python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__,torch.version.cuda,torch.cuda.is_available())"
/content/vllm-env/bin/python -c "from huggingface_hub import snapshot_download as s;print(s('Qwen/Qwen3-8B'))" 2>&1 | tail -1
echo SETUP_VLLM_DONE
