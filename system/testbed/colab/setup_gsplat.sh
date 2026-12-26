#!/bin/bash
set -x
cd /content
python -c "import torch;print(torch.__version__, torch.version.cuda)"
nvcc --version | tail -2
pip -q install ninja
pip -q install "gsplat==1.5.3" 2>&1 | tail -2
[ -d gsplat ] || git clone -q --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git
cd gsplat/examples && sed -i '/^gsplat/d;/^torch/d' requirements.txt && cat requirements.txt && pip -q install -r requirements.txt 2>&1 | tail -3
python -c "import gsplat,torch;from gsplat import rasterization;print('gsplat',gsplat.__version__)"
echo GSPLAT_DONE
