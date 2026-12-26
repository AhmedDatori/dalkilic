#!/bin/bash
# Colab: 3DGS with gsplat's reference "default" strategy (adaptive density control) and its standard world
# normalisation (the benchmark setup). build_scene.py undoes the normalisation with the parser's transform.
#   bash train_splat_default.sh SCENE_DIR [STEPS]
set -x
S=$1; STEPS=${2:-30000}
D=$S/colmap
cd /content/gsplat/examples
python simple_trainer.py default --data-dir $D --data-factor 1 --result-dir $S/train_default --max-steps $STEPS \
  --test-every 50 --disable-viewer --save-steps $STEPS --eval-steps $STEPS --strategy.absgrad --strategy.grow-grad2d 0.0008
echo TRAIN_EXIT $?
cat $S/train_default/stats/val_step*.json
