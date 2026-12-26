#!/bin/bash
# Colab: train a 3D Gaussian Splat of a scene with gsplat's reference trainer (MCMC strategy, fixed Gaussian budget).
#   bash train_splat.sh SCENE_DIR DATA_FACTOR MAX_GAUSSIANS STEPS
# SCENE_DIR/colmap holds sparse/0 and images_<factor>. The output keeps the COLMAP frame (no world normalisation),
# so build_scene.py can align it with the capture's mesh / cameras.
set -x
S=$1; F=${2:-4}; CAP=${3:-3000000}; STEPS=${4:-30000}
cd /content/gsplat/examples
D=$S/colmap
# Only the downscaled images_<F> were downloaded: present them as the image folder and train at factor 1
# (gsplat rescales the COLMAP intrinsics to the actual image size; asking for factor F would shrink them again).
rm -rf $D/images $D/images_${F}_png; mkdir -p $D/images
for f in $D/images_$F/*.jpg $D/images_$F/*.JPG $D/images_$F/*.png; do [ -e "$f" ] && ln -sf "$f" "$D/images/$(basename "$f")"; done
python simple_trainer.py mcmc --data-dir $D --data-factor 1 --result-dir $S/train --max-steps $STEPS \
  --strategy.cap-max $CAP --no-normalize-world-space --test-every 50 --disable-viewer \
  --save-steps $STEPS --eval-steps $STEPS --ply-steps $STEPS --save-ply
echo TRAIN_EXIT $?
ls -la $S/train/ckpts $S/train/ply 2>/dev/null
cat $S/train/stats/val_step*.json 2>/dev/null
