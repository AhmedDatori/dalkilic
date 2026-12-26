#!/bin/bash
# Colab: download the Meta Eyeful Tower "apartment" capture (MIT licence) and install gsplat. Runs detached; log in /content/logs.
set -x
S3=s3://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15/EyefulTower/apartment
D=/content/scenes/apartment
mkdir -p $D /content/logs
cd $D
aws s3 cp --no-sign-request $S3/mesh.obj . --quiet
aws s3 cp --no-sign-request $S3/mesh.mtl . --quiet
aws s3 cp --no-sign-request $S3/mesh.jpg . --quiet
aws s3 cp --no-sign-request $S3/cameras.json . --quiet
aws s3 cp --no-sign-request $S3/splits.json . --quiet
aws s3 cp --no-sign-request $S3/index.html . --quiet
aws s3 cp --no-sign-request --recursive $S3/colmap/sparse colmap/sparse --quiet
aws s3 cp --no-sign-request --recursive $S3/colmap/images_4 colmap/images_4 --quiet
ls colmap/sparse/*; ls colmap/images_4 | head -3; ls colmap/images_4 | wc -l; du -sh $D
echo DOWNLOAD_DONE
