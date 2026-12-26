"""Colab (separate venv with the official pycolmap): camera poses for video frames, then undistorted PINHOLE images.

    /content/sfm-env/bin/python sfm.py FRAMES_DIR OUT_DIR
FRAMES_DIR holds one sub-folder per clip (one camera per clip). Matching: sequential within the frame order (the
clips are slow, steady drone flights) with loop detection off; the largest reconstruction is kept and undistorted into
OUT_DIR/{images,sparse/0} for gsplat.
"""
import shutil
import sys
import time
from pathlib import Path

import pycolmap

frames, out = Path(sys.argv[1]), Path(sys.argv[2])
work = out / 'work'
work.mkdir(parents=True, exist_ok=True)
db = work / 'database.db'
t0 = time.time()
if not db.exists():
    ex = pycolmap.FeatureExtractionOptions()
    ex.sift.max_num_features = 8192
    rd = pycolmap.ImageReaderOptions()
    rd.camera_model = 'OPENCV'
    pycolmap.extract_features(db, frames, camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=rd,
                              extraction_options=ex, device=pycolmap.Device.auto)
    print('features', round(time.time() - t0), 's', flush=True)
    sq = pycolmap.SequentialPairingOptions()
    sq.overlap = 20
    sq.quadratic_overlap = True
    pycolmap.match_sequential(db, pairing_options=sq, device=pycolmap.Device.auto)
    print('matching', round(time.time() - t0), 's', flush=True)
maps = pycolmap.incremental_mapping(db, frames, work / 'sparse')
print('mapping', round(time.time() - t0), 's;', {k: m.num_reg_images() for k, m in maps.items()}, flush=True)
best = max(maps.values(), key=lambda m: m.num_reg_images())
print(best.summary(), flush=True)
best_dir = work / 'best'
best_dir.mkdir(exist_ok=True)
best.write(best_dir)
pycolmap.undistort_images(out / 'undist', best_dir, frames)
(out / 'colmap' / 'sparse').mkdir(parents=True, exist_ok=True)
shutil.rmtree(out / 'colmap' / 'sparse' / '0', ignore_errors=True)
shutil.copytree(out / 'undist' / 'sparse', out / 'colmap' / 'sparse' / '0')
if (out / 'colmap' / 'images').exists():
    shutil.rmtree(out / 'colmap' / 'images')
shutil.copytree(out / 'undist' / 'images', out / 'colmap' / 'images')
print('SFM_DONE', best.num_reg_images(), 'images,', best.num_points3D(), 'points,', round(time.time() - t0), 's', flush=True)
