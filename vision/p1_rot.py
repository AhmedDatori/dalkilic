# Dalkılıç capstone, final vision round, phase 1: extra duplicate pass for rotated and flipped copies (Colab). See vision/README.md.
"""Phase 1 duplicate search, extra pass: some research sets hold rotated/flipped copies of the same photo.
SSCD + DINOv2 features of each real photo turned 90/180/270 and flipped (the other 6 of the 8 square symmetries),
each squashed to 224 after turning. Compared later with the full views in real_<feat>.npz. Runs on Colab.
Output: /content/exp/01_audit/gpu/rot_<feat>.npz (ids, feats (N, 6, d))"""
import sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, log, read_labels  # noqa: E402
from p1_gpu import OUT, embed, feature_models  # noqa: E402

OPS = [Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270, Image.TRANSPOSE, Image.TRANSVERSE, Image.FLIP_TOP_BOTTOM]
rows = read_labels()
t = time.time()
arr = np.stack([np.stack([np.asarray(im.transpose(op).resize((224, 224), Image.BICUBIC)) for op in OPS])
                for im in (Image.open(DATA / r["relative_path"]).convert("RGB") for r in rows)])
log("decoded", arr.shape, round(time.time() - t), "s")
n = len(rows)
for k, (model, (mean, std)) in feature_models().items():
    f = embed(model, arr.reshape(n * 6, 224, 224, 3), mean, std).reshape(n, 6, -1)
    np.savez_compressed(OUT / f"rot_{k}.npz", ids=np.array([r["image_id"] for r in rows]), feats=f)
    log("rot", k, f.shape)
log("ROT_DONE")
