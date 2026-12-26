# Dalkılıç capstone, final vision round, phase 3: frozen features, sizes and speed of the 11 small backbones (Colab GPU). See vision/README.md.
"""Phase 3, step 1: frozen features of every photo for every model (no training), parameter counts, inference speed.

Does not depend on the folds, so it runs while the folds are being prepared. Resumable per model.

    python p3_features.py [model ...]      -> /content/exp/03_frozen/features/<model>.npz, <model>.json
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import EXP, MODELS, build_backbone, eval_view, load_cache, log, n_params, normalise, read_labels  # noqa: E402

OUT = EXP / "03_frozen" / "features"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sys.argv[1:] or list(MODELS)
    rows = read_labels()
    cache = torch.from_numpy(load_cache(rows)).cuda()
    for key in keys:
        if (OUT / f"{key}.npz").exists():
            continue
        try:
            t0 = time.time()
            bb = build_backbone(key).cuda().eval()
            info = dict(model=key, hf_id=MODELS[key][1], licence=MODELS[key][2], params_backbone=n_params(bb),
                        feature_dim=bb.dim, mean=bb.mean, std=bb.std, load_s=round(time.time() - t0, 1))
            if key.startswith("siglino"):
                x = normalise(eval_view(cache[:8]), bb.mean, bb.std)
                info["check_vs_official"] = bb.check(x)
                info["load_report"] = bb.load_report
                bb._official = []
                torch.cuda.empty_cache()
                log("siglino check", info["check_vs_official"])
            feats = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(rows), 128):
                    feats.append(bb(normalise(eval_view(cache[i:i + 128]), bb.mean, bb.std)).float().cpu())
                # speed: 64 photos per batch, after warm-up
                x = normalise(eval_view(cache[:64]), bb.mean, bb.std)
                for _ in range(3):
                    bb(x)
                torch.cuda.synchronize()
                t = time.time()
                for _ in range(10):
                    bb(x)
                torch.cuda.synchronize()
                info["images_per_s_bs64_bf16"] = round(640 / (time.time() - t), 1)
            F = torch.cat(feats).numpy().astype(np.float32)
            info["finite"] = bool(np.isfinite(F).all())
            np.savez_compressed(OUT / f"{key}.npz", ids=np.array([r["image_id"] for r in rows]), feats=F)
            json.dump(info, open(OUT / f"{key}.json", "w"), indent=1)
            log(key, F.shape, info["params_backbone"], info["images_per_s_bs64_bf16"], "img/s", "finite", info["finite"])
            del bb
            torch.cuda.empty_cache()
        except Exception:
            log("FAILED", key, traceback.format_exc()[-1500:])
            json.dump(dict(model=key, error=traceback.format_exc()[-3000:]), open(OUT / f"{key}.failed.json", "w"))
    log("FEATURES_DONE")


if __name__ == "__main__":
    main()
