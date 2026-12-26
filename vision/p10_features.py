# Dalkılıç capstone, final vision round, phase 10 (21 Dec 2026): frozen features of 22 large backbones for the screening (Colab GPU). See vision/README.md.
"""Phase 10, stage 1: frozen features of the real photos for strong (large) backbones. Runs on the Colab VM.

No training and no labels are used here. For every backbone and view, every one of the 2,373 real photos (study,
reserve and excluded alike; the probes later use only what the rules allow) gets:
  pool    the model's own pooled feature (timm forward_head(pre_logits=True): CLS token for DINOv3/EVA/CLIP-type,
          attention pooling for SigLIP/PE/AIMv2 where that is the model's head, average pool + norm for ConvNeXt)
  mean    the mean of the patch tokens after the final norm (ConvNeXt: same as pool, not stored twice)
each for the photo and for its horizontal mirror (`_f`), as float16.

Views:  sq224 = the study's preprocessing (photo squashed to a square, cache 384, bilinear to 224)
        lb224 = letterboxed (whole photo kept with its shape, padded with grey to a square), cache 384, to 224
        sq448 = squashed, cache 512, to 448 (only for backbones named with --hi)

    python p10_features.py --models a,b,c [--views sq224,lb224] [--out /content/exp/10_push/features]
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, EXP, load_cache, log, n_params, normalise, read_labels  # noqa: E402

OUT = Path(os.environ.get("P10_FEAT", EXP / "10_push" / "features"))


def letterbox_cache(rows, side=384, name="p10_all_lb"):
    """Whole photo resized to fit side x side keeping its shape (BICUBIC), centred on a grey square."""
    from PIL import Image
    path = EXP / "cache" / f"{name}_{side}.npy"
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        im = Image.open(DATA / r["relative_path"]).convert("RGB")
        w, h = im.size
        s = side / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        im = im.resize((nw, nh), Image.BICUBIC)
        can = Image.new("RGB", (side, side), (124, 116, 104))
        can.paste(im, ((side - nw) // 2, (side - nh) // 2))
        return np.asarray(can).transpose(2, 0, 1)
    with ThreadPoolExecutor(8) as ex:
        arr = np.stack(list(ex.map(one, rows)))
    np.save(path, arr)
    return arr


def create(name, img_size):
    import timm
    stream = "_7b_" in name or "_3b_" in name
    kw = dict(pretrained=not stream, num_classes=0)
    try:
        m = timm.create_model(name, img_size=img_size, **kw)
    except TypeError:
        m = timm.create_model(name, **kw)
    if stream:
        # The 7B weights are a 27 GB float32 file: timm's own loader would hold the model and the whole file in memory
        # at once (54 GB, more than the VM has). So copy the published tensors into the model one at a time.
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        path = hf_hub_download("timm/" + name, "model.safetensors")
        sd = m.state_dict()
        with safe_open(path, "pt", device="cpu") as f:
            keys = set(f.keys())
            missing, unexpected = sorted(set(sd) - keys), sorted(keys - set(sd))
            assert not unexpected and all(k.startswith(("head", "fc_norm")) for k in missing), (missing[:5], unexpected[:5])
            for k in keys:
                t = f.get_tensor(k)
                assert t.shape == sd[k].shape, (k, t.shape, sd[k].shape)
                sd[k].copy_(t)
        os.remove(os.path.realpath(path))
    return m


def feats_of(m, x):
    """(pooled, patch mean or None) for a normalised batch."""
    t = m.forward_features(x)
    pool = m.forward_head(t, pre_logits=True)
    mean = cls1 = None
    if t.ndim == 3:
        npt = getattr(m, "num_prefix_tokens", 1 if getattr(m, "cls_token", None) is not None else 0)
        mean = t[:, npt:].mean(1)
        if npt >= 2 and "radio" in type(m).__name__.lower() + str(getattr(m, "pretrained_cfg", {}).get("hf_hub_id", "")):
            cls1 = t[:, 1]       # RADIO: second summary token (the DINOv3-7B teacher's); the first is SigLIP2-g's
    return pool, mean, cls1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--views", default="sq224,lb224")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--keep-weights", action="store_true", help="do not delete the downloaded weights afterwards")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_labels()
    assert len(rows) == 2373
    ids = np.array([r["image_id"] for r in rows])
    caches = {}

    def cache(view):
        if view not in caches:
            if view == "sq224":
                caches[view] = (torch.from_numpy(load_cache(rows, side=384, name="p10_all")), 224)
            elif view == "lb224":
                caches[view] = (torch.from_numpy(letterbox_cache(rows, 384)), 224)
            elif view == "sq448":
                caches[view] = (torch.from_numpy(load_cache(rows, side=512, name="p10_all")), 448)
            elif view == "lb448":
                caches[view] = (torch.from_numpy(letterbox_cache(rows, 512, "p10_all_lb")), 448)
            else:
                raise ValueError(view)
        return caches[view]

    for name in a.models.split(","):
        for view in a.views.split(","):
            tag = f"{name}__{view}"
            if (OUT / f"{tag}.npz").exists() or (OUT / f"{tag}.failed.json").exists():
                continue
            try:
                c, size = cache(view)
                t0 = time.time()
                m = create(name, size)
                import timm
                cfg = timm.data.resolve_data_config({}, model=m)
                big = n_params(m) > 1.5e9
                dt = torch.bfloat16
                if big:     # parameters in bfloat16 (buffers such as rotary tables stay float32), one at a time
                    for p_ in m.parameters():
                        p_.data = p_.data.to(dt)
                m = m.cuda().eval()
                info = dict(model=name, view=view, input_size=size, params=n_params(m), mean_std=[cfg["mean"], cfg["std"]],
                            native_input=list(cfg.get("input_size", [])), load_s=round(time.time() - t0, 1),
                            num_prefix_tokens=getattr(m, "num_prefix_tokens", None), weights_dtype=str(next(m.parameters()).dtype))
                bs = max(4, a.bs // (4 if size > 300 else 1) // (4 if big else 1))
                out = {"pool": [], "pool_f": [], "mean": [], "mean_f": [], "cls1": [], "cls1_f": []}
                t1 = time.time()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for i in range(0, len(rows), bs):
                        xb = c[i:i + bs].cuda(non_blocking=True)
                        x = F.interpolate(xb.float() / 255.0, size=(size, size), mode="bilinear", antialias=True,
                                          align_corners=False)
                        x = normalise(x, cfg["mean"], cfg["std"])
                        if big:
                            x = x.to(dt)
                        for suf, xx in (("", x), ("_f", x.flip(3))):
                            p, mn, c1 = feats_of(m, xx)
                            out["pool" + suf].append(p.float().cpu())
                            if mn is not None:
                                out["mean" + suf].append(mn.float().cpu())
                            if c1 is not None:
                                out["cls1" + suf].append(c1.float().cpu())
                    torch.cuda.synchronize()
                    info["extract_s"] = round(time.time() - t1, 1)
                    # speed: photos per second, batch 32 (8 for the very large), one view, after warm-up
                    sb = 8 if big else 32
                    xs = x[:sb] if len(x) >= sb else x
                    for _ in range(2):
                        feats_of(m, xs)
                    torch.cuda.synchronize()
                    t = time.time()
                    for _ in range(5):
                        feats_of(m, xs)
                    torch.cuda.synchronize()
                    info["photos_per_s"] = round(5 * len(xs) / (time.time() - t), 1)
                    info["speed_batch"] = len(xs)
                arrs = {k: torch.cat(v).numpy().astype(np.float16) for k, v in out.items() if v}
                info["dims"] = {k: list(v.shape) for k, v in arrs.items()}
                info["finite"] = bool(all(np.isfinite(v.astype(np.float32)).all() for v in arrs.values()))
                np.savez(OUT / f"{tag}.npz", ids=ids, **arrs)
                json.dump(info, open(OUT / f"{tag}.json", "w"), indent=1)
                log(tag, info["params"], info["dims"], info["photos_per_s"], "photos/s", "finite", info["finite"],
                    f"{time.time() - t0:.0f}s")
                del m
                torch.cuda.empty_cache()
            except Exception:
                log("FAILED", tag, traceback.format_exc()[-1200:])
                json.dump(dict(model=name, view=view, error=traceback.format_exc()[-3000:]),
                          open(OUT / f"{tag}.failed.json", "w"))
                torch.cuda.empty_cache()
        if not a.keep_weights:      # the VM disk is not endless: drop the downloaded weights of this backbone
            hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
            for d in hub.glob("models--timm--" + name.split(".")[0] + "*"):
                shutil.rmtree(d, ignore_errors=True)
    log("FEATURES_DONE", a.models)


if __name__ == "__main__":
    main()
