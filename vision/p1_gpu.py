# Dalkılıç capstone, final vision round, phase 1: GPU features for the duplicate search and the detector screening (Colab). See vision/README.md.
"""Phase 1 on the GPU: features for the duplicate search and the AI-generated check. Resumable: finished parts are skipped.

Inputs on the VM:  /content/data/images/..., /content/data/labels.csv (real set)
                   /content/synth/thumbs/*.jpg, /content/synth/synth_fp.csv (the project's own AI-generated images)
Outputs:           /content/exp/01_audit/gpu/
  real_<feat>.npz   for each real photo: full view, mirrored view and four corner crops (75 %) -> crop/copy matches
  synth_<feat>.npz  for each generated image: full view
  detectors.csv     scores from openly available AI-image detectors (screening only), real photos + sample of generated
"""
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, EXP, ROOT, log, read_labels  # noqa: E402

OUT = EXP / "01_audit" / "gpu"
SYN = ROOT / "synth"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def views(im, side=224):
    """full, mirrored, and four 75 % corner crops, each squashed to side x side."""
    w, h = im.size
    cw, ch = int(w * 0.75), int(h * 0.75)
    boxes = [(0, 0, cw, ch), (w - cw, 0, w, ch), (0, h - ch, cw, h), (w - cw, h - ch, w, h)]
    full = im.resize((side, side), Image.BICUBIC)
    out = [full, full.transpose(Image.FLIP_LEFT_RIGHT)] + [im.crop(b).resize((side, side), Image.BICUBIC) for b in boxes]
    return np.stack([np.asarray(v) for v in out])


def embed(model, arrays, mean, std, bs=128):
    feats = []
    m = torch.tensor(mean, device=DEV).view(1, 3, 1, 1)
    s = torch.tensor(std, device=DEV).view(1, 3, 1, 1)
    with torch.inference_mode(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        for i in range(0, len(arrays), bs):
            x = torch.from_numpy(arrays[i:i + bs]).to(DEV).permute(0, 3, 1, 2).float() / 255.0
            f = model((x - m) / s).float()
            feats.append(F.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(feats).astype(np.float16)


def feature_models():
    import timm
    out = {}
    # DINOv2 ViT-S: general similarity
    m = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(DEV).eval()
    out["dinov2"] = (m, IMNET)
    # SSCD: Meta's copy-detection model, built to match edited copies (resized, cropped, recoloured)
    try:
        import urllib.request
        p = Path("/content/sscd_disc_mixup.torchscript.pt")
        if not p.exists():
            urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt", p)
        out["sscd"] = (torch.jit.load(str(p)).to(DEV).eval(), IMNET)
    except Exception as ex:
        log("SSCD not available:", ex)
    return out


def real_part(models):
    rows = read_labels()
    todo = [k for k in models if not (OUT / f"real_{k}.npz").exists()]
    if not todo:
        return
    log("decoding real photos", len(rows))
    t = time.time()
    arr = np.stack([views(Image.open(DATA / r["relative_path"]).convert("RGB")) for r in rows])  # (N, 6, 224, 224, 3)
    log("decoded in", round(time.time() - t), "s")
    n = len(rows)
    for k in todo:
        model, (mean, std) = models[k]
        f = embed(model, arr.reshape(n * 6, 224, 224, 3), mean, std).reshape(n, 6, -1)
        np.savez_compressed(OUT / f"real_{k}.npz", ids=np.array([r["image_id"] for r in rows]), feats=f)
        log("real", k, f.shape)


def synth_part(models):
    rows = [r for r in csv.DictReader(open(SYN / "synth_fp.csv")) if not r["error"]]
    todo = [k for k in models if not (OUT / f"synth_{k}.npz").exists()]
    if not todo:
        return
    log("decoding generated images", len(rows))
    arr = np.stack([np.asarray(Image.open(SYN / "thumbs" / r["thumb"]).convert("RGB").resize((224, 224), Image.BICUBIC)) for r in rows])
    for k in todo:
        model, (mean, std) = models[k]
        f = embed(model, arr, mean, std)
        np.savez_compressed(OUT / f"synth_{k}.npz", keys=np.array([r["key"] for r in rows]), feats=f)
        log("synth", k, f.shape)


DETECTORS = ["Organika/sdxl-detector", "umm-maybe/AI-image-detector", "Ateeqq/ai-vs-human-image-detector",
             "haywoodsloan/ai-image-detector-deploy", "dima806/ai_vs_real_image_detection"]
FAKE_WORDS = ("artificial", "ai", "fake", "generated", "sd", "synthetic")


def detector_part():
    from transformers import pipeline
    path = OUT / "detectors.csv"
    done = set()
    if path.exists():
        done = {r["detector"] for r in csv.DictReader(open(path))}
    rows = read_labels()
    syn = [r for r in csv.DictReader(open(SYN / "synth_fp.csv")) if not r["error"]]
    rng = np.random.default_rng(0)
    syn = [syn[i] for i in sorted(rng.choice(len(syn), size=min(800, len(syn)), replace=False))]
    items = [("real", r["image_id"], DATA / r["relative_path"]) for r in rows] + \
            [("synth", r["key"], SYN / "thumbs" / r["thumb"]) for r in syn]
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["detector", "set", "id", "p_ai", "labels"])
        for det in DETECTORS:
            if det in done:
                continue
            try:
                pipe = pipeline("image-classification", model=det, device=0 if DEV == "cuda" else -1)
                labels = list(pipe.model.config.id2label.values())
                fake = [l for l in labels if any(wd == l.lower() or l.lower().startswith(wd) for wd in FAKE_WORDS)]
                log(det, "labels", labels, "AI label", fake)
                if len(fake) != 1:
                    log("skip: cannot tell which label means AI")
                    continue
                t = time.time()
                for i in range(0, len(items), 64):
                    chunk = items[i:i + 64]
                    ims = [Image.open(p).convert("RGB") for _, _, p in chunk]
                    res = pipe(ims, top_k=None, batch_size=32)
                    for (s, uid, _), r in zip(chunk, res):
                        sc = {d["label"]: d["score"] for d in r}
                        w.writerow([det, s, uid, round(sc[fake[0]], 5), "|".join(labels)])
                f.flush()
                log(det, "done in", round(time.time() - t), "s")
                del pipe
                torch.cuda.empty_cache()
            except Exception:
                log("detector failed", det, traceback.format_exc()[-600:])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = feature_models()
    real_part(models)
    synth_part(models)
    del models
    torch.cuda.empty_cache()
    detector_part()
    log("PHASE1_GPU_DONE")


if __name__ == "__main__":
    main()
