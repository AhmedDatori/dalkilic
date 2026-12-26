# Dalkılıç capstone, final vision round, phases 5-10: standalone predictor shipped in every final DINOv3 / RADIO / PE model folder. See vision/README.md.
"""Crack photo classifier (final model of the clean-start study): element (Wall, Beam, Slab, Column) and damage level
(Low, Medium, High) for each image file.

Standalone: needs only torch, timm, safetensors, numpy and Pillow, plus config.json and model.safetensors in one folder
(by default the folder this script sits in). No internet access is needed.

    python predict.py photo1.jpg photo2.webp ...            # one line per photo
    python predict.py --json photo1.jpg ...                  # JSON with all probabilities
    python predict.py --model-dir /path/to/model --device cpu photo.jpg

Preprocessing is exactly the one used in training and in the study, with the sizes read from config.json: open with
PIL, convert to RGB, squash the whole photo to cache_side x cache_side with BICUBIC (no crop, aspect ratio not kept,
EXIF rotation not applied), then a bilinear, antialiased resize to input_size x input_size in torch, divide by 255,
normalise with the model's mean and std. 224 px model: 384 then 224. 448 px model: 768 then 448.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent


class CrackNet(nn.Module):
    """DINOv3 ViT-S/16 backbone (CLS + pooled feature from timm, num_classes=0) with two linear heads."""

    def __init__(self, cfg):
        super().__init__()
        import timm
        self.backbone = timm.create_model(cfg["timm_model"], pretrained=False, num_classes=0,
                                          img_size=cfg["input_size"])
        d = self.backbone.num_features
        self.element = nn.Linear(d, len(cfg["elements"]))
        self.damage = nn.Linear(d, len(cfg["levels"]))
        self.input_size = int(cfg["input_size"])
        self.register_buffer("mean", torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def forward(self, x01):
        """x01: float tensor (N, 3, input_size, input_size) with values in [0, 1]. Returns (element logits, damage logits)."""
        f = self.backbone((x01 - self.mean) / self.std).float()
        return self.element(f), self.damage(f)


def load_model(model_dir=HERE, device="cpu"):
    from safetensors.torch import load_file
    model_dir = Path(model_dir)
    cfg = json.load(open(model_dir / "config.json"))
    net = CrackNet(cfg)
    net.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
    return net.to(device).eval(), cfg


def load_photo(path, cache_side=384):
    """File -> uint8 tensor (3, cache_side, cache_side), the same as the study's photo cache."""
    im = Image.open(path).convert("RGB").resize((cache_side, cache_side), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).transpose(2, 0, 1).copy())


def to_input(x_uint8, size=224):
    """uint8 (N, 3, cache_side, cache_side) -> float (N, 3, size, size) in [0, 1]."""
    return F.interpolate(x_uint8.float() / 255.0, size=(size, size), mode="bilinear", antialias=True,
                         align_corners=False)


@torch.inference_mode()
def predict_tensors(net, x_uint8, device="cpu", bs=64, bf16=False):
    """Cached-style uint8 photos -> (element probs, damage probs) as numpy float32 arrays."""
    pe, pd = [], []
    for i in range(0, len(x_uint8), bs):
        x = to_input(x_uint8[i:i + bs].to(device), net.input_size)
        if bf16:
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                le, ld = net(x)
        else:
            le, ld = net(x)
        pe.append(torch.softmax(le.float(), 1).cpu())
        pd.append(torch.softmax(ld.float(), 1).cpu())
    return torch.cat(pe).numpy(), torch.cat(pd).numpy()


def predict_files(net, cfg, paths, device="cpu", bs=64, bf16=False):
    out = []
    for i in range(0, len(paths), bs):
        chunk = paths[i:i + bs]
        x = torch.stack([load_photo(p, cfg["cache_side"]) for p in chunk])
        pe, pd = predict_tensors(net, x, device, bs, bf16)
        for p, e, d in zip(chunk, pe, pd):
            out.append(dict(file=str(p),
                            element=cfg["elements"][int(e.argmax())], element_prob=round(float(e.max()), 4),
                            damage=cfg["levels"][int(d.argmax())], damage_prob=round(float(d.max()), 4),
                            element_probs={k: float(v) for k, v in zip(cfg["elements"], e)},
                            damage_probs={k: float(v) for k, v in zip(cfg["levels"], d)}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", nargs="+", help="image files (any format Pillow opens)")
    ap.add_argument("--model-dir", default=str(HERE), help="folder with config.json and model.safetensors")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (as in the study's evaluation); default float32")
    ap.add_argument("--json", action="store_true", help="print JSON with all probabilities")
    a = ap.parse_args()
    net, cfg = load_model(a.model_dir, a.device)
    res = predict_files(net, cfg, a.images, a.device, bf16=a.bf16)
    if a.json:
        json.dump(res, sys.stdout, indent=1)
        print()
        return
    for r in res:
        pe = " ".join(f"{k}={v:.2f}" for k, v in r["element_probs"].items())
        pd = " ".join(f"{k}={v:.2f}" for k, v in r["damage_probs"].items())
        print(f"{r['file']}\t{r['element']} ({r['element_prob']:.2f})\t{r['damage']} ({r['damage_prob']:.2f})"
              f"\t[{pe}] [{pd}]")


if __name__ == "__main__":
    main()
