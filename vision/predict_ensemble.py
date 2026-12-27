# Dalkılıç capstone, final vision round, phase 10: predictor of the final 3-network system (averages predict.py members). See vision/README.md.
"""Crack photo classifier, phase 10 final system: three fine-tuned networks averaged (element: Wall, Beam, Slab, Column;
damage level: Low, Medium, High) for each image file.

Folder layout (as on Drive): this script, predict.py and one sub-folder per member network, each holding its own
config.json and model.safetensors. The members are listed in ensemble.json. Each member is run with its own
preprocessing (read from its config.json by predict.py), its softmax probabilities are taken as is (plain view, no flip),
and the three are averaged with equal weight; the answer is the class with the highest mean probability. That is
exactly how the ensemble was scored in cross-validation.

    python predict_ensemble.py photo1.jpg photo2.webp ...
    python predict_ensemble.py --json photo1.jpg
    python predict_ensemble.py --device cpu photo1.jpg       # works, but slow: about 1.14 billion parameters in all

Needs torch, timm (1.0.32 was used), safetensors, numpy and Pillow. No internet access is needed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predict as P  # noqa: E402


def load_ensemble(folder=HERE, device="cpu"):
    folder = Path(folder)
    spec = json.load(open(folder / "ensemble.json"))
    members = []
    for m in spec["members"]:
        net, cfg = P.load_model(folder / m, device)
        members.append((m, net, cfg))
    return spec, members


def predict_files(spec, members, paths, device="cpu", bs=32, bf16=False):
    pe_sum, pd_sum = None, None
    for _, net, cfg in members:
        pe, pd = [], []
        for i in range(0, len(paths), bs):
            x = torch.stack([P.load_photo(p, cfg["cache_side"]) for p in paths[i:i + bs]])
            e, d = P.predict_tensors(net, x, device, bs, bf16)
            pe.append(e)
            pd.append(d)
        pe, pd = np.concatenate(pe), np.concatenate(pd)
        pe_sum = pe if pe_sum is None else pe_sum + pe
        pd_sum = pd if pd_sum is None else pd_sum + pd
    pe, pd = pe_sum / len(members), pd_sum / len(members)
    els, lvs = members[0][2]["elements"], members[0][2]["levels"]
    return [dict(file=str(p), element=els[int(e.argmax())], element_prob=round(float(e.max()), 4),
                 damage=lvs[int(d.argmax())], damage_prob=round(float(d.max()), 4),
                 element_probs={k: float(v) for k, v in zip(els, e)}, damage_probs={k: float(v) for k, v in zip(lvs, d)})
            for p, e, d in zip(paths, pe, pd)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", nargs="+")
    ap.add_argument("--folder", default=str(HERE), help="folder with ensemble.json and the member sub-folders")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (as in the study's evaluation); default float32")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    spec, members = load_ensemble(a.folder, a.device)
    res = predict_files(spec, members, a.images, a.device, bf16=a.bf16)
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
