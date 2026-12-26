# Dalkılıç capstone, final vision round, phase 2: similar-photo pairs, used only to keep related photos in one fold. See vision/README.md.
"""Phase 2a: find photos that look like the same crack, wall or scene (runs on a Colab CPU runtime).

Turns every photo into a DINOv2 feature vector and lists the most similar pairs. The pairs are used
only to keep related photos in the same fold; no label is read here. Also writes pair sheets at
several similarity levels, so the cut-off can be chosen by eye.

    python p2_embed.py            -> /content/exp/02_splits/
"""
import csv
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, ImageDraw

DATA = Path("/content/data/clean_real_dataset_20261218_v1")
OUT = Path("/content/exp/02_splits")
MODEL = "vit_small_patch14_reg4_dinov2.lvd142m"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load(rel, size=224):
    im = Image.open(DATA / rel).convert("RGB").resize((size, size), Image.BICUBIC)
    x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pair_sheets").mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(DATA / "metadata/labels.csv")))
    torch.set_num_threads(torch.get_num_threads())
    model = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=224).eval()
    feats = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = torch.stack([load(r["relative_path"]) for r in rows[start:start + 32]])
            feats.append(torch.nn.functional.normalize(model(batch), dim=1).numpy())
            if start % 320 == 0:
                print(start, flush=True)
    E = np.concatenate(feats).astype(np.float32)
    np.save(OUT / "embed_dinov2s.npy", E)
    json.dump([r["image_id"] for r in rows], open(OUT / "embed_ids.json", "w"))

    S = E @ E.T
    np.fill_diagonal(S, -1)
    pairs = [(rows[a]["image_id"], rows[b]["image_id"], round(float(S[a, b]), 4)) for a, b in zip(*np.where(S >= 0.55)) if a < b]
    pairs.sort(key=lambda p: -p[2])
    with open(OUT / "similar_pairs.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image_a", "image_b", "cosine")] + pairs)
    print("pairs >= 0.55:", len(pairs), {t: sum(p[2] >= t for p in pairs) for t in (0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6)})

    # pair sheets: 18 pairs per band, spread evenly through the band
    rel = {r["image_id"]: r for r in rows}
    bands = [(0.92, 1.01), (0.86, 0.92), (0.82, 0.86), (0.78, 0.82), (0.74, 0.78), (0.70, 0.74), (0.66, 0.70), (0.62, 0.66), (0.58, 0.62)]
    index = {}
    for lo, hi in bands:
        inside = [p for p in pairs if lo <= p[2] < hi]
        if not inside:
            continue
        pick = [inside[i] for i in np.linspace(0, len(inside) - 1, min(18, len(inside))).astype(int)]
        tile, cols = 200, 3
        nrow = -(-len(pick) // cols)
        canvas = Image.new("RGB", (cols * (2 * tile + 14) + 6, 24 + nrow * (tile + 22)), (24, 24, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 5), f"similarity {lo:.2f} to {hi:.2f}: {len(inside)} pairs in the dataset, {len(pick)} shown", fill=(255, 255, 255))
        for i, (a, b, s) in enumerate(pick):
            x = 6 + (i % cols) * (2 * tile + 14)
            y = 24 + (i // cols) * (tile + 22)
            for k, uid in enumerate((a, b)):
                im = Image.open(DATA / rel[uid]["relative_path"]).convert("RGB")
                im.thumbnail((tile, tile), Image.LANCZOS)
                canvas.paste(im, (x + k * tile + (tile - im.width) // 2, y + (tile - im.height) // 2))
            same = "same source" if rel[a]["source"] == rel[b]["source"] else "DIFFERENT source"
            draw.text((x, y + tile + 2), f"{i + 1}. {s:.3f} {same} {rel[a]['source'][:16]}", fill=(255, 255, 0))
        name = f"pairs_{lo:.2f}_{hi:.2f}.jpg"
        canvas.save(OUT / "pair_sheets" / name, quality=88)
        index[name] = pick
    json.dump(index, open(OUT / "pair_sheets" / "index.json", "w"))


if __name__ == "__main__":
    main()
