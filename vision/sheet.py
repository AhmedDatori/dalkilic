# Dalkılıç capstone, final vision round, phase 1: numbered contact sheets for the human look at the photos. See vision/README.md.
"""Numbered contact sheet from a list of image ids (light work, no GPU).

    python sheet.py OUT.jpg TILE COLS TITLE id1 id2 ...      (env CV_DATA = folder holding images/ and metadata/labels.csv)
"""
import csv, os, sys
from pathlib import Path
from PIL import Image, ImageDraw

DATA = Path(os.environ["CV_DATA"])


def make(out, ids, tile=300, cols=5, title="", captions=None, paths=None):
    lab = {r["image_id"]: r for r in csv.DictReader(open(DATA / "metadata/labels.csv"))}
    rows = -(-len(ids) // cols)
    pad, head, cap = 4, 26, 28
    canvas = Image.new("RGB", (cols * (tile + pad) + pad, head + rows * (tile + cap + pad) + pad), (24, 24, 24))
    d = ImageDraw.Draw(canvas)
    d.text((pad, 6), title[:250], fill=(255, 255, 255))
    for i, u in enumerate(ids):
        x = pad + (i % cols) * (tile + pad)
        y = head + (i // cols) * (tile + cap + pad)
        p = paths[i] if paths else DATA / lab[u]["relative_path"]
        im = Image.open(p).convert("RGB")
        w0, h0 = im.size
        im.thumbnail((tile, tile), Image.LANCZOS)
        canvas.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        d.rectangle([x, y, x + 26, y + 13], fill=(0, 0, 0))
        d.text((x + 2, y + 1), str(i + 1), fill=(255, 255, 0))
        c = captions[i] if captions else (f'{u}  {lab[u]["element"]}/{lab[u]["damage_level"]}  {w0}x{h0}' if u in lab else u)
        d.text((x, y + tile + 1), c[: tile // 6], fill=(220, 220, 220))
        if len(c) > tile // 6:
            d.text((x, y + tile + 14), c[tile // 6: 2 * tile // 6], fill=(170, 170, 170))
    canvas.save(out, quality=90)


if __name__ == "__main__":
    make(sys.argv[1], sys.argv[5:], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
