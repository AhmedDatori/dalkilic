# Dalkılıç capstone, final vision round, synthetic-image job: extract the 1,704 study photos and make JPEG reference copies. See vision/README.md.
"""Step 1: extract ONLY the 1,704 study photos (split.csv role == 'subset') and make JPEG reference copies.

Usage: python prepare.py   (paths are fixed: data/synth_v1/dl/{split.csv,images.tar} -> data/synth_v1/real, refs)
"""
import csv, tarfile, sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2] / "data" / "synth_v1"
DL = ROOT / "dl"

def main():
    rows = [r for r in csv.DictReader(open(DL / "split.csv")) if r["role"] == "subset" and not r["exclusion_reason"]]
    assert len(rows) == 1704, len(rows)
    want = {r["relative_path"]: r for r in rows}
    real = ROOT / "real"
    got = 0
    with tarfile.open(DL / "images.tar") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in want and m.isfile():
                dst = real / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as f:
                    dst.write_bytes(f.read())
                got += 1
    assert got == 1704, f"extracted {got}"
    refs = ROOT / "refs"; refs.mkdir(exist_ok=True)
    for r in rows:
        src = real / r["relative_path"]
        im = Image.open(src).convert("RGB")
        im.thumbnail((1024, 1024), Image.LANCZOS)
        im.save(refs / f"{r['image_id']}.jpg", quality=90)
    # study list for the rest of the pipeline
    with open(ROOT / "study.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("extracted", got, "refs", len(list(refs.glob('*.jpg'))))

if __name__ == "__main__":
    main()
