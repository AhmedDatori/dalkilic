# Dalkılıç capstone, final vision round, phase 1: fingerprints of the project's earlier generated images. See vision/README.md.
"""Phase 1c: fingerprints of the project's own AI-generated images, to prove none of them is in the real set.

Light work (no neural network), so it needs no GPU. Reads every image in the given folders and zip archives,
records a file hash, a pixel hash and two picture fingerprints (normal and mirrored), and writes a small copy
(longest side 448 px) for the feature comparison on Colab.

    python p1_synth_fp.py OUT_DIR SRC [SRC ...]        SRC = folder or .zip
"""
import csv
import hashlib
import io
import os
import sys
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def dhash(gray, size=16):
    small = np.asarray(gray.resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    return np.packbits((small[:, 1:] > small[:, :-1]).reshape(-1)).tobytes().hex()


def one(job):
    key, src, member, out = job
    try:
        if member is None:
            raw = Path(src).read_bytes()
        else:
            with zipfile.ZipFile(src) as z:
                raw = z.read(member)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.load()
    except Exception as ex:
        return dict(key=key, error=f"{type(ex).__name__}: {ex}"[:150])
    gray = im.convert("L")
    small = im.copy()
    small.thumbnail((448, 448), Image.LANCZOS)
    small.save(out, quality=92)
    return dict(key=key, error="", sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                pixel_md5=hashlib.md5(np.asarray(im).tobytes()).hexdigest(), width=im.width, height=im.height,
                dhash=dhash(gray), dhash_mirror=dhash(gray.transpose(Image.FLIP_LEFT_RIGHT)), thumb=os.path.basename(out))


def main():
    out = Path(sys.argv[1])
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    jobs = []
    for src in sys.argv[2:]:
        p = Path(src)
        if p.suffix.lower() == ".zip":
            try:
                names = [n for n in zipfile.ZipFile(p).namelist() if n.lower().endswith(EXT) and "__MACOSX" not in n]
            except zipfile.BadZipFile:
                print("bad zip", p, flush=True)
                continue
            info = {i.filename: i for i in zipfile.ZipFile(p).infolist()}
            for n in names:
                jobs.append((f"{p.name}::{n}", str(p), n, (info[n].CRC, info[n].file_size)))
        else:
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in EXT:
                    raw = f.read_bytes()
                    jobs.append((str(f.relative_to(p.parent)), str(f), None, (zlib.crc32(raw), len(raw))))
    # the same file often sits in several archives: fingerprint each distinct file once, list the other places as aliases
    seen_path = out / "content_seen.csv"
    seen = {}
    if seen_path.exists():
        seen = {(int(r["crc"]), int(r["size"])): r["key"] for r in csv.DictReader(open(seen_path))}
    unique, aliases = [], []
    for k, s_, m, cs in jobs:
        if cs in seen:
            aliases.append((k, seen[cs]))
        else:
            seen[cs] = k
            unique.append((k, s_, m))
    with open(seen_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crc", "size", "key"])
        w.writerows([(c, z, k) for (c, z), k in seen.items()])
    with open(out / "aliases.csv", "a", newline="") as f:
        csv.writer(f).writerows(aliases)
    print("distinct files:", len(unique), "copies elsewhere:", len(aliases), flush=True)
    done = set()
    table = out / "synth_fp.csv"
    if table.exists():
        done = {r["key"] for r in csv.DictReader(open(table))}
    jobs = [(k, s_, m, str(out / "thumbs" / f"s{hashlib.md5(k.encode()).hexdigest()[:16]}.jpg")) for k, s_, m in unique if k not in done]
    print("to do:", len(jobs), "already:", len(done), flush=True)
    cols = ["key", "error", "sha256", "bytes", "pixel_md5", "width", "height", "dhash", "dhash_mirror", "thumb"]
    new = not table.exists()
    with open(table, "a", newline="") as f, ProcessPoolExecutor(int(os.environ.get("CV_WORKERS", "3"))) as pool:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        for i, r in enumerate(pool.map(one, jobs, chunksize=8)):
            w.writerow(r)
            if i % 500 == 0:
                print(i, flush=True)
                f.flush()


if __name__ == "__main__":
    main()
