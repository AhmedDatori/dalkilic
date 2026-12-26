# Dalkılıç capstone, final vision round, synthetic-image job: helper the image workers call to save and check an image. See vision/README.md.
"""Tiny helper for the image workers (no network, read-only except --copy into the batch's out/ folder).

  python worker_helper.py size FILE           -> prints "WIDTH HEIGHT FORMAT"
  python worker_helper.py newest DIR MINUTES  -> prints the newest .png/.webp/.jpg under DIR changed in the last MINUTES
"""
import sys, time
from pathlib import Path
from PIL import Image

cmd = sys.argv[1]
if cmd == "size":
    im = Image.open(sys.argv[2]); print(im.width, im.height, im.format)
elif cmd == "newest":
    d, mins = Path(sys.argv[2]), float(sys.argv[3])
    cut = time.time() - mins * 60
    files = [p for p in d.rglob("*") if p.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg") and p.stat().st_mtime >= cut]
    files.sort(key=lambda p: p.stat().st_mtime)
    print(files[-1] if files else "NONE")
