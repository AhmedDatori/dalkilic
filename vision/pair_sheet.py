# Dalkılıç capstone, final vision round, phase 1: near-copy candidate pairs side by side for the duplicate review. See vision/README.md.
"""Pair sheets: candidate near-copy pairs side by side (light PIL work).
usage: python pair_sheet.py PAIRS_CSV IMAGE_ROOT OUT_PREFIX [per_sheet]"""
import csv, json, os, sys
from PIL import Image, ImageDraw

pcsv, root, prefix = sys.argv[1:4]; per = int(sys.argv[4]) if len(sys.argv) > 4 else 24
rows = [r for r in csv.DictReader(open(pcsv)) if float(r['sscd']) >= 0.5 or float(r['dinov2']) >= 0.9 or (r['dhash_bits'] and int(r['dhash_bits']) <= 30)]
paths = {}
for dp, _, fs in os.walk(root):
    for f in fs: paths[os.path.splitext(f)[0]] = os.path.join(dp, f)
T, COLS = 230, 3; CW = 2 * T + 30; CH = T + 34
index = {}
for s in range(0, len(rows), per):
    chunk = rows[s:s + per]; nrow = (len(chunk) + COLS - 1) // COLS
    board = Image.new('RGB', (COLS * CW, nrow * CH + 24), (24, 24, 24)); d = ImageDraw.Draw(board)
    name = f'{prefix}_{s // per:02d}.jpg'; d.text((6, 6), f'{os.path.basename(name)}  pairs {s + 1}-{s + len(chunk)} of {len(rows)}', fill=(255, 255, 255))
    for k, r in enumerate(chunk):
        x0, y0 = (k % COLS) * CW, 24 + (k // COLS) * CH
        for m, key in enumerate(('image_a', 'image_b')):
            im = Image.open(paths[r[key]]).convert('RGB'); w, h = im.size
            im.thumbnail((T, T)); board.paste(im, (x0 + 4 + m * (T + 4) + (T - im.size[0]) // 2, y0 + (T - im.size[1]) // 2))
            d.text((x0 + 4 + m * (T + 4), y0 + T + 2), f"{r[key][:15]} L{r['label_' + key[-1]]} {w}x{h}", fill=(220, 220, 220))
        d.rectangle((x0 + 4, y0, x0 + 34, y0 + 12), fill=(0, 0, 0))
        d.text((x0 + 6, y0), f'{s + k + 1}', fill=(255, 230, 0))
        d.text((x0 + 4, y0 + T + 16), f"sscd {float(r['sscd']):.2f} dino {float(r['dinov2']):.2f} dh {r['dhash_bits'] or '-'}", fill=(255, 200, 120))
    board.save(name, quality=88); index[os.path.basename(name)] = [(r['image_a'], r['image_b']) for r in chunk]
json.dump(index, open(prefix + '_index.json', 'w'))
print(len(rows), 'pairs on', len(index), 'sheets')
