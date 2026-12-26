# Dalkılıç capstone, final vision round, phase 1: positives for the detector test (the project's earlier generated images). See vision/README.md.
"""Positives for testing the AI-image detector: full-size generated images from the project's own
synthetic sets, put through the same step as the clean real dataset (long side at most 1280 px,
LANCZOS, WebP quality 80; quality inferred from the dataset files). Light work (PIL only).
usage: python p1_make_positives.py SYNTH_FP_CSV SEARCH_ROOT ZIP_DIR OUT_DIR [N]"""
import csv, glob, io, os, random, sys, zipfile
from collections import defaultdict
from PIL import Image

fp, root, zdir, out = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 400
rows = [r for r in csv.DictReader(open(fp)) if not r['error'] and max(int(r['width']), int(r['height'])) == 1536]
by = defaultdict(list)
for r in rows:
    k = r['key']
    src = k.split('::')[0] if '::' in k else 'AI_Generated'
    name = os.path.basename(k).lower()
    by[(src, name.split('_')[0], name.split('_')[1] if '_' in name else '?')].append(r)
rng = random.Random(20261218)
per = max(1, N // len(by))
pick = []
for key in sorted(by):
    g = sorted(by[key], key=lambda r: r['key']); rng.shuffle(g); pick += [(key, r) for r in g[:per]]
os.makedirs(os.path.join(out, 'img'), exist_ok=True)
loose = {os.path.basename(p): p for p in glob.glob(os.path.join(root, '**', 'AI_Generated', '*.png'), recursive=True)}
zips = {}
with open(os.path.join(out, 'positives.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['pos_id', 'key', 'source', 'element', 'level', 'orig_w', 'orig_h', 'w', 'h', 'bytes'])
    for i, (key, r) in enumerate(pick):
        k = r['key']
        if '::' in k:
            z, inner = k.split('::')
            zf = zips.setdefault(z, zipfile.ZipFile(os.path.join(zdir, z)))
            im = Image.open(io.BytesIO(zf.read(inner)))
        else:
            im = Image.open(loose[os.path.basename(k)])
        im = im.convert('RGB'); ow, oh = im.size
        s = 1280 / max(ow, oh)
        if s < 1: im = im.resize((round(ow * s), round(oh * s)), Image.LANCZOS)
        pid = f'gen_{i:04d}'; p = os.path.join(out, 'img', pid + '.webp')
        im.save(p, 'WEBP', quality=80)
        w.writerow([pid, k, key[0], key[1], key[2], ow, oh, im.size[0], im.size[1], os.path.getsize(p)])
print('positives', len(pick), 'groups', len(by), {k: len(v) for k, v in sorted(by.items())})
