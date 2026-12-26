# Dalkılıç capstone, final vision round, phase 1: candidate near-copy pairs from the copy-detection features. See vision/README.md.
"""Candidate near-copy pairs among the real photos (light numpy work on features made on Colab).
score = max over views (full, mirror, 4 corner crops) of photo A against the full view of photo B, both ways.
usage: python p1_pairs.py GPU_DIR IMAGE_TABLE NEAR_DHASH_CSV OUT_CSV"""
import csv, sys
import numpy as np

gdir, table, dcsv, out = sys.argv[1:5]
def load(name):
    z = np.load(f'{gdir}/{name}.npz'); f = z['feats'].astype(np.float32)
    f /= np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8
    return list(z['ids']), f
ids, ss = load('real_sscd'); ids2, dv = load('real_dinov2'); assert ids == ids2
n = len(ids)
def maxsim(f):
    full = f[:, 0]                                   # (n, d)
    s = np.einsum('nvd,md->nvm', f, full).max(1)     # any view of row photo vs full of column photo
    s = np.maximum(s, s.T); np.fill_diagonal(s, -1); return s
S, D = maxsim(ss), maxsim(dv)
dh = {}
for r in csv.DictReader(open(dcsv)):
    a, b = sorted((r['image_a'], r['image_b'])); v = int(r['bits_different_of_256'])
    dh[(a, b)] = min(v, dh.get((a, b), 999))
tab = {r['image_id']: r for r in csv.DictReader(open(table))}
iu = np.triu_indices(n, 1)
keep = (S[iu] >= 0.5) | (D[iu] >= 0.85)
pairs = set()
for i, j in zip(iu[0][keep], iu[1][keep]): pairs.add(tuple(sorted((ids[i], ids[j]))))
pairs |= set(dh)
idx = {k: i for i, k in enumerate(ids)}
rows = []
for a, b in pairs:
    i, j = idx[a], idx[b]
    rows.append(dict(image_a=a, image_b=b, sscd=round(float(S[i, j]), 4), dinov2=round(float(D[i, j]), 4), dhash_bits=dh.get((a, b), ''),
                     label_a=tab[a]['label_id'], label_b=tab[b]['label_id'], source_a=tab[a]['source'], source_b=tab[b]['source'],
                     px_a=int(tab[a]['width']) * int(tab[a]['height']), px_b=int(tab[b]['width']) * int(tab[b]['height'])))
rows.sort(key=lambda r: -max(r['sscd'], r['dinov2'] - 0.3))
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
s = np.array([r['sscd'] for r in rows]); d = np.array([r['dinov2'] for r in rows])
print('pairs', len(rows), 'sscd>=.75', (s >= .75).sum(), '>=.6', (s >= .6).sum(), '>=.5', (s >= .5).sum(), '| dinov2>=.95', (d >= .95).sum(), '>=.9', (d >= .9).sum())
