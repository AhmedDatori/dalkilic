#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 10: paired bootstrap by scene group on the checkpoint test predictions. See vision/README.md.
"""Phase 10: paired bootstrap by scene group on the test predictions of a checkpoint (pooled over the five test folds).
usage: p10_boot.py SPLIT_CSV OUT_JSON PRED_CSV[,PRED_CSV2] "A:B" ["A:B" ...]   (difference = A - B, macro F1 points)"""
import csv, json, sys, zlib
import numpy as np
split, out, preds, pairs = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4:]
grp = {r["image_id"]: r["group"] for r in csv.DictReader(open(split)) if r["role"] == "subset"}
P = {}
for f in preds:
    for r in csv.DictReader(open(f)):
        tag = r["system"] if r["system"] != "STRICT" else "STRICT@" + f.rsplit("/", 1)[-1]
        P.setdefault(tag, {})[r["image_id"]] = tuple(int(r[k]) for k in ("el_true", "el_pred", "dm_true", "dm_pred"))
ids = sorted(grp); G = sorted(set(grp.values())); gi = {g: i for i, g in enumerate(G)}
gidx = np.array([gi[grp[u]] for u in ids])

def arr(s):
    return np.array([P[s][u] for u in ids])

def mf1(y, p, k, w):
    m = np.zeros((k, k)); np.add.at(m, (y, p), w)
    tp = np.diag(m); pr = tp / np.maximum(m.sum(0), 1e-9); rc = tp / np.maximum(m.sum(1), 1e-9)
    return float(np.mean(np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0)))

rng = np.random.default_rng(20261221); B = 2000
W = np.stack([np.bincount(rng.integers(0, len(G), len(G)), minlength=len(G))[gidx] for _ in range(B)])
res = {}
for pair in pairs:
    a, b = pair.split(":"); A, Bb = arr(a), arr(b); r = {}
    for h, (cy, cp, k) in {"element": (0, 1, 4), "damage": (2, 3, 3)}.items():
        d0 = 100 * (mf1(A[:, cy], A[:, cp], k, np.ones(len(ids))) - mf1(Bb[:, cy], Bb[:, cp], k, np.ones(len(ids))))
        ds = np.array([100 * (mf1(A[:, cy], A[:, cp], k, w) - mf1(Bb[:, cy], Bb[:, cp], k, w)) for w in W])
        r[h] = dict(diff=round(d0, 2), ci95=[round(float(np.percentile(ds, 2.5)), 2), round(float(np.percentile(ds, 97.5)), 2)],
                    p_le_0=round(float((ds <= 0).mean()), 4))
    res[pair] = r
    print(f"{pair:60s} element {r['element']['diff']:+5.2f} [{r['element']['ci95'][0]:+.2f}, {r['element']['ci95'][1]:+.2f}]"
          f"  damage {r['damage']['diff']:+5.2f} [{r['damage']['ci95'][0]:+.2f}, {r['damage']['ci95'][1]:+.2f}]")
json.dump(dict(groups=len(G), resamples=B, pairs=res), open(out, "w"), indent=1)
