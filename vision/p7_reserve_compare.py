#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phases 7-8: two final models on the 604 reserve photos, paired group bootstrap. See vision/README.md.
"""Two final models on the reserve photos, paired (light work, CPU; reads saved predictions only).

    python3 p7_reserve_compare.py A_RESERVE_PREDICTIONS_CSV B_RESERVE_PREDICTIONS_CSV SPLIT_CSV OUT_JSON A_NAME B_NAME

Both csv files are the reserve_predictions.csv that the final-training scripts write (p5, p7). The difference is
B minus A in points, with a paired bootstrap over scene groups (4,000 resamples). 'new_scenes' keeps the reserve
photos whose scene has no photo in the study subset. The reserve classes are unequal, so this is a sanity check.
"""
import csv
import json
import sys

import numpy as np

a_csv, b_csv, split_csv, out, a_name, b_name = sys.argv[1:7]
B, SEED = 4000, 20261220
split = {r["image_id"]: r for r in csv.DictReader(open(split_csv))}
A = {r["image_id"]: r for r in csv.DictReader(open(a_csv))}
Bp = {r["image_id"]: r for r in csv.DictReader(open(b_csv))}
ids = sorted(A)
assert ids == sorted(Bp) and all(split[u]["role"] == "reserve" for u in ids), (len(A), len(Bp))
for u in ids:   # same labels and the same new-scene flag on both sides
    assert (A[u]["element"], A[u]["damage_level"], A[u]["new_scene"]) == (Bp[u]["element"], Bp[u]["damage_level"], Bp[u]["new_scene"]), u
groups = sorted({split[u]["group"] for u in ids})
gi = {g: i for i, g in enumerate(groups)}
g = np.array([gi[split[u]["group"]] for u in ids])
new = np.array([A[u]["new_scene"] == "1" for u in ids])


def right(P, what):
    e = np.array([P[u]["pred_element"] == P[u]["element"] for u in ids])
    d = np.array([P[u]["pred_damage"] == P[u]["damage_level"] for u in ids])
    return dict(element_acc=e, damage_acc=d, both_right=e & d)[what]


rng = np.random.default_rng(SEED)
counts = np.stack([np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups)) for _ in range(B)])
W = counts[:, g].astype(np.float64)
res = dict(note=f"Reserve photos, final model '{a_name}' against final model '{b_name}' (float32). Paired bootstrap over "
                f"scene groups, {B} resamples. Supplementary: the reserve classes are unequal, so this is a sanity check.",
           a=a_name, b=b_name, n_groups=len(groups))
for part, mask in (("all", np.ones(len(ids), bool)), ("new_scenes", new)):
    res[part] = dict(n=int(mask.sum()))
    w = W * mask
    for what in ("element_acc", "damage_acc", "both_right"):
        ra, rb = right(A, what), right(Bp, what)
        d = ((w * rb).sum(1) - (w * ra).sum(1)) / np.maximum(w.sum(1), 1e-12) * 100
        res[part][what] = dict(acc_a=round(100 * float(ra[mask].mean()), 1), acc_b=round(100 * float(rb[mask].mean()), 1),
                               diff_b_minus_a=round(100 * float(rb[mask].mean() - ra[mask].mean()), 1),
                               ci95=[round(float(np.quantile(d, .025)), 1), round(float(np.quantile(d, .975)), 1)],
                               only_a_right=int((ra & ~rb & mask).sum()), only_b_right=int((rb & ~ra & mask).sum()))
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
