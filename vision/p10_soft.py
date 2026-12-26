#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 10: teacher soft labels for the distilled students. See vision/README.md.
"""Phase 10: teacher soft labels for distillation, per rotation (light, CPU, numpy).

For teacher arm A and rotation r: the epoch (and LR) chosen on rotation r's validation fold (same rule as
p10_select.choose, as-is view), then the teacher's probabilities on ITS OWN training photos at that epoch (mean of the
photo and its mirror, saved by p10_train.py --save-train-probs). The student of rotation r learns from these only, so
nothing of the validation or test fold of rotation r reaches it (checked again by p10_train.py when loading).

usage: p10_soft.py RUNS_DIR ARM SPLIT_CSV OUT_DIR
"""
import csv
import glob
import json
import os
import sys

import numpy as np

runs, arm, split_csv, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
sub = {r["image_id"]: r for r in csv.DictReader(open(split_csv)) if r["role"] == "subset"}


def mf1(y, p, k):
    m = np.zeros((k, k))
    np.add.at(m, (y, p), 1)
    tp = np.diag(m)
    pr, rc = tp / np.maximum(m.sum(0), 1), tp / np.maximum(m.sum(1), 1)
    return float(np.mean(np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0)))


info = {}
for r in range(5):
    best = None
    for f in glob.glob(os.path.join(runs, f"{arm}__lr*__r{r}.json")):
        j = json.load(open(f))
        z = np.load(f[:-5] + ".npz")
        assert "tr_element" in z, f"{f}: run without --save-train-probs"
        yv = [np.array([int(sub[str(u)][k]) for u in z["rv_ids"]]) for k in ("element_index", "damage_index")]
        for e in range(z["rv_element"].shape[0]):
            s = np.mean([mf1(yv[0], z["rv_element"][e].argmax(1), 4), mf1(yv[1], z["rv_damage"][e].argmax(1), 3)])
            key = (round(s, 10), -j["backbone_lr"], -e)
            if best is None or key > best[0]:
                best = (key, f, e)
    _, f, e = best
    z = np.load(f[:-5] + ".npz")
    held = {str(u) for u in z["rv_ids"]} | {str(u) for u in z["rt_ids"]}
    ids = [str(u) for u in z["train_ids"]]
    assert not held & set(ids)
    el, dm = z["tr_element"][e].astype(np.float32), z["tr_damage"][e].astype(np.float32)
    np.savez(os.path.join(out, f"soft_r{r}.npz"), ids=np.array(ids), element=el / el.sum(1, keepdims=True),
             damage=dm / dm.sum(1, keepdims=True))
    info[r] = dict(run=os.path.basename(f), epoch=e + 1, val_score=best[0][0], n=len(ids))
    print(r, info[r])
json.dump(info, open(os.path.join(out, "teacher_choice.json"), "w"), indent=1)
