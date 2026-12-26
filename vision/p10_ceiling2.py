#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 10: ceiling estimate redone with the best system's out-of-fold probabilities. See vision/README.md.
"""Phase 10, end: estimate B of p10_ceiling.py (confident learning) again, with the out-of-fold probabilities of the
best system of this phase instead of the study's DINOv3-S models.

Each of the 1,704 study photos is predicted by the system of the rotation in which it was a test photo: the
3-network ensemble r4so_res + r4so_syn + pecl_ft, each member with its LR, epoch and view chosen on that rotation's
validation fold (no offsets). This is analysis after checkpoint 1, not a choice: nothing is trained or selected on it.
A stronger model separates label noise from model error better, so this estimate is more trustworthy than the first
one, but it still under-counts noise the networks learnt from the labels themselves.

usage: python3 p10_ceiling2.py RUNS_DIR SPLIT_CSV OUT_JSON
"""
import json
import sys

import numpy as np

import p10_select as S

runs, split, out = sys.argv[1:4]
lab = S.load_labels(split)
arms = [S.load_train_arm([runs], a) for a in ("r4so_res", "r4so_syn", "pecl_ft")]
P = {"element": {}, "damage": {}}
for r in range(5):
    c = S.combine([S.choose(A, r, lab) for A in arms], lab, False)["c"]
    for h, _ in S.HEADS:
        for u, p in zip(c["rt_ids"], c["rt"][h]):
            P[h][u] = p
ids = sorted(lab)
assert all(len(P[h]) == 1704 for h in P)
res = {}
for hi, (h, k) in enumerate(S.HEADS):
    y = np.array([lab[u][hi] for u in ids])
    X = np.array([P[h][u] for u in ids])
    t = np.array([X[y == j, j].mean() for j in range(k)])
    C = np.zeros((k, k))
    for i in range(len(y)):
        ok = np.where(X[i] >= t)[0]
        if len(ok):
            C[y[i], ok[np.argmax(X[i, ok])]] += 1
    cnt = np.bincount(y, minlength=k)
    Q = C / np.maximum(C.sum(1, keepdims=True), 1) * cnt[:, None]
    tp = np.diag(Q)
    prec, rec = tp / Q.sum(0), tp / Q.sum(1)
    f1 = 2 * prec * rec / (prec + rec)
    oof = S.scores(y, X.argmax(1), k)
    res[h] = dict(thresholds=t.round(4).tolist(), confident_joint=C.astype(int).tolist(), calibrated_joint=Q.round(1).tolist(),
                  est_label_error_share=round(1 - float(tp.sum() / Q.sum()), 4), ceiling_accuracy=round(float(tp.sum() / Q.sum()), 4),
                  ceiling_macro_f1=round(float(f1.mean()), 4), ceiling_f1_per_class=f1.round(4).tolist(),
                  oof_model_macro_f1=round(oof["macro_f1"], 4), oof_model_acc=round(oof["acc"], 4))
    print(h, json.dumps({kk: v for kk, v in res[h].items() if kk.startswith(("ceiling", "est", "oof"))}))
json.dump(dict(system="r4so_res + r4so_syn + pecl_ft, out-of-fold (test-fold) probabilities", B_confident_learning=res),
          open(out, "w"), indent=1)
