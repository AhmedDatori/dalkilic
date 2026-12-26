#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 10: estimates of the highest score these labels allow (first estimate). See vision/README.md.
"""Phase 10, stage 0: what could a perfect model score on these labels? (light, CPU, numpy only; no training)

The test labels come from one person per photo. If a share of them is wrong, even a model that always gives the true
class is scored against the wrong label on that share. Three estimates of that ceiling:

A. Copies. 30 photos were in the collected set more than once (40 copies set aside in the audit) and their copies were
   labelled independently. If one labelling is right with probability q and a wrong label falls on the other classes
   evenly, two labellings agree with probability a = q^2 + (1-q)^2/(K-1). Solving for q gives the expected accuracy
   (and, for balanced classes and even noise, the macro F1) of a perfect model. 95% interval: bootstrap over the 30
   photos (10,000 resamples).
B. Confident learning (Northcutt, Jiang & Chuang 2021). Out-of-fold probabilities for all 1,704 study photos (each
   photo predicted by the models of the rotation in which it was a test photo: the study's real-photo model of phase 7
   and the real + synthetic model of phase 8, LR and epoch chosen on validation, averaged). Per-class thresholds and the
   calibrated confident joint give an estimate of how many photos labelled i are truly j. A perfect model predicts j;
   its macro F1 against the labels follows from that table. The models learnt from the same labels, so this tends to
   under-count the noise (an upper estimate of the ceiling).
C. The networks' shared answer (from phase 9): if every photo on which the 4 best study networks agree against the label
   were mislabelled, today's model would score as computed in p9_diagnose.py. An upper bound, not an estimate.

usage: python3 p10_ceiling.py SPLIT_CSV DUP_SETS_CSV P7_RUNS P8_RUNS OUT_JSON
"""
import csv
import glob
import json
import os
import sys

import numpy as np

split_csv, dup_csv, p7_runs, p8_runs, out_json = sys.argv[1:6]
EL, DM = ["Wall", "Beam", "Slab", "Column"], ["Low", "Medium", "High"]
rng = np.random.default_rng(20261221)
rows = {r["image_id"]: r for r in csv.DictReader(open(split_csv))}
res = {}


def macro_f1(m):
    m = np.asarray(m, float)
    tp = np.diag(m)
    prec = tp / np.maximum(m.sum(0), 1e-12)
    rec = tp / np.maximum(m.sum(1), 1e-12)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float(f1.mean()), f1


def q_from_agreement(a, k):
    # a = q^2 + (1-q)^2/(k-1)  ->  k q^2 - 2 q + (1 - a(k-1)) = 0 (k-1 factored), larger root
    A, B, C = k / (k - 1), -2 / (k - 1), 1 / (k - 1) - a
    disc = B * B - 4 * A * C
    return float((-B + np.sqrt(max(disc, 0))) / (2 * A))


# ---------------------------------------------------------------- A. copies
sets = {}
for r in csv.DictReader(open(dup_csv)):
    sets.setdefault(r["kept"], {r["kept"]}).add(r["set_aside"])
lab = {u: (int(r["element_index"]), int(r["damage_index"])) for u, r in rows.items()}
per_set = []
for kept, members in sets.items():
    ls = [lab[u] for u in sorted(members)]
    pairs = [(i, j) for i in range(len(ls)) for j in range(i + 1, len(ls))]
    per_set.append(dict(kept=kept, n=len(ls), roles=[rows[u]["role"] for u in sorted(members)],
                        el_agree=[ls[i][0] == ls[j][0] for i, j in pairs], dm_agree=[ls[i][1] == ls[j][1] for i, j in pairs],
                        both_agree=[ls[i] == ls[j] for i, j in pairs]))
A = dict(n_photos=len(per_set), n_copies=sum(s["n"] for s in per_set), n_pairs=sum(len(s["el_agree"]) for s in per_set))
for key, k in (("el", 4), ("dm", 3), ("both", 12)):
    def stat(idx):
        ag = [x for i in idx for x in per_set[i][f"{key}_agree"]]
        return float(np.mean(ag))
    a = stat(range(len(per_set)))
    boots = []
    for _ in range(10000):
        idx = rng.integers(0, len(per_set), len(per_set))
        boots.append(stat(idx))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    A[key] = dict(pair_agreement=round(a, 4), agreement_95=[round(lo, 4), round(hi, 4)],
                  ceiling_q=round(q_from_agreement(a, k), 4),
                  ceiling_q_95=[round(q_from_agreement(lo, k), 4), round(q_from_agreement(hi, k), 4)])
A["photos_with_any_conflict"] = sum(not all(s["both_agree"]) for s in per_set)
A["photos_with_element_conflict"] = sum(not all(s["el_agree"]) for s in per_set)
A["photos_with_damage_conflict"] = sum(not all(s["dm_agree"]) for s in per_set)
A["kept_copy_in_study"] = sum(s["roles"].count("subset") for s in per_set)
res["A_copies"] = A

# ---------------------------------------------------------------- B. confident learning on out-of-fold probabilities


def chosen_test_probs(folder, arm):
    """Per rotation: LR and epoch with the best real-validation score; return {image_id: (p_el, p_dm)} of the test photos."""
    out = {}
    for r in range(5):
        best = None
        for f in glob.glob(os.path.join(folder, f"{arm}__lr*__r{r}.json")):
            j = json.load(open(f))
            for h in j["history"]:
                s = h["rv_score"]
                key = (s, -j["backbone_lr"], -h["epoch"])
                if best is None or key > best[0]:
                    best = (key, f[:-5] + ".npz", h["epoch"])
        z = np.load(best[1])
        e = best[2] - 1
        for i, u in enumerate(z["rt_ids"]):
            out[str(u)] = (z["rt_element"][e, i].astype(float), z["rt_damage"][e, i].astype(float))
    return out


p7 = chosen_test_probs(p7_runs, "real")
p8 = chosen_test_probs(p8_runs, "mix")
study = [u for u, r in rows.items() if r["role"] == "subset"]
assert len(p7) == len(p8) == len(study) == 1704
B_ = {}
for hi, (head, names) in enumerate((("element", EL), ("damage", DM))):
    k = len(names)
    y = np.array([lab[u][hi] for u in study])
    P = np.array([(p7[u][hi] + p8[u][hi]) / 2 for u in study])
    t = np.array([P[y == j, j].mean() for j in range(k)])          # per-class thresholds
    C = np.zeros((k, k))
    for i in range(len(y)):
        ok = np.where(P[i] >= t)[0]
        if len(ok):
            C[y[i], ok[np.argmax(P[i, ok])]] += 1
    # calibrate: each row sums to the number of photos with that label
    cnt = np.bincount(y, minlength=k)
    Q = C / np.maximum(C.sum(1, keepdims=True), 1) * cnt[:, None]          # Q[i, j]: labelled i, truly j
    # a perfect model answers j: confusion with the label as reference = Q (rows label, columns answer)
    f1, per = macro_f1(Q)
    acc = float(np.trace(Q) / Q.sum())
    B_[head] = dict(thresholds=t.round(4).tolist(), confident_joint=C.astype(int).tolist(),
                    calibrated_joint=Q.round(1).tolist(), est_label_error_share=round(1 - acc, 4),
                    ceiling_accuracy=round(acc, 4), ceiling_macro_f1=round(f1, 4), ceiling_f1_per_class=per.round(4).tolist(),
                    oof_model_macro_f1=round(macro_f1(np.bincount(y * k + P.argmax(1), minlength=k * k).reshape(k, k))[0], 4))
res["B_confident_learning"] = B_
res["C_shared_answer_upper_bound"] = dict(note="from p9_diagnose.py (phase 9): accuracy if every shared wrong answer of "
                                          "the 4 best networks were a label error", element_accuracy=0.819, damage_accuracy=0.734)
json.dump(res, open(out_json, "w"), indent=1)
print(json.dumps({k: (v if k != "B_confident_learning" else {h: {kk: vv for kk, vv in d.items() if kk.startswith(("ceiling", "est", "oof"))} for h, d in v.items()}) for k, v in res.items()}, indent=1))
