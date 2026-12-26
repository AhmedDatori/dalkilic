# Dalkılıç capstone, final vision round, phase 6: 448 px against 224 px, validation-only choices and paired group bootstrap. See vision/README.md.
"""Phase 6: 448 px against 224 px for DINOv3-S, both heads (light work, CPU; reads saved predictions only).

The 448 runs are the study's cross-validation with only the picture size changed (input 448, photo cache 768). LR and
epoch are chosen per rotation on the validation fold only (mean of element and damage macro F1), then the test fold is
read once at that choice, as in p4_analyze.py. The 224 side is the study's own selected predictions.

Rule fixed before any 448 number existed: a difference counts as "clear" only if the 95% bootstrap interval (fold
groups resampled, 4,000 times) excludes zero AND at least 4 of the 5 folds agree with its sign; otherwise
"no measurable difference".

usage: python p6_compare.py RUNS448_DIR PREDICTIONS_SELECTED_224_CSV SPLIT_CSV OUT_DIR [SPEED_JSON]
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

runs_dir, pred224, split_csv, out = sys.argv[1:5]
speed_json = sys.argv[5] if len(sys.argv) > 5 else None
os.makedirs(out, exist_ok=True)
EL, DM = ["Wall", "Beam", "Slab", "Column"], ["Low", "Medium", "High"]
MODEL, REGIME = "dinov3_s", "C fine-tune, both heads"
B, SEED = 4000, 20261219
sub = {r["image_id"]: r for r in csv.DictReader(open(split_csv)) if r["role"] == "subset"}

# ---------------------------------------------------------------- 448: choose per rotation on validation only
runs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(runs_dir, "*.json"))):
    if f.endswith(".failed.json"):
        continue
    j = json.load(open(f))
    assert j["model"] == MODEL and j["heads"] == "both" and j.get("input_size") == 448, f
    runs[j["rotation"]].append((j, f[:-5] + ".npz"))
assert sorted(runs) == [0, 1, 2, 3, 4] and all(len(v) == 2 for v in runs.values()), {k: len(v) for k, v in runs.items()}
P448, choices = {}, []
for rot in range(5):
    best = max(((h["val_score"], j["backbone_lr"], h["epoch"], j, npz) for j, npz in runs[rot] for h in j["history"]),
               key=lambda t: t[0])
    vs, lr, ep, j, npz = best
    z = np.load(npz)
    choices.append(dict(rotation=rot, lr=lr, epoch=ep, val_score=round(vs, 4)))
    el = z["test_element"][ep - 1].astype(np.float32).argmax(1)
    dm = z["test_damage"][ep - 1].astype(np.float32).argmax(1)
    for k, u in enumerate(z["test_ids"]):
        u = str(u)
        P448[u] = dict(rot=rot, el=EL[el[k]], dm=DM[dm[k]])

# mean validation curve per LR over the five rotations -> setting for the final 448 model (same rule as the 224 final)
curves = {}
for lr in sorted({j["backbone_lr"] for v in runs.values() for j, _ in v}):
    H = np.array([[h["val_score"] for h in j["history"]] for rot in range(5) for j, _ in runs[rot] if j["backbone_lr"] == lr])
    curves[f"{lr:g}"] = [round(float(v) * 100, 2) for v in H.mean(0)]
final_lr, final_ep = max(((float(lr), e + 1) for lr, c in curves.items() for e in range(len(c))),
                         key=lambda t: curves[f"{t[0]:g}"][t[1] - 1])

# ---------------------------------------------------------------- 224: the study's selected predictions
P224 = {}
for r in csv.DictReader(open(pred224)):
    if r["model"] == MODEL and r["regime"] == REGIME:
        P224[r["image_id"]] = r
ids = sorted(P224)
assert sorted(P448) == ids == sorted(sub), (len(P448), len(ids))
for u in ids:   # same test fold, group and labels on both sides
    assert int(P224[u]["test_rotation"]) == P448[u]["rot"], u
    assert (P224[u]["element_true"], P224[u]["damage_true"]) == (sub[u]["element"], sub[u]["damage_level"]), u
    assert P224[u]["group"] == sub[u]["group"], u
N = len(ids)
rot = np.array([P448[u]["rot"] for u in ids])
groups = sorted({sub[u]["group"] for u in ids})
gi = {x: i for i, x in enumerate(groups)}
g = np.array([gi[sub[u]["group"]] for u in ids])
et = np.array([EL.index(sub[u]["element"]) for u in ids])
dt = np.array([DM.index(sub[u]["damage_level"]) for u in ids])
pred = {
    "224": (np.array([EL.index(P224[u]["element_pred"]) for u in ids]), np.array([DM.index(P224[u]["damage_pred"]) for u in ids])),
    "448": (np.array([EL.index(P448[u]["el"]) for u in ids]), np.array([DM.index(P448[u]["dm"]) for u in ids])),
}


def f1_per_class(y, p, k, w):
    out = []
    for c in range(k):
        tp = (w * ((y == c) & (p == c))).sum(-1)
        fp = (w * ((y != c) & (p == c))).sum(-1)
        fn = (w * ((y == c) & (p != c))).sum(-1)
        out.append(2 * tp / np.maximum(2 * tp + fp + fn, 1e-12))
    return out


def measures(ep, dp, w):
    fe, fd = f1_per_class(et, ep, 4, w), f1_per_class(dt, dp, 3, w)
    hi = dt == 2
    return dict(el=100 * np.mean(fe, 0), dm=100 * np.mean(fd, 0),
                both=100 * (w * ((et == ep) & (dt == dp))).sum(-1) / w.sum(-1),
                high=100 * (w * (hi & (dp == 2))).sum(-1) / np.maximum((w * hi).sum(-1), 1e-12),
                f1_low=100 * fd[0], f1_medium=100 * fd[1], f1_high=100 * fd[2])


NAMES = dict(el="element macro F1", dm="damage macro F1", both="both labels right (%)", high="High recall (%)",
             f1_low="F1 Low", f1_medium="F1 Medium", f1_high="F1 High")
rng = np.random.default_rng(SEED)
counts = np.stack([np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups)) for _ in range(B)])
W_BOOT = counts[:, g].astype(np.float32)
W_FOLD = np.stack([rot == r for r in range(5)]).astype(np.float32)
W_ALL = np.ones((1, N), np.float32)
S = {k: dict(fold=measures(*v, W_FOLD), pooled=measures(*v, W_ALL), boot=measures(*v, W_BOOT)) for k, v in pred.items()}

table = {}
for m in NAMES:
    a, b = S["448"], S["224"]
    d = a["boot"][m] - b["boot"][m]
    fd = a["fold"][m] - b["fold"][m]
    diff = float(a["pooled"][m][0] - b["pooled"][m][0])
    lo, hi_ = float(np.quantile(d, .025)), float(np.quantile(d, .975))
    ahead, behind = int((fd > 0).sum()), int((fd < 0).sum())
    clear = (lo > 0 or hi_ < 0) and (ahead >= 4 if diff > 0 else behind >= 4)
    table[m] = dict(
        name=NAMES[m],
        per_fold_224=[round(float(v), 2) for v in b["fold"][m]], per_fold_448=[round(float(v), 2) for v in a["fold"][m]],
        mean_sd_224=[round(float(b["fold"][m].mean()), 2), round(float(b["fold"][m].std(ddof=1)), 2)],
        mean_sd_448=[round(float(a["fold"][m].mean()), 2), round(float(a["fold"][m].std(ddof=1)), 2)],
        pooled_224=round(float(b["pooled"][m][0]), 2), pooled_448=round(float(a["pooled"][m][0]), 2),
        diff_448_minus_224_pooled=round(diff, 2), ci95=[round(lo, 2), round(hi_, 2)],
        fold_diffs=[round(float(v), 2) for v in fd], folds_448_ahead=ahead, folds_448_behind=behind,
        verdict=("clear: 448 better" if diff > 0 else "clear: 224 better") if clear else "no measurable difference")

# ---------------------------------------------------------------- speed and time
t448 = [j["train_seconds"] for v in runs.values() for j, _ in v]
ips448 = [j["images_per_s_bs64_bf16"] for v in runs.values() for j, _ in v]
speed = dict(train_seconds_per_run_448=dict(mean=round(float(np.mean(t448)), 1), min=min(t448), max=max(t448), n=len(t448)),
             images_per_s_in_run_448=dict(mean=round(float(np.mean(ips448)), 1)),
             note="in-run numbers were measured with two runs sharing the GPU, as in the study")
if speed_json and os.path.exists(speed_json):
    speed["benchmark_idle_gpu"] = json.load(open(speed_json))

with open(os.path.join(out, "predictions_selected_448.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["model", "regime", "input_size", "image_id", "source", "accepted_by", "group", "test_rotation",
                "element_true", "element_pred", "damage_true", "damage_pred"])
    for u in ids:
        s = sub[u]
        w.writerow([MODEL, REGIME, 448, u, s["source"], s["accepted_by"], s["group"], P448[u]["rot"], s["element"],
                    P448[u]["el"], s["damage_level"], P448[u]["dm"]])
res = dict(model=MODEL, regime=REGIME, n_photos=N, n_groups=len(groups), B=B, seed=SEED,
           rule="clear only if the 95% interval excludes zero AND at least 4 of 5 folds agree with the sign; "
                "otherwise no measurable difference (fixed before any 448 number existed)",
           unit="F1 and percentages in points; diff = 448 minus 224, pooled over the 5 test folds",
           resample="fold groups (photos of one building/specimen/scene move together); test photos only",
           choices_448=choices, mean_val_curve_448=curves,
           final_448_setting=dict(lr=final_lr, epoch=final_ep, mean_val_score=curves[f"{final_lr:g}"][final_ep - 1]),
           comparison=table, speed=speed)
json.dump(res, open(os.path.join(out, "comparison.json"), "w"), indent=1)
for m, t in table.items():
    print(f"{t['name']:24s} 224 {t['mean_sd_224'][0]:5.1f}±{t['mean_sd_224'][1]:4.1f}  448 {t['mean_sd_448'][0]:5.1f}±"
          f"{t['mean_sd_448'][1]:4.1f}  diff {t['diff_448_minus_224_pooled']:+5.2f} [{t['ci95'][0]:+.2f},{t['ci95'][1]:+.2f}]"
          f"  448 ahead {t['folds_448_ahead']}/5  -> {t['verdict']}")
print("choices", choices)
print("curves", curves)
print("final 448 setting", res["final_448_setting"])
print(json.dumps(speed))
