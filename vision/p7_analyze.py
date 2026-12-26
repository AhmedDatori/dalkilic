#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 7: analysis of the synthetic-only runs (validation-only choices, three tests, bootstrap). See vision/README.md.
"""Phase 7 analysis (light work, CPU; reads saved predictions only): models trained on the synthetic images alone.

For every arm (synth, synthm, real) and rotation, the backbone LR and the epoch are chosen on validation only
(best mean of element and damage macro F1; ties go to the lower LR, then the earlier epoch):

  own      each arm chooses on validation images of its own kind (synthetic arms: synthetic validation images, so no
           real photo is used anywhere; real arm: real validation photos, as in the study).   <- main rule
  realval  the synthetic arms choose on the real validation photos instead (second reading)

Then the matching predictions of the two test sets are read once: rt = the real photos of the test fold, st = the
synthetic images of the test fold.

Rule for a difference between two models on the same test images (fixed before any number existed, as in phase 6):
"clear" only if the 95% bootstrap interval (4,000 resamples) excludes zero AND at least 4 of the 5 folds agree with its
sign. Real test photos are resampled by scene group. Synthetic test images are resampled one by one (they share
reference photos, so that interval is somewhat too narrow).

usage: python3 p7_analyze.py RUNS_DIR SPLIT_CSV SYNTH_LABELS_CSV STUDY_PREDICTIONS_CSV STUDY_CHOICES_JSON OUT_DIR [--partial]
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
PARTIAL = "--partial" in sys.argv
runs_dir, split_csv, synth_csv, study_pred, study_choices, out = args[:6]
os.makedirs(out, exist_ok=True)
EL, DM = ["Wall", "Beam", "Slab", "Column"], ["Low", "Medium", "High"]
ARMS = ("synth", "synthm", "real")
ARM_NAME = dict(synth="synthetic only (all synthetic images)", synthm="synthetic only (same amount as real)",
                real="real only (the study's model)")
B, SEED = 4000, 20261220

sub = {r["image_id"]: r for r in csv.DictReader(open(split_csv)) if r["role"] == "subset"}
syn = {r["image_id"]: r for r in csv.DictReader(open(synth_csv))}
assert len(sub) == 1704 and len(syn) == 4008
LAB = {u: (int(r["element_index"]), int(r["damage_index"])) for d in (sub, syn) for u, r in d.items()}

# ---------------------------------------------------------------- runs
runs = defaultdict(dict)       # (arm, rot) -> {lr: (json, npz path)}
failed = [os.path.basename(f) for f in glob.glob(os.path.join(runs_dir, "*.failed.json"))]
for f in sorted(glob.glob(os.path.join(runs_dir, "*.json"))):
    if f.endswith(".failed.json"):
        continue
    j = json.load(open(f))
    runs[(j["arm"], j["rotation"])][j["backbone_lr"]] = (j, f[:-5] + ".npz")
LRS = sorted({lr for v in runs.values() for lr in v})
ROTS = [r for r in range(5) if all(len(runs.get((a, r), {})) == len(LRS) == 2 for a in ARMS)]
if not PARTIAL:
    assert ROTS == [0, 1, 2, 3, 4] and not failed, (ROTS, failed, {k: len(v) for k, v in runs.items()})
print("rotations complete:", ROTS, "LRs:", LRS, "failed:", failed)
NZ = {}


def npz(path):
    if path not in NZ:
        NZ[path] = np.load(path)
    return NZ[path]


def choose(arm, rot, key):
    """(score, lr, epoch, json, npz path): best validation score; ties -> lower LR, then earlier epoch."""
    best = None
    for lr in LRS:
        j, p = runs[(arm, rot)][lr]
        for h in j["history"]:
            if best is None or h[key] > best[0]:
                best = (h[key], lr, h["epoch"], j, p)
    return best


SELECTIONS = {}                 # name -> (arm, validation key)
for arm in ARMS:
    SELECTIONS[f"{arm}|own"] = (arm, "rv_score" if arm == "real" else "sv_score")
for arm in ("synth", "synthm"):
    SELECTIONS[f"{arm}|realval"] = (arm, "rv_score")

choices, PRED = {}, {}          # PRED[name][test] = dict(ids, rot, et, dt, ep, dp)
for name, (arm, key) in SELECTIONS.items():
    ch = []
    acc = {t: defaultdict(list) for t in ("rt", "st")}
    for rot in ROTS:
        score, lr, ep, j, p = choose(arm, rot, key)
        z = npz(p)
        h = j["history"][ep - 1]
        ch.append(dict(rotation=rot, lr=lr, epoch=ep, chosen_on=key, val_score=round(score, 4),
                       rv_score=round(h["rv_score"], 4), sv_score=round(h["sv_score"], 4), n_train=j["n_train"],
                       train_seconds=j["train_seconds"]))
        for t in ("rt", "st"):
            ids = [str(u) for u in z[f"{t}_ids"]]
            acc[t]["ids"] += ids
            acc[t]["rot"] += [rot] * len(ids)
            acc[t]["ep"] += z[f"{t}_element"][ep - 1].astype(np.float32).argmax(1).tolist()
            acc[t]["dp"] += z[f"{t}_damage"][ep - 1].astype(np.float32).argmax(1).tolist()
    choices[name] = ch
    PRED[name] = {}
    for t in ("rt", "st"):
        ids = acc[t]["ids"]
        assert len(set(ids)) == len(ids)
        if not PARTIAL:
            assert set(ids) == set(sub if t == "rt" else syn), (name, t, len(ids))
        order = np.argsort(ids)
        PRED[name][t] = dict(ids=[ids[i] for i in order], rot=np.array(acc[t]["rot"])[order],
                             et=np.array([LAB[ids[i]][0] for i in order]), dt=np.array([LAB[ids[i]][1] for i in order]),
                             ep=np.array(acc[t]["ep"])[order], dp=np.array(acc[t]["dp"])[order])


# ---------------------------------------------------------------- measures
def f1_per_class(y, p, k, w):
    res = []
    for c in range(k):
        tp = (w * ((y == c) & (p == c))).sum(-1)
        fp = (w * ((y != c) & (p == c))).sum(-1)
        fn = (w * ((y == c) & (p != c))).sum(-1)
        res.append(2 * tp / np.maximum(2 * tp + fp + fn, 1e-12))
    return res


def measures(d, w):
    et, dt, ep, dp = d["et"], d["dt"], d["ep"], d["dp"]
    fe, fd = f1_per_class(et, ep, 4, w), f1_per_class(dt, dp, 3, w)
    hi = dt == 2
    tot = w.sum(-1)
    m = dict(el=100 * np.mean(fe, 0), dm=100 * np.mean(fd, 0), both=100 * (w * ((et == ep) & (dt == dp))).sum(-1) / tot,
             high=100 * (w * (hi & (dp == 2))).sum(-1) / np.maximum((w * hi).sum(-1), 1e-12),
             el_acc=100 * (w * (et == ep)).sum(-1) / tot, dm_acc=100 * (w * (dt == dp)).sum(-1) / tot)
    for i, c in enumerate(EL):
        m[f"f1_{c.lower()}"] = 100 * fe[i]
    for i, c in enumerate(DM):
        m[f"f1_{c.lower()}"] = 100 * fd[i]
    return m


NAMES = dict(el="element macro F1", dm="damage macro F1", both="both labels right (%)", high="High recall (%)",
             el_acc="element right (%)", dm_acc="damage level right (%)", f1_wall="F1 Wall", f1_beam="F1 Beam",
             f1_slab="F1 Slab", f1_column="F1 Column", f1_low="F1 Low", f1_medium="F1 Medium", f1_high="F1 High")
MAIN = ("el", "dm", "both", "high")
rng = np.random.default_rng(SEED)
WEIGHTS = {}
for t, table in (("rt", sub), ("st", syn)):
    ids = PRED["real|own"][t]["ids"]
    rot = PRED["real|own"][t]["rot"]
    n = len(ids)
    if t == "rt":                                   # scene groups move together
        groups = sorted({sub[u]["group"] for u in ids})
        gi = {x: i for i, x in enumerate(groups)}
        g = np.array([gi[sub[u]["group"]] for u in ids])
        counts = np.stack([np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups)) for _ in range(B)])
        wb = counts[:, g].astype(np.float32)
        unit = f"{len(groups)} scene groups"
    else:                                           # images one by one
        wb = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)
        unit = f"{n} images, one by one"
    WEIGHTS[t] = dict(boot=wb, fold=np.stack([rot == r for r in ROTS]).astype(np.float32), all=np.ones((1, n), np.float32),
                      unit=unit, ids=ids)
for name in PRED:                                   # every selection lists the same images in the same order
    for t in ("rt", "st"):
        assert PRED[name][t]["ids"] == WEIGHTS[t]["ids"], (name, t)

S = {name: {t: {k: measures(PRED[name][t], WEIGHTS[t][k]) for k in ("fold", "all", "boot")} for t in ("rt", "st")}
     for name in PRED}


def cell(name, t):
    res = {}
    for m in NAMES:
        f = S[name][t]["fold"][m]
        res[m] = dict(name=NAMES[m], per_fold=[round(float(v), 2) for v in f], mean=round(float(f.mean()), 2),
                      sd=round(float(f.std(ddof=1)), 2) if len(f) > 1 else 0.0,
                      pooled=round(float(S[name][t]["all"][m][0]), 2))
    return res


def confusions(name, t):
    d = PRED[name][t]
    ce, cd = np.zeros((4, 4), int), np.zeros((3, 3), int)
    np.add.at(ce, (d["et"], d["ep"]), 1)
    np.add.at(cd, (d["dt"], d["dp"]), 1)
    return dict(element_rows_true_cols_pred=ce.tolist(), damage_rows_true_cols_pred=cd.tolist(),
                element_recall={c: round(100 * ce[i, i] / max(ce[i].sum(), 1), 1) for i, c in enumerate(EL)},
                damage_recall={c: round(100 * cd[i, i] / max(cd[i].sum(), 1), 1) for i, c in enumerate(DM)})


def compare(a, b, t, measures_=NAMES):
    res = {}
    for m in measures_:
        d = S[a][t]["boot"][m] - S[b][t]["boot"][m]
        fd = S[a][t]["fold"][m] - S[b][t]["fold"][m]
        diff = float(S[a][t]["all"][m][0] - S[b][t]["all"][m][0])
        lo, hi = float(np.quantile(d, .025)), float(np.quantile(d, .975))
        ahead, behind = int((fd > 0).sum()), int((fd < 0).sum())
        need = min(4, len(ROTS))
        clear = (lo > 0 or hi < 0) and (ahead >= need if diff > 0 else behind >= need)
        res[m] = dict(name=NAMES[m], diff_pooled=round(diff, 2), ci95=[round(lo, 2), round(hi, 2)],
                      fold_diffs=[round(float(v), 2) for v in fd], folds_a_ahead=ahead, folds_a_behind=behind,
                      verdict=("clear: first better" if diff > 0 else "clear: second better") if clear
                      else "no measurable difference")
    return dict(first=a, second=b, test=t, test_name="real test photos" if t == "rt" else "synthetic test images",
                resampled=WEIGHTS[t]["unit"], n=len(WEIGHTS[t]["ids"]), measures=res)


scores = {name: {t: cell(name, t) for t in ("rt", "st")} for name in PRED}
conf = {name: {t: confusions(name, t) for t in ("rt", "st")} for name in PRED}
comparisons = [compare("synth|own", "real|own", "rt"), compare("synth|realval", "real|own", "rt"),
               compare("synthm|own", "real|own", "rt"), compare("synthm|realval", "real|own", "rt"),
               compare("synth|own", "synthm|own", "rt"), compare("synth|own", "real|own", "st"),
               compare("synthm|own", "real|own", "st"), compare("synth|own", "synthm|own", "st")]

# ---------------------------------------------------------------- mean validation curves and the final setting
curves = {}
for arm in ARMS:
    curves[arm] = {}
    for key in ("sv_score", "rv_score"):
        curves[arm][key] = {f"{lr:g}": [round(float(v) * 100, 2) for v in np.mean(
            [[h[key] for h in runs[(arm, r)][lr][0]["history"]] for r in ROTS], 0)] for lr in LRS}
c = curves["synth"]["sv_score"]
final_lr, final_ep = None, None
for lr in LRS:                                      # ties -> lower LR, earlier epoch
    for e, v in enumerate(c[f"{lr:g}"]):
        if final_lr is None or v > c[f"{final_lr:g}"][final_ep - 1]:
            final_lr, final_ep = lr, e + 1
final = dict(arm="synth", lr=final_lr, epoch=final_ep, mean_synthetic_validation_score=c[f"{final_lr:g}"][final_ep - 1],
             mean_real_validation_score_at_that_setting=curves["synth"]["rv_score"][f"{final_lr:g}"][final_ep - 1],
             rule="best mean synthetic-validation score over the five rotations; no real photo used")

# ---------------------------------------------------------------- the real arm against the study's own runs
P = {r["image_id"]: r for r in csv.DictReader(open(study_pred))
     if r["model"] == "dinov3_s" and r["regime"] == "C fine-tune, both heads"}
d = PRED["real|own"]["rt"]
same_e = np.array([EL.index(P[u]["element_pred"]) == e for u, e in zip(d["ids"], d["ep"])])
same_d = np.array([DM.index(P[u]["damage_pred"]) == x for u, x in zip(d["ids"], d["dp"])])
assert all(int(P[u]["test_rotation"]) == r for u, r in zip(d["ids"], d["rot"]))
study = dict(ids=d["ids"], rot=d["rot"], et=d["et"], dt=d["dt"], ep=np.array([EL.index(P[u]["element_pred"]) for u in d["ids"]]),
             dp=np.array([DM.index(P[u]["damage_pred"]) for u in d["ids"]]))
S["study"] = {"rt": {k: measures(study, WEIGHTS["rt"][k]) for k in ("fold", "all", "boot")}}
sc = json.load(open(study_choices))["dinov3_s | C fine-tune, both heads"]["choices"]
reproduction = dict(
    note="The real arm repeats the study's runs with the same seeds. GPU training is not bit-for-bit repeatable, so the "
         "two can differ by run-to-run noise.",
    study={m: dict(mean=round(float(S["study"]["rt"]["fold"][m].mean()), 2),
                   sd=round(float(S["study"]["rt"]["fold"][m].std(ddof=1)), 2) if len(ROTS) > 1 else 0.0) for m in MAIN},
    rerun={m: dict(mean=scores["real|own"]["rt"][m]["mean"], sd=scores["real|own"]["rt"][m]["sd"]) for m in MAIN},
    rerun_minus_study={m: compare("real|own", "study", "rt", (m,))["measures"][m] for m in MAIN},
    same_element_answer_pct=round(100 * float(same_e.mean()), 1), same_damage_answer_pct=round(100 * float(same_d.mean()), 1),
    choices_study=[dict(rotation=x["rotation"], lr=x["lr"], epoch=x["epoch"], val_score=x["val_score"]) for x in sc
                   if x["rotation"] in ROTS],
    choices_rerun=[dict(rotation=x["rotation"], lr=x["lr"], epoch=x["epoch"], val_score=x["val_score"])
                   for x in choices["real|own"]])

# ---------------------------------------------------------------- do the synthetic images show their label to a real-trained model?
d = PRED["real|own"]["st"]
cls = d["et"] * 3 + d["dt"]
label_check = dict(
    note="Each synthetic image is judged by the real-only model of the rotation in which the image's reference photos are "
         "the test fold, so that model never saw those photos or anything made from them.",
    n=len(d["ids"]), element_agrees_pct=round(100 * float((d["et"] == d["ep"]).mean()), 1),
    damage_agrees_pct=round(100 * float((d["dt"] == d["dp"]).mean()), 1),
    both_agree_pct=round(100 * float(((d["et"] == d["ep"]) & (d["dt"] == d["dp"])).mean()), 1),
    same_model_on_real_test=dict(element_right_pct=scores["real|own"]["rt"]["el_acc"]["pooled"],
                                 damage_right_pct=scores["real|own"]["rt"]["dm_acc"]["pooled"],
                                 both_right_pct=scores["real|own"]["rt"]["both"]["pooled"]),
    per_class={f"{EL[c // 3]}/{DM[c % 3]}": dict(
        n=int((cls == c).sum()), element_agrees_pct=round(100 * float((d["ep"][cls == c] == c // 3).mean()), 1),
        damage_agrees_pct=round(100 * float((d["dp"][cls == c] == c % 3).mean()), 1)) for c in range(12)})

# ---------------------------------------------------------------- write
with open(os.path.join(out, "predictions_selected_p7.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["trained_on", "choice_rule", "test_set", "image_id", "test_rotation", "element_true", "element_pred",
                "damage_true", "damage_pred"])
    for name in PRED:
        arm, sel = name.split("|")
        for t in ("rt", "st"):
            d = PRED[name][t]
            for i, u in enumerate(d["ids"]):
                w.writerow([arm, sel, "real" if t == "rt" else "synthetic", u, int(d["rot"][i]), EL[d["et"][i]],
                            EL[d["ep"][i]], DM[d["dt"][i]], DM[d["dp"][i]]])
train_time = {arm: round(float(np.mean([runs[(arm, r)][lr][0]["train_seconds"] for r in ROTS for lr in LRS])), 1) for arm in ARMS}
res = dict(
    phase="7: models trained on the synthetic images alone", model="dinov3_s, both heads, 224 px", rotations=ROTS,
    partial=PARTIAL, n_runs=sum(len(v) for v in runs.values()), failed_runs=failed, B=B, seed=SEED,
    arms=ARM_NAME,
    rule="clear only if the 95% interval excludes zero AND at least 4 of 5 folds agree with the sign; otherwise no "
         "measurable difference (fixed before any number existed)",
    choice_rules=dict(own="each arm chooses LR and epoch on validation images of its own kind (main rule)",
                      realval="the synthetic arms choose on the real validation photos (second reading)"),
    unit="F1 and percentages in points; differences are first minus second, pooled over the test folds",
    chance=dict(element_right_pct=25.0, damage_right_pct=33.3, both_right_pct=8.3),
    n_train_per_rotation={arm: [runs[(arm, r)][LRS[0]][0]["n_train"] for r in ROTS] for arm in ARMS},
    mean_train_seconds_per_run=train_time, choices=choices, mean_validation_curves=curves, final_setting=final,
    scores=scores, comparisons=comparisons, confusions=conf, reproduction_of_the_study=reproduction,
    label_check_by_real_model=label_check)
json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)

# ---------------------------------------------------------------- print
print(f"\n{'trained on | choice':24s} {'test':10s} " + " ".join(f"{NAMES[m][:18]:>20s}" for m in MAIN))
for name in PRED:
    for t in ("rt", "st"):
        print(f"{name:24s} {'real' if t == 'rt' else 'synthetic':10s} " + " ".join(
            f"{scores[name][t][m]['mean']:13.1f} ±{scores[name][t][m]['sd']:4.1f}" for m in MAIN))
print()
for cmp_ in comparisons:
    print(f"{cmp_['first']} minus {cmp_['second']} on {cmp_['test_name']}:")
    for m in MAIN:
        x = cmp_["measures"][m]
        print(f"   {x['name']:24s} {x['diff_pooled']:+6.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]  ahead "
              f"{x['folds_a_ahead']}/{len(ROTS)}  -> {x['verdict']}")
print("\nchoices")
for name, ch in choices.items():
    print(f"  {name:16s}", [(x["rotation"], x["lr"], x["epoch"], x["val_score"]) for x in ch])
print("final setting", final)
print("reproduction", json.dumps({k: v for k, v in reproduction.items() if k != "note"})[:1500])
print("label check", json.dumps({k: v for k, v in label_check.items() if k not in ("note", "per_class")}))
print("train seconds per run", train_time)
