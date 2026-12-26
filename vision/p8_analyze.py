#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 8 (20 Dec 2026): real + synthetic against real-only and synthetic-only on three tests. See vision/README.md.
"""Phase 8 analysis (light work, CPU; reads saved predictions only): a model trained on the real photos and the
synthetic images together ("mix"), next to the real-only and the synthetic-only models of phase 7.

Three tests per rotation: rt = the real photos of the test fold, st = the synthetic images of the test fold,
all = both together (pooled by image, so about 30% real and 70% synthetic).

The backbone LR and the epoch are chosen on validation only (best mean of element and damage macro F1; ties go to the
lower LR, then the earlier epoch):

  real|rv     the real-only model chooses on the real validation photos (phase 7 run, as in the study)
  synth|sv    the synthetic-only model chooses on the synthetic validation images (phase 7's main rule)
  mix|rv      the mixed model chooses on the real validation photos, like the real model      <- main rule for mix
  mix|pooled  the mixed model chooses on the real and synthetic validation images pooled      (second reading)

Only then are the matching test predictions read. The real-only and synthetic-only runs are those of phase 7 (same
code, seeds and images); they are not retrained.

Rule for a difference between two models on the same test images (fixed before any number existed, as in phases 6 and
7): "clear" only if the 95% bootstrap interval (4,000 resamples) excludes zero AND at least 4 of the 5 folds agree with
its sign. Real test photos are resampled by scene group, synthetic test images one by one (they share reference
photos, so that interval is somewhat too narrow), and for the combined test both are resampled at the same time.

usage: python3 p8_analyze.py P7_RUNS_DIR P8_RUNS_DIR SPLIT_CSV SYNTH_LABELS_CSV OUT_DIR [P7_RESULTS_JSON] [--partial]
P7_RESULTS_JSON  phase 7's results.json: if given, the phase 7 numbers computed here must equal the ones reported then.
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
p7_dir, p8_dir, split_csv, synth_csv, out = args[:5]
p7_results = args[5] if len(args) > 5 else None
MIX = os.environ.get("P8_TEST_MIX_ARM", "mix")       # only for a dry run of this script on phase 7 files
os.makedirs(out, exist_ok=True)
EL, DM = ["Wall", "Beam", "Slab", "Column"], ["Low", "Medium", "High"]
ARMS = ("real", "synth", "mix")
ARM_NAME = dict(real="real photos only (phase 7 run; the study's model)", synth="synthetic images only (phase 7 run)",
                mix="real photos and synthetic images together")
TESTS = ("rt", "st", "all")
TEST_NAME = dict(rt="real test photos", st="synthetic test images", all="real and synthetic test images together")
B, SEED = 4000, 20261220

sub = {r["image_id"]: r for r in csv.DictReader(open(split_csv)) if r["role"] == "subset"}
syn = {r["image_id"]: r for r in csv.DictReader(open(synth_csv))}
assert len(sub) == 1704 and len(syn) == 4008
LAB = {u: (int(r["element_index"]), int(r["damage_index"])) for d in (sub, syn) for u, r in d.items()}


# ---------------------------------------------------------------- runs
def load_runs(folder, arm_from, arm_as):
    res, failed = defaultdict(dict), []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        if f.endswith(".failed.json"):
            failed.append(os.path.basename(f))
            continue
        j = json.load(open(f))
        if j["arm"] == arm_from:
            res[(arm_as, j["rotation"])][j["backbone_lr"]] = (j, f[:-5] + ".npz")
    return dict(res), failed


runs = {}
for arm in ("real", "synth"):
    runs.update(load_runs(p7_dir, arm, arm)[0])
mix_runs, failed = load_runs(p8_dir, MIX, "mix")
runs.update(mix_runs)
repeat_runs = load_runs(p8_dir, "real", "real")[0]          # the phase 7 real run repeated on the phase 8 machine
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


def f1_per_class(y, p, k, w):
    res = []
    for c in range(k):
        tp = (w * ((y == c) & (p == c))).sum(-1)
        fp = (w * ((y != c) & (p == c))).sum(-1)
        fn = (w * ((y == c) & (p != c))).sum(-1)
        res.append(2 * tp / np.maximum(2 * tp + fp + fn, 1e-12))
    return res


for rot in ROTS:           # the mix runs: real + synthetic training images, and the same evaluation images as phase 7
    for lr in LRS:
        j, p = runs[("mix", rot)][lr]
        z, z7 = npz(p), npz(runs[("real", rot)][lr][1])
        for t in ("rv", "sv", "rt", "st"):
            assert np.array_equal(z[f"{t}_ids"], z7[f"{t}_ids"]), (rot, lr, t)
        if MIX == "mix":
            n_real, n_synth = runs[("real", rot)][lr][0]["n_train"], runs[("synth", rot)][lr][0]["n_train"]
            assert j["n_train"] == n_real + n_synth, (rot, lr, j["n_train"], n_real, n_synth)
            tr = set(str(u) for u in z["train_ids"])
            assert tr == set(str(u) for u in z7["train_ids"]) | set(str(u) for u in npz(runs[("synth", rot)][lr][1])["train_ids"])
        assert not any(h.get("nan") for h in j["history"]), (rot, lr)

POOLED = {}


def pooled_val(arm, rot, lr):
    """Per epoch: mean of element and damage macro F1 on the real and the synthetic validation images together."""
    if (arm, rot, lr) not in POOLED:
        j, p = runs[(arm, rot)][lr]
        z = npz(p)
        ids = [str(u) for u in z["rv_ids"]] + [str(u) for u in z["sv_ids"]]
        et, dt = np.array([LAB[u][0] for u in ids]), np.array([LAB[u][1] for u in ids])
        w = np.ones((1, len(ids)), np.float32)
        res = []
        for e in range(len(j["history"])):
            ep = np.concatenate([z["rv_element"][e], z["sv_element"][e]]).astype(np.float32).argmax(1)
            dp = np.concatenate([z["rv_damage"][e], z["sv_damage"][e]]).astype(np.float32).argmax(1)
            res.append(float((np.mean(f1_per_class(et, ep, 4, w)) + np.mean(f1_per_class(dt, dp, 3, w))) / 2))
        POOLED[(arm, rot, lr)] = res
    return POOLED[(arm, rot, lr)]


def val_scores(arm, rot, lr, key):
    return pooled_val(arm, rot, lr) if key == "pooled" else [h[key] for h in runs[(arm, rot)][lr][0]["history"]]


def choose(arm, rot, key):
    """(score, lr, epoch, json, npz path): best validation score; ties -> lower LR, then earlier epoch."""
    best = None
    for lr in LRS:
        j, p = runs[(arm, rot)][lr]
        for e, v in enumerate(val_scores(arm, rot, lr, key)):
            if best is None or v > best[0]:
                best = (v, lr, e + 1, j, p)
    return best


SELECTIONS = {"real|rv": ("real", "rv_score"), "synth|sv": ("synth", "sv_score"), "mix|rv": ("mix", "rv_score"),
              "mix|pooled": ("mix", "pooled")}
SEL_NAME = {"real|rv": "real photos only", "synth|sv": "synthetic images only", "mix|rv": "real + synthetic",
            "mix|pooled": "real + synthetic (chosen on pooled validation)"}

choices, PRED = {}, {}          # PRED[name][test] = dict(ids, rot, et, dt, ep, dp)
for name, (arm, key) in SELECTIONS.items():
    ch = []
    acc = {t: defaultdict(list) for t in ("rt", "st")}
    for rot in ROTS:
        score, lr, ep, j, p = choose(arm, rot, key)
        z = npz(p)
        h = j["history"][ep - 1]
        ch.append(dict(rotation=rot, lr=lr, epoch=ep, chosen_on=key, val_score=round(score, 4),
                       rv_score=round(h["rv_score"], 4), sv_score=round(h["sv_score"], 4),
                       pooled_val_score=round(pooled_val(arm, rot, lr)[ep - 1], 4), n_train=j["n_train"],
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
    a, b = PRED[name]["rt"], PRED[name]["st"]       # the combined test: the real photos first, then the synthetic images
    PRED[name]["all"] = dict(ids=a["ids"] + b["ids"], **{k: np.concatenate([a[k], b[k]]) for k in ("rot", "et", "dt", "ep", "dp")})


# ---------------------------------------------------------------- measures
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
rng = np.random.default_rng(SEED)                   # same seed and same order of draws as p7_analyze.py
WEIGHTS = {}
for t, table in (("rt", sub), ("st", syn)):
    ids = PRED["real|rv"][t]["ids"]
    rot = PRED["real|rv"][t]["rot"]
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
WEIGHTS["all"] = dict(boot=np.concatenate([WEIGHTS["rt"]["boot"], WEIGHTS["st"]["boot"]], 1),
                      fold=np.concatenate([WEIGHTS["rt"]["fold"], WEIGHTS["st"]["fold"]], 1),
                      all=np.ones((1, len(WEIGHTS["rt"]["ids"]) + len(WEIGHTS["st"]["ids"])), np.float32),
                      unit=f"{WEIGHTS['rt']['unit']} and {WEIGHTS['st']['unit']}, resampled at the same time",
                      ids=WEIGHTS["rt"]["ids"] + WEIGHTS["st"]["ids"])
for name in PRED:                                   # every selection lists the same images in the same order
    for t in TESTS:
        assert PRED[name][t]["ids"] == WEIGHTS[t]["ids"], (name, t)

S = {name: {t: {k: measures(PRED[name][t], WEIGHTS[t][k]) for k in ("fold", "all", "boot")} for t in TESTS} for name in PRED}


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
    return dict(first=a, second=b, test=t, test_name=TEST_NAME[t], resampled=WEIGHTS[t]["unit"], n=len(WEIGHTS[t]["ids"]),
                measures=res)


scores = {name: {t: cell(name, t) for t in TESTS} for name in PRED}
conf = {name: {t: confusions(name, t) for t in TESTS} for name in PRED}
PAIRS = [("mix|rv", "real|rv"), ("mix|rv", "synth|sv"), ("mix|pooled", "real|rv"), ("mix|pooled", "synth|sv"),
         ("synth|sv", "real|rv")]
comparisons = [compare(a, b, t) for a, b in PAIRS for t in TESTS]

# ---------------------------------------------------------------- mean validation curves and the final setting
curves = {}
for arm in ARMS:
    curves[arm] = {}
    for key in ("rv_score", "sv_score", "pooled"):
        curves[arm][key] = {f"{lr:g}": [round(float(v) * 100, 2) for v in np.mean(
            [val_scores(arm, r, lr, key) for r in ROTS], 0)] for lr in LRS}
c = curves["mix"]["rv_score"]
final_lr, final_ep = None, None
for lr in LRS:                                      # ties -> lower LR, earlier epoch
    for e, v in enumerate(c[f"{lr:g}"]):
        if final_lr is None or v > c[f"{final_lr:g}"][final_ep - 1]:
            final_lr, final_ep = lr, e + 1
final = dict(arm="mix", lr=final_lr, epoch=final_ep, mean_real_validation_score=c[f"{final_lr:g}"][final_ep - 1],
             mean_synthetic_validation_score_at_that_setting=curves["mix"]["sv_score"][f"{final_lr:g}"][final_ep - 1],
             mean_pooled_validation_score_at_that_setting=curves["mix"]["pooled"][f"{final_lr:g}"][final_ep - 1],
             rule="best mean real-validation score over the five rotations (the rule of the main reading)")

# ---------------------------------------------------------------- one phase 7 run repeated on the phase 8 machine
repeat = []
for (arm, rot), by_lr in sorted(repeat_runs.items()):
    for lr, (j8, p8) in sorted(by_lr.items()):
        if lr not in runs.get(("real", rot), {}):
            continue
        j7, p7 = runs[("real", rot)][lr]
        z8, z7 = npz(p8), npz(p7)
        keys = [k for k in j7["history"][0] if k != "epoch"]
        hist_diff = {k: float(max(abs(a[k] - b[k]) for a, b in zip(j8["history"], j7["history"]))) for k in keys}
        sets = {}
        for t in ("rv", "sv", "rt", "st"):
            assert np.array_equal(z8[f"{t}_ids"], z7[f"{t}_ids"]), t
            for head in ("element", "damage"):
                a8, a7 = z8[f"{t}_{head}"].astype(np.float32), z7[f"{t}_{head}"].astype(np.float32)
                sets[f"{t}_{head}"] = dict(same_answers_pct_over_all_epochs=round(100 * float((a8.argmax(-1) == a7.argmax(-1)).mean()), 2),
                                           max_abs_prob_diff=round(float(np.abs(a8 - a7).max()), 4),
                                           identical=bool(np.array_equal(z8[f"{t}_{head}"], z7[f"{t}_{head}"])))
        repeat.append(dict(
            tag=j8["tag"], epochs=len(j8["history"]), n_train=[j8["n_train"], j7["n_train"]],
            same_training_images=bool(np.array_equal(z8["train_ids"], z7["train_ids"])),
            history_identical=bool(j8["history"] == j7["history"]), max_abs_history_diff=hist_diff,
            best_real_validation=dict(phase8=max((h["rv_score"], -h["epoch"]) for h in j8["history"]),
                                      phase7=max((h["rv_score"], -h["epoch"]) for h in j7["history"])),
            predictions=sets, all_predictions_identical=all(v["identical"] for v in sets.values()),
            gpu=[j8["gpu"], j7["gpu"]]))

# ---------------------------------------------------------------- the phase 7 numbers computed here against the ones reported then
p7_check = None
if p7_results:
    r7 = json.load(open(p7_results))
    same = {}
    for mine, theirs in (("real|rv", "real|own"), ("synth|sv", "synth|own")):
        for t in ("rt", "st"):
            same[f"scores {mine} {t}"] = scores[mine][t] == r7["scores"][theirs][t]
        same[f"choices {mine}"] = [(x["rotation"], x["lr"], x["epoch"]) for x in choices[mine]] == \
                                  [(x["rotation"], x["lr"], x["epoch"]) for x in r7["choices"][theirs]]
    for t in ("rt", "st"):
        old = [x for x in r7["comparisons"] if (x["first"], x["second"], x["test"]) == ("synth|own", "real|own", t)][0]
        new = [x for x in comparisons if (x["first"], x["second"], x["test"]) == ("synth|sv", "real|rv", t)][0]
        same[f"comparison synth minus real {t}"] = old["measures"] == new["measures"]
    p7_check = dict(note="Phase 7's scores, choices and differences recomputed by this script from the same run files.",
                    identical=same, all_identical=all(same.values()))
    assert p7_check["all_identical"] or PARTIAL, same

# ---------------------------------------------------------------- write
with open(os.path.join(out, "predictions_selected_p8.csv"), "w", newline="") as fh:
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
    phase="8: a model trained on the real photos and the synthetic images together", model="dinov3_s, both heads, 224 px",
    rotations=ROTS, partial=PARTIAL, n_runs_mix=sum(len(v) for k, v in runs.items() if k[0] == "mix"), failed_runs=failed,
    B=B, seed=SEED, arms=ARM_NAME, selections=SEL_NAME, tests=TEST_NAME,
    n_test={t: len(WEIGHTS[t]["ids"]) for t in TESTS},
    rule="clear only if the 95% interval excludes zero AND at least 4 of 5 folds agree with the sign; otherwise no "
         "measurable difference (fixed before any number existed)",
    choice_rules={"real|rv": "real validation photos (as in the study)", "synth|sv": "synthetic validation images (phase 7's main rule)",
                  "mix|rv": "real validation photos (main rule for the mixed model)",
                  "mix|pooled": "real and synthetic validation images pooled (second reading)"},
    unit="F1 and percentages in points; differences are first minus second, pooled over the test folds",
    chance=dict(element_right_pct=25.0, damage_right_pct=33.3, both_right_pct=8.3),
    n_train_per_rotation={arm: [runs[(arm, r)][LRS[0]][0]["n_train"] for r in ROTS] for arm in ARMS},
    mean_train_seconds_per_run=train_time, choices=choices, mean_validation_curves=curves, final_setting=final,
    scores=scores, comparisons=comparisons, confusions=conf, repeat_of_a_phase7_run=repeat, phase7_numbers_check=p7_check)
json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)

# ---------------------------------------------------------------- print
print(f"\n{'trained on | choice':24s} {'test':10s} " + " ".join(f"{NAMES[m][:18]:>20s}" for m in MAIN))
for name in PRED:
    for t in TESTS:
        print(f"{name:24s} {dict(rt='real', st='synthetic', all='both')[t]:10s} " + " ".join(
            f"{scores[name][t][m]['mean']:13.1f} ±{scores[name][t][m]['sd']:4.1f}" for m in MAIN))
print()
for cmp_ in comparisons:
    print(f"{cmp_['first']} minus {cmp_['second']} on {cmp_['test_name']}:")
    for m in MAIN + ("f1_low", "f1_medium", "f1_high"):
        x = cmp_["measures"][m]
        print(f"   {x['name']:24s} {x['diff_pooled']:+6.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]  ahead "
              f"{x['folds_a_ahead']}/{len(ROTS)}  -> {x['verdict']}")
print("\nchoices")
for name, ch in choices.items():
    print(f"  {name:16s}", [(x["rotation"], x["lr"], x["epoch"], x["val_score"]) for x in ch])
print("final setting", final)
print("damage confusion on real test (rows true Low/Medium/High):")
for name in PRED:
    print(f"  {name:16s}", conf[name]["rt"]["damage_rows_true_cols_pred"], conf[name]["rt"]["damage_recall"])
print("repeat of a phase 7 run:", json.dumps([{k: v for k, v in r.items() if k != "predictions"} for r in repeat])[:1500])
print("phase 7 numbers check:", json.dumps(p7_check)[:900] if p7_check else None)
print("train seconds per run", train_time, "n_train", res["n_train_per_rotation"])
