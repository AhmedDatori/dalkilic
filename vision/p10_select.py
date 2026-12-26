#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 10: per-rotation choices on validation, ensembles, offsets, strict / main test readings. See vision/README.md.
"""Phase 10: choices on validation, and (only at a logged checkpoint) the test readings. Light work, CPU, numpy.

An "arm" is one recipe run in all five rotations: a fine-tuning arm (p10_train.py: runs ARM__lrLR__rR.json/.npz, with
probabilities per epoch, as is and mirrored) or a probe arm (p10_probe.py: one file per feature variant).

Choice inside an arm, per rotation, on that rotation's validation fold only: backbone LR, epoch and view (as is, or the
mean with the mirrored photo = flip TTA), by the validation score = mean of element and damage macro F1. Ties go to
the lower LR, then the earlier epoch, then no TTA.

Readings (test numbers only with --checkpoint, which also appends what was read to the checkpoint log):
  main    one arm for all rotations: the arm with the best mean validation score over the five rotations
  strict  per rotation: the arm with the best validation score in that rotation (the final claim)
Optional decisions, also chosen on validation only:
  --ensembles K     average the chosen probabilities of up to K arms (all combinations of the listed arms)
  --offsets         per-class additive offsets on the log-probabilities, per head, tuned on the validation fold for
                    macro F1 (coordinate search on a grid), then applied unchanged to the test fold

usage: p10_select.py RUNS_DIR[,DIR2...] --arms a,b,c [--probes PROBE_DIR --probe-arms x,y] [--ensembles 3]
                     [--offsets] [--checkpoint NAME --log FILE] [--json OUT]
"""
import argparse
import csv
import glob
import itertools
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HEADS = (("element", 4), ("damage", 3))


def scores(y, p, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (np.asarray(y), np.asarray(p)), 1)
    tp = np.diag(m).astype(float)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return dict(acc=float(tp.sum() / max(m.sum(), 1)), macro_f1=float(f1.mean()), f1=f1.round(4).tolist(),
                recall=rec.round(4).tolist(), confusion=m.tolist())


GROUP = {}


def load_labels(split_csv):
    lab = {}
    for r in csv.DictReader(open(split_csv)):
        if r["role"] == "subset":
            lab[r["image_id"]] = (int(r["element_index"]), int(r["damage_index"]), int(r["fold"]))
            GROUP[r["image_id"]] = r["group"]
    assert len(lab) == 1704
    return lab


class Arm:
    """Per rotation: candidate configurations (lr, epoch, view) with validation and test probabilities."""

    def __init__(self, name):
        self.name, self.cands, self.meta = name, defaultdict(list), {}


def load_train_arm(dirs, arm, ema=False):
    A = Arm(arm + ("+ema" if ema else ""))
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, f"{arm}__lr*__r*.json"))):
            j = json.load(open(f))
            if j.get("arm") != arm:
                continue
            z = np.load(f[:-5] + ".npz")
            r, lr = j["rotation"], j["backbone_lr"]
            A.meta.setdefault("params_total", j.get("params_total"))
            A.meta.setdefault("photos_per_s", j.get("photos_per_s_bs64_bf16"))
            A.meta.setdefault("config", j.get("config"))
            A.meta.setdefault("train_seconds", []).append(j.get("train_seconds"))
            pre = "ema_" if ema else ""
            if pre + "rv_element" not in z:
                continue
            ne = z[pre + "rv_element"].shape[0]
            for e in range(ne):
                for view in (("", "tta") if pre + "rv_f_element" in z else ("",)):
                    def g(s, h):
                        p = z[f"{pre}{s}_{h}"][e].astype(np.float64)
                        if view == "tta":
                            p = (p + z[f"{pre}{s}_f_{h}"][e].astype(np.float64)) / 2
                        return p
                    A.cands[r].append(dict(lr=lr, epoch=e + 1, view=view or "plain",
                                           rv={h: g("rv", h) for h, _ in HEADS}, rt={h: g("rt", h) for h, _ in HEADS},
                                           rv_ids=[str(u) for u in z["rv_ids"]], rt_ids=[str(u) for u in z["rt_ids"]]))
    return A


def load_probe_arm(pdir, tag):
    j = json.load(open(os.path.join(pdir, tag + ".json")))
    z = np.load(os.path.join(pdir, tag + ".npz"))
    A = Arm("probe:" + tag)
    A.meta["dim"] = j["dim"]
    for r in range(5):
        A.cands[r].append(dict(lr=0, epoch=0, view="tta", rv={h: z[f"r{r}_rv_{h}"].astype(np.float64) for h, _ in HEADS},
                               rt={h: z[f"r{r}_rt_{h}"].astype(np.float64) for h, _ in HEADS},
                               rv_ids=[str(u) for u in z[f"r{r}_rv_ids"]], rt_ids=[str(u) for u in z[f"r{r}_rt_ids"]]))
    return A


def val_score(c, lab, off=None):
    f = []
    for h, k in HEADS:
        y = np.array([lab[u][0 if h == "element" else 1] for u in c["rv_ids"]])
        lp = np.log(c["rv"][h] + 1e-9) + (off[h] if off else 0)
        f.append(scores(y, lp.argmax(1), k)["macro_f1"])
    return float(np.mean(f)), f


def tune_offsets(c, lab, grid=np.linspace(-1.5, 1.5, 31), rounds=3):
    """Per head, additive offsets on log-probabilities (first class fixed at 0) maximising validation macro F1."""
    off = {}
    for h, k in HEADS:
        y = np.array([lab[u][0 if h == "element" else 1] for u in c["rv_ids"]])
        lp = np.log(c["rv"][h] + 1e-9)
        o = np.zeros(k)
        best = scores(y, lp.argmax(1), k)["macro_f1"]
        for _ in range(rounds):
            for j in range(1, k):
                for v in grid:
                    t = o.copy()
                    t[j] = v
                    s = scores(y, (lp + t).argmax(1), k)["macro_f1"]
                    if s > best + 1e-9 or (abs(s - best) < 1e-9 and abs(v) < abs(o[j])):
                        best, o = s, t
        off[h] = o
    return off


def choose(A, r, lab):
    best = None
    for c in A.cands[r]:
        s, f = val_score(c, lab)
        key = (round(s, 10), -c["lr"], -c["epoch"], c["view"] == "plain")
        if best is None or key > best[0]:
            best = (key, c, s, f)
    return dict(c=best[1], val=best[2], val_f=best[3])


def combine(chosen, lab, offsets):
    """Average the chosen configurations of several arms (one rotation); optional offsets tuned on validation."""
    c0 = chosen[0]["c"]
    for ch in chosen[1:]:
        assert ch["c"]["rv_ids"] == c0["rv_ids"] and ch["c"]["rt_ids"] == c0["rt_ids"]
    c = dict(rv_ids=c0["rv_ids"], rt_ids=c0["rt_ids"],
             rv={h: np.mean([ch["c"]["rv"][h] for ch in chosen], 0) for h, _ in HEADS},
             rt={h: np.mean([ch["c"]["rt"][h] for ch in chosen], 0) for h, _ in HEADS})
    off = tune_offsets(c, lab) if offsets else None
    s, f = val_score(c, lab, off)
    if offsets:
        # honest validation score for offsets: tuned on one half of the validation fold (split by scene group), scored
        # on the other half, and the reverse; the offsets applied to the test fold are tuned on the whole fold
        import zlib
        half = np.array([zlib.crc32(GROUP[u].encode()) % 2 for u in c["rv_ids"]])
        fs = []
        for hh in (0, 1):
            A = dict(rv_ids=[u for u, x in zip(c["rv_ids"], half) if x == hh], rv={h: c["rv"][h][half == hh] for h, _ in HEADS})
            B = dict(rv_ids=[u for u, x in zip(c["rv_ids"], half) if x != hh], rv={h: c["rv"][h][half != hh] for h, _ in HEADS})
            fs.append(val_score(B, lab, tune_offsets(A, lab))[1])
        f = list(np.mean(fs, 0))
        s = float(np.mean(f))
    return dict(c=c, val=s, val_f=f, off=off)


def test_metrics(c, lab, off=None):
    out = {}
    y = {}
    pred = {}
    for h, k in HEADS:
        hi = 0 if h == "element" else 1
        y[h] = np.array([lab[u][hi] for u in c["rt_ids"]])
        lp = np.log(c["rt"][h] + 1e-9) + (off[h] if off else 0)
        pred[h] = lp.argmax(1)
        out[h] = scores(y[h], pred[h], k)
    out["both_right"] = float(((pred["element"] == y["element"]) & (pred["damage"] == y["damage"])).mean())
    out["high_recall"] = out["damage"]["recall"][2]
    return out, y, pred


def summarise(per_rot):
    s = {}
    for key, fn in (("element_f1", lambda m: m["element"]["macro_f1"]), ("damage_f1", lambda m: m["damage"]["macro_f1"]),
                    ("both_right", lambda m: m["both_right"]), ("high_recall", lambda m: m["high_recall"]),
                    ("element_acc", lambda m: m["element"]["acc"]), ("damage_acc", lambda m: m["damage"]["acc"])):
        v = [fn(m) for m in per_rot]
        s[key] = [round(100 * float(np.mean(v)), 2), round(100 * float(np.std(v, ddof=1)), 2)]
    for h, names in (("element", ["Wall", "Beam", "Slab", "Column"]), ("damage", ["Low", "Medium", "High"])):
        for i, n in enumerate(names):
            v = [m[h]["f1"][i] for m in per_rot]
            s[f"f1_{n}"] = [round(100 * float(np.mean(v)), 2), round(100 * float(np.std(v, ddof=1)), 2)]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs")
    ap.add_argument("--split", required=True)
    ap.add_argument("--arms", default="")
    ap.add_argument("--ema-arms", default="")
    ap.add_argument("--probes", default="")
    ap.add_argument("--probe-arms", default="")
    ap.add_argument("--ensembles", type=int, default=1)
    ap.add_argument("--offsets", action="store_true")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--pred-csv", default="")
    a = ap.parse_args()
    lab = load_labels(a.split)
    dirs = a.dirs.split(",")
    arms = [load_train_arm(dirs, x) for x in a.arms.split(",") if x]
    arms += [load_train_arm(dirs, x, ema=True) for x in a.ema_arms.split(",") if x]
    arms += [load_probe_arm(a.probes, x) for x in a.probe_arms.split(",") if x]
    arms = [A for A in arms if all(len(A.cands[r]) for r in range(5))]
    # per arm, per rotation: validation choice
    ch = {A.name: [choose(A, r, lab) for r in range(5)] for A in arms}
    systems = {}
    for k in range(1, a.ensembles + 1):
        for combo in itertools.combinations([A.name for A in arms], k):
            for off in ((False, True) if a.offsets else (False,)):
                per = [combine([ch[n][r] for n in combo], lab, off) for r in range(5)]
                systems[" + ".join(combo) + (" | offsets" if off else "")] = per
    table = []
    for name, per in systems.items():
        v = [p["val"] for p in per]
        ve = [p["val_f"][0] for p in per]
        vd = [p["val_f"][1] for p in per]
        table.append(dict(system=name, val_score=round(100 * np.mean(v), 2), val_element_f1=round(100 * np.mean(ve), 2),
                          val_damage_f1=round(100 * np.mean(vd), 2), val_per_rotation=[round(100 * x, 2) for x in v]))
    table.sort(key=lambda t: -t["val_score"])
    out = dict(validation=table, choices={n: [dict(lr=c["c"]["lr"], epoch=c["c"]["epoch"], view=c["c"]["view"],
                                                    val=round(100 * c["val"], 2)) for c in v] for n, v in ch.items()},
               meta={A.name: {k: v for k, v in A.meta.items() if k != "config"} for A in arms})
    if not a.quiet:
        print(f"{'system':90s} val score  element  damage   per rotation")
        for t in table[:60]:
            print(f"{t['system'][:90]:90s} {t['val_score']:7.2f} {t['val_element_f1']:8.2f} {t['val_damage_f1']:7.2f}   {t['val_per_rotation']}")
    if a.checkpoint:
        assert a.log, "a checkpoint must be logged"
        main_sys = table[0]["system"]
        per = systems[main_sys]
        main_m = [test_metrics(p["c"], lab, p.get("off"))[0] for p in per]
        strict_pick, strict_m = [], []
        for r in range(5):
            best = max(systems, key=lambda n: (round(systems[n][r]["val"], 10), -len(n)))
            strict_pick.append(best)
            strict_m.append(test_metrics(systems[best][r]["c"], lab, systems[best][r].get("off"))[0])
        cp = dict(checkpoint=a.checkpoint, time=time.strftime("%Y-%m-%d %H:%M"), systems_considered=list(systems),
                  main=dict(system=main_sys, val_score=table[0]["val_score"], test=summarise(main_m),
                            per_rotation=[dict(element=m["element"]["macro_f1"], damage=m["damage"]["macro_f1"]) for m in main_m]),
                  strict=dict(picks=strict_pick, test=summarise(strict_m),
                              per_rotation=[dict(element=m["element"]["macro_f1"], damage=m["damage"]["macro_f1"]) for m in strict_m]))
        # every system's own reading (LR, epoch, view, offsets chosen per rotation on validation; the system fixed)
        cp["per_system"] = {}
        pred_rows = []
        for name, per in systems.items():
            ms = []
            for r in range(5):
                m, y, pr = test_metrics(per[r]["c"], lab, per[r].get("off"))
                ms.append(m)
                for u, ye, pe, yd, pd in zip(per[r]["c"]["rt_ids"], y["element"], pr["element"], y["damage"], pr["damage"]):
                    pred_rows.append((name, u, r, int(ye), int(pe), int(yd), int(pd)))
            cp["per_system"][name] = dict(val_score=round(100 * float(np.mean([p["val"] for p in per])), 2), test=summarise(ms))
        for r in range(5):
            m, y, pr = test_metrics(systems[strict_pick[r]][r]["c"], lab, systems[strict_pick[r]][r].get("off"))
            for u, ye, pe, yd, pd in zip(systems[strict_pick[r]][r]["c"]["rt_ids"], y["element"], pr["element"], y["damage"], pr["damage"]):
                pred_rows.append(("STRICT", u, r, int(ye), int(pe), int(yd), int(pd)))
        if a.pred_csv:
            with open(a.pred_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["system", "image_id", "rotation", "el_true", "el_pred", "dm_true", "dm_pred"])
                w.writerows(pred_rows)
        out["checkpoint"] = cp
        with open(a.log, "a") as f:
            f.write(json.dumps(cp) + "\n")
        print("\nCHECKPOINT", a.checkpoint)
        print("main  :", main_sys, json.dumps(cp["main"]["test"]))
        print("strict:", strict_pick, json.dumps(cp["strict"]["test"]))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
