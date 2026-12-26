#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 11 (21 Dec 2026): top-2 and threshold reading (several cracked elements per photo). See vision/README.md.
"""Phase 11 (21 Dec 2026): what if one photo shows cracks on more than one element? No training, no GPU.

The idea: a crack can run from a wall into a beam, so a photo can show several cracked elements while its label
names only one. Then a first choice that differs from the label is not always wrong. This script re-reads the saved
test probabilities of phase 10 (the same runs, and the same LR / epoch / view per rotation that were chosen on
validation for the checkpoint of 21 Dec) and measures, on the 1,704 study photos:

  element   top-1 accuracy (today's measure), top-2 accuracy (label among the two highest), chance levels;
            threshold sets: every element with probability >= t is suggested (the first choice always is): share of
            photos whose label is in the set, mean number of elements suggested, share with more than one;
            one threshold per rotation chosen on its own validation fold (the largest t that keeps the label in the set
            for >= 90% of the validation photos), then applied unchanged to the test fold;
            which element pairs make up the "first choice differs, second choice is the label" cases.
  damage    exact, within one level, top-2.
  both      element top-1 / top-2 together with damage exact.

Mean +- SD over the five test folds (as in every phase), plus pooled counts.

usage: p11_multi.py RUNS_DIR[,DIR2] CP1_POOLB_JSON LABELS_CSV OUT_JSON [arm ...]   (default arms: s_kd2 real)
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from p10_select import load_train_arm  # noqa: E402

ELEMENTS = ["Wall", "Beam", "Slab", "Column"]
LEVELS = ["Low", "Medium", "High"]
THRESHOLDS = [0.40, 0.30, 0.20, 0.15, 0.10, 0.05]
TARGET = 0.90


def chosen(arm, dirs, choices):
    """Per rotation: the candidate (lr, epoch, view) that the phase 10 checkpoint used, with its probabilities."""
    A = load_train_arm(dirs, arm)
    out = []
    for r in range(5):
        want = choices[arm][r]
        hit = [c for c in A.cands[r] if abs(c["lr"] - want["lr"]) < 1e-12 and c["epoch"] == want["epoch"]
               and c["view"] == want["view"]]
        assert len(hit) == 1, (arm, r, want, len(hit))
        out.append(hit[0])
    return out


def labels_of(ids, lab):
    return np.array([lab[u][0] for u in ids]), np.array([lab[u][1] for u in ids])


def sets_at(p, t):
    s = p >= t
    s[np.arange(len(p)), p.argmax(1)] = True
    return s


def macro_f1(y, pred, k):
    m = np.zeros((k, k), int)
    np.add.at(m, (y, pred), 1)
    tp = np.diag(m).astype(float)
    pr, rc = tp / np.maximum(m.sum(0), 1), tp / np.maximum(m.sum(1), 1)
    return float(np.mean(np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0)))


def per_rotation(c, lab):
    ye, yd = labels_of(c["rt_ids"], lab)
    pe, pd = c["rt"]["element"], c["rt"]["damage"]
    ve, _ = labels_of(c["rv_ids"], lab)
    pve = c["rv"]["element"]
    n = len(ye)
    # stable sort: on a tie (the probabilities are stored as float16) the lower class index comes first, as with argmax
    rank_e = np.argsort(-pe, 1, kind="stable")
    rank_d = np.argsort(-pd, 1, kind="stable")
    top1e, top2e = rank_e[:, 0] == ye, (rank_e[:, :2] == ye[:, None]).any(1)
    top1d, top2d = rank_d[:, 0] == yd, (rank_d[:, :2] == yd[:, None]).any(1)
    r = dict(n=n,
             el_top1=top1e.mean(), el_top2=top2e.mean(), el_f1=macro_f1(ye, rank_e[:, 0], 4),
             dm_top1=top1d.mean(), dm_within1=(np.abs(rank_d[:, 0] - yd) <= 1).mean(), dm_top2=top2d.mean(),
             dm_f1=macro_f1(yd, rank_d[:, 0], 3),
             both_top1=(top1e & top1d).mean(), both_el2_dm1=(top2e & top1d).mean(),
             el_top2_by_class={ELEMENTS[k]: float(top2e[ye == k].mean()) for k in range(4)},
             el_top1_by_class={ELEMENTS[k]: float(top1e[ye == k].mean()) for k in range(4)})
    for t in THRESHOLDS:
        s = sets_at(pe, t)
        r[f"t{t:.2f}"] = dict(cover=s[np.arange(n), ye].mean(), size=s.sum(1).mean(), multi=(s.sum(1) > 1).mean())
    # threshold chosen on this rotation's validation fold only
    grid = np.round(np.arange(0.50, 0.0049, -0.005), 3)
    ok = [t for t in grid if sets_at(pve, t)[np.arange(len(ve)), ve].mean() >= TARGET]
    t_star = float(max(ok))
    s = sets_at(pe, t_star)
    r["val_chosen"] = dict(t=t_star, cover=s[np.arange(n), ye].mean(), size=s.sum(1).mean(),
                           multi=(s.sum(1) > 1).mean(),
                           val_cover=sets_at(pve, t_star)[np.arange(len(ve)), ve].mean())
    # second-choice cases: first choice differs from the label, second choice is the label
    sec = (~top1e) & (rank_e[:, 1] == ye)
    r["second_pairs"] = Counter(" / ".join(sorted((ELEMENTS[a], ELEMENTS[b]))) for a, b in
                                zip(rank_e[sec, 0], ye[sec]))
    r["counts"] = dict(top1=int(top1e.sum()), second=int(sec.sum()), neither=int((~top2e).sum()))
    # how sure the model is on the second-choice cases (gap between first and second probability)
    sp = np.sort(pe, 1)[:, ::-1]
    r["second_prob"] = dict(median_p1=float(np.median(sp[sec, 0])) if sec.any() else None,
                            median_p2=float(np.median(sp[sec, 1])) if sec.any() else None)
    return r


def summarise(rots):
    def ms(key, sub=None):
        v = np.array([(x[key] if sub is None else x[key][sub]) for x in rots], float) * 100
        return [round(float(v.mean()), 1), round(float(v.std(ddof=1)), 1)]
    out = {k: ms(k) for k in ("el_top1", "el_top2", "el_f1", "dm_top1", "dm_within1", "dm_top2", "dm_f1",
                               "both_top1", "both_el2_dm1")}
    for t in THRESHOLDS:
        key = f"t{t:.2f}"
        out[key] = dict(cover=ms(key, "cover"), multi=ms(key, "multi"),
                        size=round(float(np.mean([x[key]["size"] for x in rots])), 2))
    out["val_chosen"] = dict(t_per_rotation=[x["val_chosen"]["t"] for x in rots], cover=ms("val_chosen", "cover"),
                             multi=ms("val_chosen", "multi"),
                             size=round(float(np.mean([x["val_chosen"]["size"] for x in rots])), 2))
    out["el_top1_by_class"] = {e: round(100 * float(np.mean([x["el_top1_by_class"][e] for x in rots])), 1)
                               for e in ELEMENTS}
    out["el_top2_by_class"] = {e: round(100 * float(np.mean([x["el_top2_by_class"][e] for x in rots])), 1)
                               for e in ELEMENTS}
    pairs = Counter()
    for x in rots:
        pairs.update(x["second_pairs"])
    out["second_pairs"] = dict(pairs.most_common())
    out["counts"] = {k: int(sum(x["counts"][k] for x in rots)) for k in ("top1", "second", "neither")}
    out["n"] = int(sum(x["n"] for x in rots))
    out["second_prob_median"] = [round(float(np.median([x["second_prob"]["median_p1"] for x in rots])), 3),
                                 round(float(np.median([x["second_prob"]["median_p2"] for x in rots])), 3)]
    return out


def main():
    dirs = sys.argv[1].split(",")
    cp = json.load(open(sys.argv[2]))
    lab = {r["image_id"]: (int(r["element_index"]), int(r["damage_index"])) for r in csv.DictReader(open(sys.argv[3]))}
    out_path = sys.argv[4]
    arms = sys.argv[5:] or ["s_kd2", "real"]
    res = dict(chance=dict(el_top1=25.0, el_top2=50.0, dm_top1=33.3, dm_top2=66.7), arms={})
    for arm in arms:
        rots = [per_rotation(c, lab) for c in chosen(arm, dirs, cp["choices"])]
        res["arms"][arm] = summarise(rots)
        ids = [u for c in chosen(arm, dirs, cp["choices"]) for u in c["rt_ids"]]
        assert len(ids) == len(set(ids)) == 1704, len(ids)
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
