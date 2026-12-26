# Dalkılıç capstone, final vision round, phase 4 extra: do the models make the same mistakes on the same photos?. See vision/README.md.
"""Phase 4 extra: do the models make the same mistakes on the same photos?

Reads predictions_selected.csv (one test prediction per photo, model and regime) and compares the fine-tuned
both-heads models photo by photo. Writes error_overlap.json (percentages of the 1,704 study photos unless noted).

    python p4_overlap.py RESULTS_DIR
"""
import collections
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

LEADERS = ["dinov3_s", "dinov3_splus", "eupe_s", "siglino_30m"]
REGIME = "C fine-tune, both heads"


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe)


def main(res_dir):
    res_dir = Path(res_dir)
    rows = [r for r in csv.DictReader(open(res_dir / "predictions_selected.csv")) if r["regime"] == REGIME]
    models = sorted(set(r["model"] for r in rows))
    ids = sorted(set(r["image_id"] for r in rows))
    pos = {u: i for i, u in enumerate(ids)}
    n = len(ids)
    out = dict(regime=REGIME, photos=n, models=models, leaders=LEADERS)
    for col, name in (("element", "element"), ("damage", "damage")):
        truth = np.empty(n, dtype=object)
        pred = {m: np.empty(n, dtype=object) for m in models}
        for r in rows:
            truth[pos[r["image_id"]]] = r[f"{col}_true"]
            pred[r["model"]][pos[r["image_id"]]] = r[f"{col}_pred"]
        assert all(v is not None for v in truth) and all(v is not None for m in models for v in pred[m])
        ok = {m: pred[m] == truth for m in models}
        pairs = list(itertools.combinations(LEADERS, 2))
        agree = [100 * float((pred[a] == pred[b]).mean()) for a, b in pairs]
        n_right = np.stack([ok[m] for m in LEADERS]).sum(0)
        all_wrong = n_right == 0
        same_answer = np.all(np.stack([pred[m] for m in LEADERS]) == pred[LEADERS[0]], axis=0)
        n_right_all = np.stack([ok[m] for m in models]).sum(0)
        first = LEADERS[0]
        others_wrong = np.stack([~ok[m] for m in LEADERS[1:]]).sum(0)
        d = dict(
            leader_accuracy={m: round(100 * float(ok[m].mean()), 1) for m in LEADERS},
            leaders_agree_with_each_other=dict(mean=round(float(np.mean(agree)), 1), min=round(min(agree), 1),
                                               max=round(max(agree), 1)),
            kappa_between_leaders=round(float(np.mean([kappa(pred[a], pred[b]) for a, b in pairs])), 2),
            kappa_leader_vs_label=round(float(np.mean([kappa(pred[m], truth) for m in LEADERS])), 2),
            leaders_right_count_share={str(c): round(100 * float((n_right == c).mean()), 1) for c in range(5)},
            all_four_wrong=round(100 * float(all_wrong.mean()), 1),
            all_four_wrong_photos=int(all_wrong.sum()),
            all_four_wrong_with_the_same_answer_share=round(100 * float((all_wrong & same_answer).sum()) / max(1, int(all_wrong.sum())), 1),
            all_four_wrong_if_errors_were_independent=round(100 * float(np.prod([1 - ok[m].mean() for m in LEADERS])), 1),
            at_least_one_of_four_right=round(100 * float((n_right > 0).mean()), 1),
            first_leader_errors=int((~ok[first]).sum()),
            first_leader_errors_shared_by_2_or_more_of_the_other_3=round(100 * float(((~ok[first]) & (others_wrong >= 2)).sum()) / int((~ok[first]).sum()), 1),
            no_model_of_all_right=dict(photos=int((n_right_all == 0).sum()), share=round(100 * float((n_right_all == 0).mean()), 1)),
            every_model_right=dict(photos=int((n_right_all == len(models)).sum()), share=round(100 * float((n_right_all == len(models)).mean()), 1)),
            unanimous_wrong_answers={f"{t} -> {p}": c for (t, p), c in collections.Counter(
                (truth[i], pred[first][i]) for i in np.where(all_wrong & same_answer)[0]).most_common()},
            photos_no_model_gets_right=[ids[i] for i in np.where(n_right_all == 0)[0]],
        )
        if col == "damage":
            lv = {"Low": 0, "Medium": 1, "High": 2}
            dist = np.array([abs(lv[a] - lv[b]) for a, b in zip(pred[first], truth)])
            d["first_leader_one_level_off"] = round(100 * float((dist == 1).mean()), 1)
            d["first_leader_two_levels_off"] = round(100 * float((dist == 2).mean()), 1)
        out[name] = d
    json.dump(out, open(res_dir / "error_overlap.json", "w"), indent=1)
    for name in ("element", "damage"):
        d = {k: v for k, v in out[name].items() if k != "photos_no_model_gets_right"}
        print(name, json.dumps(d, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
