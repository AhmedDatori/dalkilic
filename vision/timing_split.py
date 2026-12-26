# Dalkılıç capstone, final vision round, phase 3: throw-away random split used only to time one fine-tuning run (no results). See vision/README.md.
"""Throw-away split for timing one fine-tuning run before the real folds exist (random, 150 per class). Not used for results."""
import csv, numpy as np, collections
rows = list(csv.DictReader(open("/content/data/labels.csv")))
rng = np.random.default_rng(0)
by = collections.defaultdict(list)
for r in rows: by[r["label_id"]].append(r)
with open("/content/exp/timing_split.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image_id", "role", "fold"])
    sub = set()
    for k, v in by.items():
        for i in rng.choice(len(v), 150, replace=False): sub.add(v[i]["image_id"])
    for r in rows:
        w.writerow([r["image_id"], "subset" if r["image_id"] in sub else "reserve", int(rng.integers(5)) if r["image_id"] in sub else -1])
