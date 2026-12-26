# Dalkılıç capstone, final vision round, phase 2: balanced subset (142 per class) and five group folds -> split.csv. See vision/README.md.
"""Phase 2: balanced subset and five folds. No neural network.

Inputs (in /content/data/):
  labels.csv              the frozen table of 2,373 accepted photos
  catalogue.csv           image_id, title, url (from the labelling site's catalogue, read only)
  exclusions.csv          photos set aside in phase 1 (image_id, reason, ...)
  group_pairs.csv         pairs of related photos (same scene) that must share a fold (image_a, image_b, why)
Outputs (in /content/exp/02_splits/):
  split.csv               one row per photo: role (subset / reserve / excluded), group, fold
  split_report.json       counts, the seeds tried, evenness of the chosen folds

Rules fixed in the plan: n = size of the smallest class after exclusions; n per class by a seeded random draw inside each
class (seed 20261218); groups = building / specimen IDs + same document + related pairs; StratifiedGroupKFold over the
12-class label, several seeds tried, the most even kept (judged on evenness only, never on model results).
Rotation r: test = fold r, validation = fold (r+1) mod 5, train = the other three.
"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/data")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/content/exp/02_splits")
SEED = 20261218
K = 5


class DSU:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def site_key(row, cat):
    """Building / specimen / document key from the catalogue, or None."""
    src, title, url = row["source"], cat.get("title", ""), cat.get("url", "")
    if src == "dch_aci133_turkey2023":
        m = re.search(r"Group [A-Z]+/(.+)$", title)
        if m:
            parts = m.group(1).split("/")
            for seg in reversed(parts):          # the most specific building code, e.g. RL30-33/RL33 -> RL33
                b = re.match(r"([A-Z]{1,3}\d+[A-Z]?)\b", seg.strip())
                if b:
                    return "tr2023:" + b.group(1)
            return "tr2023:" + parts[0].split()[0]
    if src == "dch_haiti2010":
        m = re.search(r"RC building (.+)$", title)
        if m:
            return "haiti:" + m.group(1).strip()
    if src.startswith("EPFL"):
        m = re.match(r"(LAP_[A-Z0-9]+)", title)
        if m:
            return "epfl:" + m.group(1)
    if src == "dch_nepal2015":
        m = re.search(r"/files/(\d+/\d+)", title)
        if m:
            return "nepal:" + m.group(1)
    if src in ("condition_reports", "bridge_reports", "paper_figures", "repair_case_studies", "eng_blogs", "inspectapedia"):
        if url:
            return "doc:" + url.split("#")[0]
    if src in ("openverse/flickr", "Flickr"):
        m = re.search(r"flickr\.com/photos/([^/]+)/", url)
        if m:
            return "flickr:" + m.group(1)
    if src == "rdl_malatya2023":
        return "malatya2023"   # ten previews from one damage assessment; buildings not given
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(DATA / "labels.csv")))
    cat = {r["image_id"]: r for r in csv.DictReader(open(DATA / "catalogue.csv"))}
    excl = {r["image_id"]: r["reason"] for r in csv.DictReader(open(DATA / "exclusions.csv"))}
    pairs = list(csv.DictReader(open(DATA / "group_pairs.csv")))

    # 1. balanced draw inside each class
    kept = [r for r in rows if r["image_id"] not in excl]
    by_class = collections.defaultdict(list)
    for r in kept:
        by_class[int(r["label_id"])].append(r)
    n = min(len(v) for v in by_class.values())
    rng = np.random.default_rng(SEED)
    subset = set()
    for lab in sorted(by_class):
        members = sorted(by_class[lab], key=lambda r: r["image_id"])
        pick = rng.choice(len(members), size=n, replace=False)
        subset.update(members[i]["image_id"] for i in pick)

    # 2. groups over ALL photos (so a reserve photo can still tie two subset photos together)
    ids = [r["image_id"] for r in rows]
    dsu = DSU(ids)
    keys = {}
    for r in rows:
        k = site_key(r, cat.get(r["image_id"], {}))
        if k:
            keys.setdefault(k, []).append(r["image_id"])
    for members in keys.values():
        for m in members[1:]:
            dsu.union(members[0], m)
    for p in pairs:
        if p["image_a"] in dsu.p and p["image_b"] in dsu.p:
            dsu.union(p["image_a"], p["image_b"])
    group = {i: dsu.find(i) for i in ids}

    # 3. folds on the subset
    from sklearn.model_selection import StratifiedGroupKFold
    sub = [r for r in rows if r["image_id"] in subset]
    y = np.array([int(r["label_id"]) for r in sub])
    g = np.array([group[r["image_id"]] for r in sub])
    tried = []
    best = None
    for seed in range(20):
        sgk = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=seed)
        fold = np.zeros(len(sub), dtype=int)
        for f, (_, te) in enumerate(sgk.split(np.zeros(len(sub)), y, g)):
            fold[te] = f
        counts = np.array([[np.sum((fold == f) & (y == c)) for c in range(12)] for f in range(K)])
        target = n / K
        dev = float(np.abs(counts - target).max())
        size_spread = int(counts.sum(1).max() - counts.sum(1).min())
        tried.append(dict(seed=seed, max_class_deviation=dev, fold_size_spread=size_spread))
        score = (dev, size_spread)
        if best is None or score < best[0]:
            best = (score, seed, fold, counts)
    (_, seed, fold, counts) = best
    fold_of = {r["image_id"]: int(f) for r, f in zip(sub, fold)}

    with open(OUT / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "relative_path", "element", "damage_level", "element_index", "damage_index", "label_id",
                    "source", "accepted_by", "role", "group", "group_size_all", "fold", "exclusion_reason"])
        gsize = collections.Counter(group.values())
        for r in rows:
            uid = r["image_id"]
            role = "excluded" if uid in excl else ("subset" if uid in subset else "reserve")
            w.writerow([uid, r["relative_path"], r["element"], r["damage_level"], r["element_index"], r["damage_index"],
                        r["label_id"], r["source"], r["accepted_by"], role, group[uid], gsize[group[uid]],
                        fold_of.get(uid, -1), excl.get(uid, "")])

    sub_groups = collections.Counter(group[r["image_id"]] for r in sub)
    report = dict(
        n_per_class=n, subset_size=len(sub), excluded=len(excl), reserve=len(kept) - len(sub), seed_draw=SEED,
        class_sizes_after_exclusion={str(k): len(v) for k, v in sorted(by_class.items())},
        fold_seed_chosen=seed, seeds_tried=tried,
        fold_sizes=counts.sum(1).tolist(), fold_class_counts=counts.tolist(),
        groups_in_subset=len(sub_groups), photos_in_multi_photo_groups=int(sum(v for v in sub_groups.values() if v > 1)),
        largest_groups=[(k, v) for k, v in sub_groups.most_common(10)],
        site_keys=len(keys), related_pairs=len(pairs),
        rotations=[dict(rotation=r, test=r, val=(r + 1) % K, train=[f for f in range(K) if f not in (r, (r + 1) % K)]) for r in range(K)],
    )
    # check: no group crosses folds
    gf = collections.defaultdict(set)
    for r, f in zip(sub, fold):
        gf[group[r["image_id"]]].add(int(f))
    report["groups_crossing_folds"] = sum(len(v) > 1 for v in gf.values())
    json.dump(report, open(OUT / "split_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "seeds_tried"}, indent=1))


if __name__ == "__main__":
    main()
