#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 7 (20 Dec 2026): label table of the 4,008 synthetic images with their reference folds. See vision/README.md.
"""Phase 7, step 0 (light work, no GPU): the label table of the synthetic images for the Colab VM.

    python3 clean_cv/p7_prepare.py MANIFEST_CSV SPLIT_CSV SYNTH_ROOT OUT_DIR

MANIFEST_CSV  synthetic_manifest.csv of the finished synthetic set
SPLIT_CSV     the study's split.csv (role, group and fold of every real photo)
SYNTH_ROOT    folder that holds the manifest's files (images/<element>/<level>/<id>.webp)

Writes OUT_DIR/synth_labels.csv: image_id, relative_path (under synth/ on the VM), labels, fold (= the fold of the
four real reference photos), reference ids and groups. Writes OUT_DIR/p7_design.json with the counts per rotation.
Stops if a synthetic image is missing, has a reference outside its fold or of another class, or a wrong label id.
"""
import csv
import json
import os
import sys
from collections import Counter

ELEMENTS = ["Wall", "Beam", "Slab", "Column"]
LEVELS = ["Low", "Medium", "High"]

manifest, split_csv, root, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
split = {r["image_id"]: r for r in csv.DictReader(open(split_csv, newline=""))}
man = list(csv.DictReader(open(manifest, newline="")))

assert len(man) == 4008 and len({r["id"] for r in man}) == 4008, len(man)
cls = Counter((r["element"], r["damage_level"]) for r in man)
assert len(cls) == 12 and set(cls.values()) == {334}, cls
rows, used = [], Counter()
for r in man:
    ei, di, fold = ELEMENTS.index(r["element"]), LEVELS.index(r["damage_level"]), int(r["fold_of_references"])
    assert int(r["label_id"]) == ei * 3 + di, r["id"]
    assert r["file"].startswith("images/") and os.path.getsize(os.path.join(root, r["file"])) > 1000, r["id"]
    refs = [r[f"ref{k}_id"] for k in (1, 2, 3, 4)]
    groups = [r[f"ref{k}_group"] for k in (1, 2, 3, 4)]
    assert len(set(refs)) == 4 and len(set(groups)) == 4, r["id"]
    for u, g in zip(refs, groups):
        s = split[u]
        assert s["role"] == "subset" and int(s["fold"]) == fold and s["group"] == g, (r["id"], u)
        assert (int(s["element_index"]), int(s["damage_index"])) == (ei, di), (r["id"], u)
        used[u] += 1
    rows.append(dict(image_id=r["id"], relative_path="synth/" + r["file"], element=r["element"],
                     damage_level=r["damage_level"], element_index=ei, damage_index=di, label_id=ei * 3 + di, fold=fold,
                     ref_ids="|".join(refs), ref_groups="|".join(groups)))
with open(os.path.join(out, "synth_labels.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

real = [r for r in split.values() if r["role"] == "subset"]
assert len(real) == 1704
# no scene (group) of the real set crosses folds, so a fold of references is a fold of scenes
gf = {}
for r in real:
    assert gf.setdefault(r["group"], r["fold"]) == r["fold"], r["group"]
design = dict(n_synth=len(rows), n_real=len(real), real_photos_used_as_reference=len(used),
              times_a_real_photo_is_used=dict(min=min(used.values()), max=max(used.values())),
              synth_per_fold=dict(sorted(Counter(r["fold"] for r in rows).items())),
              real_per_fold=dict(sorted(Counter(int(r["fold"]) for r in real).items())), rotations=[])
for rot in range(5):
    val_f, test_f = (rot + 1) % 5, rot
    st = [r for r in rows if r["fold"] not in (val_f, test_f)]
    rt = [r for r in real if int(r["fold"]) not in (val_f, test_f)]
    # the check that matters: no synthetic training image was made from a photo of the test or validation fold
    for r in st:
        assert all(int(split[u]["fold"]) not in (val_f, test_f) for u in r["ref_ids"].split("|")), r["image_id"]
    per_class_real = Counter((r["element"], r["damage_level"]) for r in rt)
    per_class_synth = Counter((r["element"], r["damage_level"]) for r in st)
    assert all(per_class_real[c] <= per_class_synth[c] for c in per_class_real)
    design["rotations"].append(dict(
        rotation=rot, test_fold=test_f, val_fold=val_f, train_synth=len(st), train_real=len(rt), train_synthm=len(rt),
        real_train_per_class=[min(per_class_real.values()), max(per_class_real.values())],
        synth_train_per_class=[min(per_class_synth.values()), max(per_class_synth.values())],
        val_real=sum(int(r["fold"]) == val_f for r in real), val_synth=sum(r["fold"] == val_f for r in rows),
        test_real=sum(int(r["fold"]) == test_f for r in real), test_synth=sum(r["fold"] == test_f for r in rows)))
json.dump(design, open(os.path.join(out, "p7_design.json"), "w"), indent=1)
print(json.dumps(design, indent=1))
print("all checks passed:", len(rows), "synthetic images,", len(used), "real photos used as references")
