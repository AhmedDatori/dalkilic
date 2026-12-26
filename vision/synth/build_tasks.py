# Dalkılıç capstone, final vision round, synthetic-image job: 4,008 tasks, 4 same-class same-fold references each (seed 20261219). See vision/README.md.
"""Build tasks.csv: 334 synthetic-image tasks per class (4,008 in all), each with 4 reference photos of the same class
and the same fold, from different groups where possible, every photo used about equally often inside its cell.
Then self-test the file (exit code 1 on a failed test).

Usage: python build_tasks.py            (reads data/synth_v1/dl/split.csv, writes data/synth_v1/tasks.csv + tasks_selftest.json)
       python build_tasks.py --test-only
"""
import csv, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data" / "synth_v1"
SEED = 20261219
PER_CLASS = 334
PER_CLASS_PER_BATCH = 2
NREF = 4
ELEMENTS = ["Wall", "Beam", "Slab", "Column"]
LEVELS = ["Low", "Medium", "High"]
CLASSES = [(e, l) for e in ELEMENTS for l in LEVELS]
CODE = lambda e, l: e[0] + l[0]          # WH, BM, ...
FIELDS = ["task_id", "order", "batch", "element", "damage_level", "label_id", "fold"] + \
         [f"ref{i}_{k}" for i in range(1, NREF + 1) for k in ("id", "group", "source")] + ["framing_ref", "replaces"]


def framing_ref(task_id):
    """Which of the 4 references sets the camera distance and framing (1-4); its own RNG keyed by task id, so it
    does not change the reference choice."""
    return random.Random(f"{SEED}-{task_id}").randint(1, NREF)


def study():
    rows = [r for r in csv.DictReader(open(ROOT / "dl" / "split.csv")) if r["role"] == "subset" and not r["exclusion_reason"]]
    assert len(rows) == 1704
    return rows


def largest_remainder(total, weights):
    s = sum(weights.values())
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    left = total - sum(out.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:left]:
        out[k] += 1
    return out


def pick_sets(photos, k, rng, used_sets, use=None):
    """photos: list of (id, group, source). Return k reference sets of NREF photos."""
    use = use if use is not None else Counter()
    ngroups = len({p[1] for p in photos})
    distinct = ngroups >= NREF
    sets = []
    for _ in range(k):
        for attempt in range(200):
            # least-used first, fresh random order among equals for every task (= cycling through shuffled orders)
            # if the least-used photos only form sets already taken, let later attempts reach one level up
            jitter = 0.999 if attempt < 20 else 1.999
            order = sorted(photos, key=lambda p: use[p[0]] + jitter * rng.random())
            chosen, groups = [], set()
            for p in order:
                if distinct and p[1] in groups:
                    continue
                chosen.append(p); groups.add(p[1])
                if len(chosen) == NREF:
                    break
            key = frozenset(c[0] for c in chosen)
            if len(chosen) == NREF and key not in used_sets:
                break
        else:
            raise RuntimeError("could not find a new set")
        used_sets.add(key)
        for c in chosen:
            use[c[0]] += 1
        rng.shuffle(chosen)
        sets.append(chosen)
    return sets, distinct


def build():
    rng = random.Random(SEED)
    rows = study()
    cells = defaultdict(list)
    for r in rows:
        cells[(r["element"], r["damage_level"], int(r["fold"]))].append((r["image_id"], r["group"], r["source"]))
    for v in cells.values():
        v.sort()
    tasks_by_class = {}
    for (e, l) in CLASSES:
        per_fold = {f: len(cells[(e, l, f)]) for f in range(5)}
        share = largest_remainder(PER_CLASS, per_fold)
        tasks = []
        for f in range(5):
            sets, _ = pick_sets(cells[(e, l, f)], share[f], rng, set())
            for i, s in enumerate(sets, 1):
                t = {"task_id": f"syn_{CODE(e, l)}_f{f}_{i:04d}", "element": e, "damage_level": l,
                     "label_id": ELEMENTS.index(e) * 3 + LEVELS.index(l), "fold": f, "replaces": "",
                     "_pos": (i - 0.5) / share[f]}
                for j, (pid, g, src) in enumerate(s, 1):
                    t[f"ref{j}_id"], t[f"ref{j}_group"], t[f"ref{j}_source"] = pid, g, src
                t["framing_ref"] = framing_ref(t["task_id"])
                tasks.append(t)
        # interleave folds: order by relative position inside each fold
        tasks.sort(key=lambda t: (t["_pos"], t["fold"]))
        tasks_by_class[(e, l)] = tasks
    out, order = [], 0
    nb = PER_CLASS // PER_CLASS_PER_BATCH
    for b in range(nb):
        for slot in range(PER_CLASS_PER_BATCH):
            for c in CLASSES:
                t = tasks_by_class[c][b * PER_CLASS_PER_BATCH + slot]
                t["batch"], t["order"] = b, order
                order += 1
                out.append(t)
    with open(ROOT / "tasks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(out)
    print("wrote", len(out), "tasks in", nb, "batches")


def selftest():
    rows = study()
    by_id = {r["image_id"]: r for r in rows}
    tasks = list(csv.DictReader(open(ROOT / "tasks.csv")))
    res, ok = {}, True
    def check(name, cond, detail=""):
        nonlocal ok
        res[name] = {"pass": bool(cond), "detail": detail}
        ok &= bool(cond)
    bad = []
    for t in tasks:
        for i in range(1, NREF + 1):
            r = by_id.get(t[f"ref{i}_id"])
            if (r is None or r["element"] != t["element"] or r["damage_level"] != t["damage_level"]
                    or int(r["fold"]) != int(t["fold"]) or r["group"] != t[f"ref{i}_group"] or r["source"] != t[f"ref{i}_source"]):
                bad.append((t["task_id"], i))
    check("refs_are_study_photos_same_class_fold", not bad, f"{len(bad)} bad refs")
    check("ids_unique", len({t["task_id"] for t in tasks}) == len(tasks))
    check("framing_ref_1_to_4", all(t["framing_ref"] in "1234" and len(t["framing_ref"]) == 1 for t in tasks),
          dict(Counter(t["framing_ref"] for t in tasks)))
    pc = Counter((t["element"], t["damage_level"]) for t in tasks)
    check("334_per_class", all(pc[c] == PER_CLASS for c in CLASSES) and len(tasks) == 12 * PER_CLASS,
          {f"{e}/{l}": pc[(e, l)] for e, l in CLASSES})
    cells = defaultdict(list)
    for r in rows:
        cells[(r["element"], r["damage_level"], int(r["fold"]))].append(r)
    fold_ok, fold_detail = True, {}
    for (e, l) in CLASSES:
        want = largest_remainder(PER_CLASS, {f: len(cells[(e, l, f)]) for f in range(5)})
        got = Counter(int(t["fold"]) for t in tasks if (t["element"], t["damage_level"]) == (e, l))
        fold_detail[f"{e}/{l}"] = {"real": [len(cells[(e, l, f)]) for f in range(5)], "synthetic": [got[f] for f in range(5)]}
        fold_ok &= all(got[f] == want[f] for f in range(5))
    check("fold_shares_proportional_largest_remainder", fold_ok, fold_detail)
    sets = [frozenset(t[f"ref{i}_id"] for i in range(1, NREF + 1)) for t in tasks]
    check("no_repeated_set", len(set(sets)) == len(sets) and all(len(s) == NREF for s in sets))
    # group rule and use counts per cell
    use = Counter(t[f"ref{i}_id"] for t in tasks for i in range(1, NREF + 1))
    grp_bad, spread = 0, {}
    spread_ok = True
    for key, ph in cells.items():
        e, l, f = key
        ct = [t for t in tasks if (t["element"], t["damage_level"], int(t["fold"])) == key]
        groups = Counter(r["group"] for r in ph)
        if len(groups) >= NREF:
            grp_bad += sum(1 for t in ct if len({t[f"ref{i}_group"] for i in range(1, NREF + 1)}) < NREF)
        u = [use[r["image_id"]] for r in ph]
        # photos in a group that is too big for its fair share are capped by the group rule (one per task)
        k = len(ct); fair = NREF * k / len(ph)
        capped = {g for g, n in groups.items() if len(groups) >= NREF and n * fair >= k - 1e-9}
        u_free = [use[r["image_id"]] for r in ph if r["group"] not in capped]
        s_free = (max(u_free) - min(u_free)) if u_free else 0
        spread[f"{e}/{l}/f{f}"] = {"photos": len(ph), "groups": len(groups), "tasks": k, "min_use": min(u), "max_use": max(u),
                                   "spread_outside_capped_groups": s_free, "capped_groups": {g: groups[g] for g in capped}}
        spread_ok &= s_free <= 1
    check("distinct_groups_where_cell_has_4plus_groups", grp_bad == 0, f"{grp_bad} tasks break it")
    check("use_counts_within_1_where_group_rule_allows", spread_ok, spread)
    bc = defaultdict(Counter)
    for t in tasks:
        bc[int(t["batch"])][(t["element"], t["damage_level"])] += 1
    check("batches_class_balanced", all(set(c.values()) == {PER_CLASS_PER_BATCH} and len(c) == 12 for c in bc.values()),
          f"{len(bc)} batches")
    # prefix balance: every prefix of the order is balanced within one
    seen, worst = Counter(), 0
    for t in sorted(tasks, key=lambda t: int(t["order"])):
        seen[(t["element"], t["damage_level"])] += 1
        worst = max(worst, max(seen.values()) - min(seen[c] for c in CLASSES))
    check("every_prefix_balanced_within_1", worst <= 1, f"worst gap {worst}")
    json.dump({"all_pass": ok, "tests": res}, open(ROOT / "tasks_selftest.json", "w"), indent=1)
    for k, v in res.items():
        print(("PASS " if v["pass"] else "FAIL ") + k, "" if isinstance(v["detail"], dict) else v["detail"])
    return ok


if __name__ == "__main__":
    if "--test-only" not in sys.argv:
        build()
    sys.exit(0 if selftest() else 1)
