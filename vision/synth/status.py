# Dalkılıç capstone, final vision round, synthetic-image job: gates that accept or reject each image (prompt, references, identical files). See vision/README.md.
"""Recompute the whole job state from disk (nothing cached).

A task is DONE when some packet holds out/<id>.png that opens, is >= 768 px on the short side, and out/<id>.json
says pass == true. Otherwise, if it was in a finished packet, it is FAILED (with the attempt count); else PENDING
or RUNNING (in a packet whose launch row is still running).

Usage: python status.py [--json]    prints a summary; with --json writes data/synth_v1/status.json too
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from common import ROOT, BATCHES, all_tasks, launches

MIN_SHORT = 768


def md5(path):
    import hashlib
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def scan():
    """Return {task_id: [records]} with one record per packet that tried the task.
    Records from packets marked 'invalid' are ignored entirely. A PNG whose bytes equal another task's PNG is never
    done (a worker once copied one image to many tasks)."""
    L = {r["packet"]: r for r in launches()}
    seen = defaultdict(list)
    hashes = defaultdict(set)
    for pk in sorted(BATCHES.glob("*")):
        lr = L.get(pk.name, {})
        if lr.get("state") == "invalid":
            continue
        # our own copy of the packet's task list (a worker could overwrite the one in its folder)
        tj = ROOT / "packets" / f"{pk.name}.json"
        if not tj.exists():
            continue
        ptasks = {t["task_id"]: t for t in json.load(open(tj))["tasks"]}
        # independent evidence from the worker's own session log (prompt, reference files and saved file of every image
        # call; one JSON file per packet, made by a script that is not in the repository), when it has been built
        evf = ROOT / "evidence" / f"{pk.name}.json"
        ev = json.load(open(evf))["tasks"] if evf.exists() else None
        for tid, pt in ptasks.items():
            png, js = pk / "out" / f"{tid}.png", pk / "out" / f"{tid}.json"
            e = (ev or {}).get(tid)
            if e and e.get("good") and e.get("refiled"):
                png, js = Path(e["true_png"]), Path(e["true_png_record"])
            rec = {"packet": pk.name,
                   "effort": lr.get("effort", ""),
                   "procedure": "lean" if "lean" in lr.get("note", "") else "normal",
                   "launch_state": lr.get("state", "not launched"), "png": str(png), "json": str(js)}
            meta = None
            if js.exists():
                try:
                    meta = json.load(open(js))
                except Exception as ex:
                    rec["error"] = f"bad json: {ex}"
            rec["meta"] = meta
            ok_img = False
            if png.exists():
                try:
                    with Image.open(png) as im:
                        im.verify()
                    with Image.open(png) as im:
                        rec["w"], rec["h"] = im.size
                    ok_img = min(rec["w"], rec["h"]) >= MIN_SHORT
                    if not ok_img:
                        rec["error"] = f"too small {rec['w']}x{rec['h']}"
                except Exception as ex:
                    rec["error"] = f"png does not open: {ex}"
            rec["done"] = bool(ok_img and meta and meta.get("pass") is True)
            # the record must show the task's own prompt: it names the element and the damage level
            # (p0055 and p0058 recorded one generic prompt for every task)
            if rec["done"]:
                said = str(meta.get("prompt") or "").lower()
                if pt.get("element", "").lower() not in said or pt.get("damage_level", "").lower() not in said:
                    rec["done"] = False
                    rec["error"] = "recorded prompt is not the task's own prompt (no element or damage level)"
            # the session log is the stronger evidence: the image must have been made with this task's own prompt
            # and its own 4 references (p0053 and p0101 saved images under other tasks' names); with it, the
            # prompt shown is the one really passed to the tool
            if ev is not None:
                rec["verified_by_session_log"] = bool(e and e.get("good"))
                if not rec["verified_by_session_log"]:
                    if rec["done"] or rec.get("error", "").startswith("recorded prompt"):
                        rec["error"] = "session log: no image made with this task's own prompt and references"
                    rec["done"] = False
                elif ok_img and meta and meta.get("pass") is True:
                    rec["done"] = True
                    rec.pop("error", None)
                    rec["meta"] = dict(meta, prompt=e["prompt"])
                    rec["framing_used"] = e.get("framing_used")
                    rec["prompt_equals_task_prompt"] = e.get("prompt_equals_task_prompt")
                    rec["refs_sha256_ok"] = e.get("refs_sha256_ok")
                    if e.get("refiled"):
                        rec["refiled_from"] = Path(e["true_png"]).stem
            if ok_img and (ev is None or rec.get("verified_by_session_log")):   # a file only counts for the task it was made for
                rec["md5"] = md5(png)
                hashes[rec["md5"]].add(tid)
            seen[tid].append(rec)
    for tid, recs in seen.items():
        for rec in recs:
            if rec.get("md5") and len(hashes[rec["md5"]]) > 1:
                rec["done"] = False
                rec["error"] = "identical file used for several tasks"
    return seen


def compute():
    """States: done | running | retry (failed once, or output missing) | failed (failed twice: replaced by a new task)
    | pending. A 'try' is a worker record saying pass == false (or an unusable file) in a finished packet. A task
    whose packet ended without any record for it (stopped early) is simply queued again; after 3 such misses it
    counts as one try."""
    tasks = all_tasks()
    seen = scan()
    rows = []
    for t in tasks:
        recs = seen.get(t["task_id"], [])
        done = [r for r in recs if r["done"]]
        ended = [r for r in recs if r["launch_state"] not in ("running", "not launched", "prepared", "withdrawn", "invalid")]
        tries = sum(1 for r in ended if r["meta"] is not None or "error" in r)
        misses = sum(1 for r in ended if r["meta"] is None and "error" not in r)
        tries += misses // 3
        if done:
            st = "done"
        elif any(r["launch_state"] in ("running", "prepared") for r in recs):
            st = "running"
        elif tries >= 2:
            st = "failed"
        elif ended:
            st = "retry"
        else:
            st = "pending"
        rows.append({"task_id": t["task_id"], "class": t["element"] + "/" + t["damage_level"], "fold": t["fold"],
                     "order": int(t["order"]), "state": st, "tries": tries, "misses": misses,
                     "replaces": t.get("replaces", ""),
                     "record": (done[-1] if done else (recs[-1] if recs else None))})
    return rows


def summary(rows):
    by_state = Counter(r["state"] for r in rows)
    by_class = defaultdict(Counter)
    for r in rows:
        by_class[r["class"]][r["state"]] += 1
    return {"states": dict(by_state), "per_class": {k: dict(v) for k, v in sorted(by_class.items())}}


if __name__ == "__main__":
    rows = compute()
    s = summary(rows)
    print("states:", s["states"])
    for k, v in s["per_class"].items():
        print(f"  {k:14s} done {v.get('done',0):4d}  failed {v.get('failed',0):3d}  retry {v.get('retry',0):3d}  running {v.get('running',0):3d}  pending {v.get('pending',0):4d}")
    if "--json" in sys.argv:
        json.dump({"summary": s, "tasks": [{k: v for k, v in r.items() if k != 'record'} for r in rows]},
                  open(ROOT / "status.json", "w"), indent=0)
