# Dalkılıç capstone, final vision round, synthetic-image job: final dataset folder, manifest (CSV and Excel), contact sheets. See vision/README.md.
"""Checks, training copies, manifest (xlsx + csv) and contact sheets, all from disk.

  python build_outputs.py                 everything for the tasks that are done
  python build_outputs.py --sheet-only IDS  one contact sheet (sheets/custom.jpg) for the given task ids

Outputs in data/synth_v1/final/: images/<element>/<level>/<id>.webp (WebP q80, long side <= 1280),
originals/<element>/<level>/<id>.png, synthetic_manifest.xlsx, synthetic_manifest.csv, sheets/*.jpg, checks.json
"""
import csv, json, os, random, shutil, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import imagehash
from PIL import Image, ImageDraw, ImageFont, ImageOps
from common import ROOT, ELEMENTS, LEVELS, MODEL, EFFORT, all_tasks
import status

FINAL = ROOT / "final"
NEAR_COPY = 10        # pHash Hamming distance (of 64 bits) at or below which a result is flagged as a near-copy
DUP = 6               # same, between two synthetic images
_hash_cache = {}


def phashes(path):
    if path not in _hash_cache:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            _hash_cache[path] = (imagehash.phash(im), imagehash.phash(ImageOps.mirror(im)))
    return _hash_cache[path]


def real_path(e, l, pid):
    return str(ROOT / "real" / "images" / e.lower() / l.lower() / f"{pid}.webp")


def font(sz):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def contact_sheet(items, out, title, cell=300):
    """items: list of (synthetic png, [4 ref paths], caption)."""
    pad, head = 8, 40
    W = 5 * (cell + pad) + pad
    H = head + len(items) * (cell + 26 + pad) + pad
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    d.text((pad, 8), title, fill="black", font=font(20))
    y = head
    for png, refs, cap in items:
        for i, p in enumerate([png] + refs):
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB"); im.thumbnail((cell, cell))
                x = pad + i * (cell + pad)
                sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
            if i == 0:
                d.rectangle([x - 3, y - 3, x + cell + 2, y + cell + 2], outline=(200, 30, 30), width=3)
        d.text((pad, y + cell + 4), cap + "   |   red = synthetic, then its 4 references", fill="black", font=font(14))
        y += cell + 26 + pad
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    return out


def packet_task(packet, tid):
    p = ROOT / "packets" / f"{packet}.json"
    for x in json.load(open(p))["tasks"]:
        if x["task_id"] == tid:
            return x
    return {}


def main():
    rows = status.compute()
    tmap = {t["task_id"]: t for t in all_tasks()}
    done = [r for r in rows if r["state"] == "done"]
    man, checks = [], {"near_copy_threshold": NEAR_COPY, "dup_threshold": DUP, "flags": []}
    syn_hash = {}
    src_path = ROOT / "final_sources.json"     # task -> md5 of the image its copies were made from
    sources = json.load(open(src_path)) if src_path.exists() else {}
    for r in sorted(done, key=lambda r: r["order"]):
        t, rec = tmap[r["task_id"]], r["record"]
        m = rec["meta"]; e, l = t["element"], t["damage_level"]
        png = Path(rec["png"])
        h, hm = phashes(str(png))
        syn_hash[r["task_id"]] = h
        dists = []
        for i in range(1, 5):
            rh, _ = phashes(real_path(e, l, t[f"ref{i}_id"]))
            dists.append(min(h - rh, hm - rh))
        near = min(dists)
        # copies
        orig = FINAL / "originals" / e.lower() / l.lower() / f"{t['task_id']}.png"
        web = FINAL / "images" / e.lower() / l.lower() / f"{t['task_id']}.webp"
        # rewrite the copies whenever the source image changed (a re-filed task gets its new image)
        src = rec.get("md5") or status.md5(png)
        if t["task_id"] not in sources and orig.exists():
            sources[t["task_id"]] = status.md5(orig)      # first run: what the existing copy was made from
        if sources.get(t["task_id"]) != src:
            for f in (orig, web):
                if f.exists():
                    f.unlink()
        sources[t["task_id"]] = src
        if not orig.exists():
            orig.parent.mkdir(parents=True, exist_ok=True)
            # a hard link to the accepted batch file: same bytes, no second copy on the disk.
            # Safe because an original is never rewritten in place: it is unlinked above when its source changes.
            try:
                os.link(png, orig)
            except OSError:
                shutil.copy2(png, orig)
        if not web.exists():
            web.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(png) as im:
                im = im.convert("RGB"); im.thumbnail((1280, 1280), Image.LANCZOS); im.save(web, "WEBP", quality=80)
        pt = packet_task(rec["packet"], t["task_id"])
        notes = []
        if not pt.get("framing_ref"):
            notes.append("made with the pilot prompt (no framing reference)")
        se, sl = str(m.get("seen_element", "")).strip().lower(), str(m.get("seen_level", "")).strip().lower()
        if not se.startswith(e.lower()) or not sl.startswith(l.lower()):
            notes.append(f"reading differs from class: worker saw {m.get('seen_element')}/{m.get('seen_level')}")
            checks["flags"].append({"task_id": t["task_id"], "kind": "reading_mismatch", "effort": rec.get("effort"),
                                    "seen": f"{m.get('seen_element')}/{m.get('seen_level')}"})
        if near <= NEAR_COPY:
            notes.append(f"near-copy flag: pHash distance {near} to a reference")
            checks["flags"].append({"task_id": t["task_id"], "kind": "near_copy", "distance": near})
        if t.get("replaces"):
            notes.append(f"replaces {t['replaces']}")
        if rec.get("refiled_from"):
            notes.append(f"saved by the worker under {rec['refiled_from']}; session log shows it was made with this "
                         "task's prompt and references, so it is filed here (worker readings belong to the other task)")
        if rec.get("framing_used") and pt.get("framing_ref") and str(rec["framing_used"]) != str(pt["framing_ref"]):
            notes.append(f"worker used framing reference {rec['framing_used']} instead of {pt['framing_ref']}")
        if "before usage limit" in str(m.get("notes", "")):
            # p0164 (19 Dec): the worker stopped early and wrote the readings from the task id, without looking
            # ("not checked" in copy_of_reference alone is normal: the lean procedure never opens the references)
            notes.append("worker did not look at this image (readings copied from the task, not seen)")
        if m.get("notes"):
            notes.append("worker: " + str(m["notes"]))
        man.append({
            "id": t["task_id"], "file": f"images/{e.lower()}/{l.lower()}/{t['task_id']}.webp",
            "original": f"originals/{e.lower()}/{l.lower()}/{t['task_id']}.png",
            "element": e, "damage_level": l, "label_id": ELEMENTS.index(e) * 3 + LEVELS.index(l),
            "fold_of_references": int(t["fold"]),
            **{f"ref{i}_{k}": t[f"ref{i}_{k}"] for i in range(1, 5) for k in ("id", "source", "group")},
            "framing_reference": (f"ref{pt['framing_ref']} = {pt['framing_ref_id']}" if pt.get("framing_ref") else "none"),
            "framing_reference_used": (f"ref{rec['framing_used']}" if rec.get("framing_used") else
                                       ("none in prompt" if rec.get("verified_by_session_log") else "")),
            "prompt_equals_task_prompt": rec.get("prompt_equals_task_prompt", ""),
            "refs_sha256_match": rec.get("refs_sha256_ok", ""),
            "worker_framing_seen": m.get("framing_seen"), "worker_framing_matches": m.get("framing_matches_reference"),
            "prompt": m.get("prompt", ""), "verified_by_session_log": rec.get("verified_by_session_log", ""), "generator_model": MODEL, "reasoning_effort": rec.get("effort") or EFFORT,
            "procedure": rec.get("procedure", "normal"),
            "packet": rec["packet"],
            "finished": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(m.get("finished") or png.stat().st_mtime))),
            "seconds": m.get("seconds"), "width": rec.get("w"), "height": rec.get("h"),
            "references_given_as": m.get("references_given_as", ""),
            "worker_seen_element": m.get("seen_element"), "worker_seen_level": m.get("seen_level"),
            "worker_is_photograph": m.get("is_photograph"), "worker_artefacts": m.get("artefacts"),
            "worker_copy_check": m.get("copy_of_reference"), "pass": m.get("pass"),
            "phash_nearest_reference": near, "attempt": m.get("attempts", 1), "notes": "; ".join(notes),
        })
    # duplicates among synthetic images
    ids = list(syn_hash)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            dd = syn_hash[ids[i]] - syn_hash[ids[j]]
            if dd <= DUP:
                checks["flags"].append({"task_id": ids[i], "other": ids[j], "kind": "synthetic_duplicate", "distance": dd})
                for row in man:
                    if row["id"] in (ids[i], ids[j]):
                        o = ids[j] if row["id"] == ids[i] else ids[i]
                        row["notes"] = (row["notes"] + "; " if row["notes"] else "") + f"possible duplicate of {o} (pHash {dd})"
    FINAL.mkdir(exist_ok=True)
    # copies of tasks that are no longer done (or no longer exist) leave the final folder; kept aside locally
    keep = {row["file"] for row in man} | {row["original"] for row in man}
    for sub in ("images", "originals"):
        for f in (FINAL / sub).rglob("*"):
            rel = str(f.relative_to(FINAL))
            if f.is_file() and rel not in keep:
                dst = ROOT / "final_superseded_local" / rel
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(f), dst)
                sources.pop(f.stem, None)
    json.dump(sources, open(src_path, "w"))
    if man:
        with open(FINAL / "synthetic_manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(man[0].keys())); w.writeheader(); w.writerows(man)
    write_xlsx(man, rows)
    # failures list for the record
    failed = [{"task_id": r["task_id"], "class": r["class"], "fold": r["fold"], "tries": r["tries"],
               "reason": ((r["record"] or {}).get("meta") or {}).get("fail_reason") or (r["record"] or {}).get("error")}
              for r in rows if r["state"] == "failed"]
    checks["failed"] = failed
    slips = defaultdict(lambda: {"identical_file": 0, "reading_mismatch": 0})
    for tid, recs in status.scan().items():
        for r in recs:
            if r.get("error") == "identical file used for several tasks":
                slips[r.get("effort") or EFFORT]["identical_file"] += 1
    for f in checks["flags"]:
        if f["kind"] == "reading_mismatch":
            slips[f.get("effort") or EFFORT]["reading_mismatch"] += 1
    checks["slips_per_effort"] = dict(slips)
    checks["slips_note"] = ("identical_file counts task records (not invalid packets) whose PNG equals another task's; "
                            "the 9 invalid medium packets of 11:22 (5 with 24 identical files each) are not included")
    checks["n_done"] = len(man)
    checks["pending_check"] = "neural-feature copy check (needs Colab): not run in this job"
    json.dump(checks, open(FINAL / "checks.json", "w"), indent=1)
    # contact sheets: per class, up to 6 random results
    rng = random.Random(20261219)
    bycls = defaultdict(list)
    for row in man:
        bycls[(row["element"], row["damage_level"])].append(row)
    for (e, l), rs in bycls.items():
        pick = rng.sample(rs, min(6, len(rs)))
        items = [(ROOT / "final" / x["original"], [real_path(e, l, x[f"ref{i}_id"]) for i in range(1, 5)],
                  f"{x['id']}  pHash-nearest {x['phash_nearest_reference']}") for x in pick]
        contact_sheet(items, FINAL / "sheets" / f"{e.lower()}_{l.lower()}.jpg", f"{e} / {l} damage: sample of {len(pick)} of {len(rs)}")
    print("manifest rows", len(man), "flags", len(checks["flags"]), "failed", len(failed))


def write_xlsx(man, rows):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active; ws.title = "images"
    if man:
        cols = list(man[0].keys()); ws.append(cols)
        for c in ws[1]: c.font = Font(bold=True)
        for r in man: ws.append([r[c] for c in cols])
        ws.freeze_panes = "B2"
    ws2 = wb.create_sheet("counts")
    ws2.append(["element", "damage_level", "label_id"] + [f"fold {f}" for f in range(5)] + ["total done", "target", "failed"])
    for c in ws2[1]: c.font = Font(bold=True)
    cnt = Counter((r["element"], r["damage_level"], r["fold_of_references"]) for r in man)
    fails = Counter(r["class"] for r in rows if r["state"] == "failed")
    for e in ELEMENTS:
        for l in LEVELS:
            fs = [cnt[(e, l, f)] for f in range(5)]
            ws2.append([e, l, ELEMENTS.index(e) * 3 + LEVELS.index(l)] + fs + [sum(fs), 334, fails[f"{e}/{l}"]])
    ws3 = wb.create_sheet("how made")
    for line in HOW.strip().splitlines():
        ws3.append([line])
    ws3.column_dimensions["A"].width = 140
    wb.save(FINAL / "synthetic_manifest.xlsx")


HOW = """
How these synthetic images were made (19-20 December 2026)
These images are AI-generated. They are not photographs of real damage.
Goal: extra training photos for the 12 classes (Wall, Beam, Slab, Column x Low, Medium, High damage), 334 per class.
References: only the 1,704 real study photos (142 per class). Each synthetic image had 4 real reference photos of the SAME class and the SAME fold.
The fold of the references is recorded: use a synthetic image only for training, and only when its fold is not the test fold (nor the validation fold) of that run.
The 4 references come from 4 different buildings/scenes (groups) where possible, and every real photo was used about equally often inside its class and fold.
Generator: OpenAI's image model, through the built-in image generation tool of Codex, driven by the model gpt-6.3-astra, one worker per packet of tasks. Reasoning effort: high. Medium was tried for one round and thrown away: several medium workers made one image and copied it to all their tasks, so none of those images is used. One later medium packet (24 images) was clean and is kept. The column reasoning_effort gives it per image.
Procedure (column procedure): 'normal' = the worker opened the 4 reference photos in its image viewer, then generated with them; 'lean' = the worker never opens the references, it passes their 4 file paths to the image tool, opens only the saved image once and writes the record; the copy check against the references is then done only by the perceptual-hash check.
Each worker asked the tool for ONE new realistic photograph per task (rubric text in the prompt), saved it, then looked at it and recorded what it sees.
A result passes only if the worker reports a believable photograph of the right element and damage level with no text, watermark, border or collage, and if the worker's session log shows that the image was made with the task's own prompt and its own 4 references.
From the full run on (not the pilot images), one of the 4 references, picked at random per task, was the "framing reference": the new photo had to match its camera distance and framing (wide building view, room or street view, or close-up).
A failed result got one more try with a corrected prompt. Tasks that failed twice were replaced by a new task of the same class and fold with new references.
Label = the class of the references. Label id = element index x 3 + damage index (Wall 0, Beam 1, Slab 2, Column 3; Low 0, Medium 1, High 2).
Automatic checks: the file opens, short side at least 768 px, perceptual-hash (pHash) distance to each reference (10 or less of 64 bits = flagged as near-copy), and duplicates among the synthetic images (6 or less).
Not done here: a stronger copy check with neural image features, and a systematic check by a structural engineer.
Files: images/ = training copies (WebP quality 80, long side at most 1,280 px, same format as the real set); originals/ = the PNG files as generated.
Seed for the reference choice: 20261219. Code: vision/synth/ (build_tasks.py makes tasks.csv; make_packet.py writes each worker's brief).
"""


if __name__ == "__main__":
    if "--sheet-only" in sys.argv:
        a = sys.argv[sys.argv.index("--sheet-only") + 1:]
        ids = [x for k, x in enumerate(a) if not x.startswith("--") and (k == 0 or a[k - 1] != "--name")]
        rows = {r["task_id"]: r for r in status.compute()}
        tmap = {t["task_id"]: t for t in all_tasks()}
        items = []
        for i in ids:
            t, r = tmap[i], rows[i]
            png = (r["record"] or {}).get("png")
            if png and Path(png).exists():
                m = (r["record"].get("meta") or {})
                items.append((png, [real_path(t["element"], t["damage_level"], t[f"ref{k}_id"]) for k in range(1, 5)],
                              f"{i}  worker: {m.get('seen_element')}/{m.get('seen_level')} pass={m.get('pass')}"))
        print(contact_sheet(items, FINAL / "sheets" / (sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else "custom.jpg"), "selected results"))
    else:
        main()
