# Dalkılıç capstone, final vision round, phase 1 (18 Dec 2026): file audit of the 2,373 real photos (checksums, sizes, copies). See vision/README.md.
"""Phase 1: audit of the clean real dataset (runs on a Colab CPU runtime).

Checks every file against the label table: present, checksum, readable, size, class counts,
exact copies and near copies. Writes a report, one row per image, and numbered review sheets
that a person can look through for photos that should not be in the set.

    python p1_audit.py            -> /content/exp/01_audit/
"""
import collections
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DATA = Path(os.environ.get("CV_DATA", "/content/data/clean_real_dataset_20261218_v1"))
OUT = Path(os.environ.get("CV_OUT", "/content/exp/01_audit"))
ELEMENTS = ["Wall", "Beam", "Slab", "Column"]
LEVELS = ["Low", "Medium", "High"]


def dhash(gray, size=16):
    """Difference hash: 256 bits that stay the same when a photo is resized or re-saved."""
    small = np.asarray(gray.resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    return np.packbits((small[:, 1:] > small[:, :-1]).reshape(-1))


def inspect(row):
    """Open one image and measure it. Never raises: problems are returned in `error`."""
    path = DATA / row["relative_path"]
    out = dict(image_id=row["image_id"], error="")
    if not path.exists():
        out["error"] = "missing"
        return out
    raw = path.read_bytes()
    out["bytes_on_disk"] = len(raw)
    out["sha256_on_disk"] = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(path) as probe:
            probe.verify()
        im = Image.open(path)
        out.update(format=im.format, mode=im.mode, frames=getattr(im, "n_frames", 1))
        rgb = im.convert("RGB")
        rgb.load()
    except Exception as ex:  # unreadable or truncated file
        out["error"] = f"unreadable: {type(ex).__name__}: {ex}"[:200]
        return out
    w, h = rgb.size
    arr = np.asarray(rgb)
    gray = rgb.convert("L")
    out.update(width=w, height=h, min_side=min(w, h), megapixels=round(w * h / 1e6, 3),
               aspect=round(max(w, h) / min(w, h), 3))
    out["pixel_md5"] = hashlib.md5(arr.tobytes()).hexdigest()
    out["dhash"] = dhash(gray).tobytes().hex()
    out["dhash_mirror"] = dhash(gray.transpose(Image.FLIP_LEFT_RIGHT)).tobytes().hex()
    # colour: a grey-scale photo has (almost) identical channels
    a = arr[:: max(1, h // 256), :: max(1, w // 256)].astype(np.int16)
    out["channel_spread"] = round(float(np.abs(a - a.mean(axis=2, keepdims=True)).mean()), 2)
    out["brightness"] = round(float(a.mean()), 1)
    # sharpness: variance of the edges at a fixed size, so photos are comparable
    g = gray.resize((512, max(1, round(512 * h / w))), Image.LANCZOS) if w >= h else \
        gray.resize((max(1, round(512 * w / h)), 512), Image.LANCZOS)
    out["sharpness"] = round(float(np.asarray(g.filter(ImageFilter.FIND_EDGES), dtype=np.float32)[2:-2, 2:-2].var()), 1)
    # flat borders (letterbox bars, scanner margins): share of border rows/columns with no texture
    def flat(lines):
        return float(np.mean([line.std() < 2.0 for line in lines]))
    k = max(2, min(w, h) // 40)
    ga = np.asarray(gray, dtype=np.float32)
    out["flat_border"] = round(max(flat(ga[:k]), flat(ga[-k:]), flat(ga[:, :k].T), flat(ga[:, -k:].T)), 2)
    return out


def hamming_matrix(a, b):
    """Number of differing bits between every hash in a and every hash in b."""
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    out = np.zeros((len(a), len(b)), dtype=np.uint16)
    for start in range(0, len(a), 256):
        x = a[start:start + 256, None, :] ^ b[None, :, :]
        out[start:start + 256] = table[x].sum(axis=2)
    return out


def sheet(items, path, tile, cols, title):
    """Numbered contact sheet. items: [(image_id, relative_path, caption)]."""
    rows = math.ceil(len(items) / cols)
    pad, head, cap = 4, 26, 14
    canvas = Image.new("RGB", (cols * (tile + pad) + pad, head + rows * (tile + cap + pad) + pad), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill=(255, 255, 255))
    for i, (uid, rel, caption) in enumerate(items):
        x = pad + (i % cols) * (tile + pad)
        y = head + (i // cols) * (tile + cap + pad)
        try:
            im = Image.open(DATA / rel).convert("RGB")
            im.thumbnail((tile, tile), Image.LANCZOS)
            canvas.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        except Exception:
            draw.rectangle([x, y, x + tile, y + tile], outline=(255, 0, 0))
        draw.rectangle([x, y, x + 26, y + 13], fill=(0, 0, 0))
        draw.text((x + 2, y + 1), str(i + 1), fill=(255, 255, 0))
        draw.text((x, y + tile + 1), caption[: tile // 6], fill=(200, 200, 200))
    canvas.save(path, quality=88)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(DATA / "metadata/labels.csv")))
    manifest = json.load(open(DATA / "metadata/manifest.json"))
    report = dict(dataset=manifest["dataset_name"], rows=len(rows), checks={})
    C = report["checks"]

    # 1. the table itself
    ids = [r["image_id"] for r in rows]
    C["unique_image_ids"] = len(set(ids)) == len(ids)
    C["label_id_consistent"] = all(
        int(r["label_id"]) == int(r["element_index"]) * 3 + int(r["damage_index"])
        and ELEMENTS[int(r["element_index"])] == r["element"] and LEVELS[int(r["damage_index"])] == r["damage_level"]
        for r in rows)
    C["folder_matches_label"] = all(
        r["relative_path"].split("/")[1:3] == [r["element"].lower(), r["damage_level"].lower()] for r in rows)
    counts = collections.Counter((r["element"], r["damage_level"]) for r in rows)
    report["class_counts"] = {f"{e}__{l}": counts[e, l] for e in ELEMENTS for l in LEVELS}
    C["class_counts_match_manifest"] = report["class_counts"] == manifest["counts_by_class"]
    report["smallest_class"] = min(report["class_counts"].values())
    report["by_source"] = dict(collections.Counter(r["source"] for r in rows).most_common())

    # 2. files on disk
    on_disk = {"images/" + str(p.relative_to((DATA / "images").resolve())) for p in (DATA / "images").resolve().rglob("*") if p.is_file()}
    in_table = {r["relative_path"] for r in rows}
    report["files_on_disk"] = len(on_disk)
    report["missing_files"] = sorted(in_table - on_disk)
    report["files_not_in_table"] = sorted(on_disk - in_table)

    # 3. every image opened and measured
    with ProcessPoolExecutor(int(os.environ.get("CV_WORKERS", "0")) or None) as pool:
        info = list(pool.map(inspect, rows, chunksize=32))
    by_id = {r["image_id"]: r for r in rows}
    bad = [i for i in info if i["error"]]
    report["unreadable_or_missing"] = [dict(image_id=i["image_id"], error=i["error"]) for i in bad]
    ok = [i for i in info if not i["error"]]
    C["sha256_matches_table"] = all(i["sha256_on_disk"] == by_id[i["image_id"]]["sha256"] for i in ok)
    C["bytes_match_table"] = all(i["bytes_on_disk"] == int(by_id[i["image_id"]]["bytes"]) for i in ok)
    sums = dict(line.split()[::-1] for line in open(DATA / "metadata/checksums.sha256") if line.strip())
    sums = {k.lstrip("*./"): v for k, v in sums.items()}
    C["checksum_file_matches"] = all(sums.get(by_id[i["image_id"]]["relative_path"]) == i["sha256_on_disk"] for i in ok)
    report["formats"] = dict(collections.Counter(i["format"] for i in ok))
    report["modes"] = dict(collections.Counter(i["mode"] for i in ok))
    report["animated"] = [i["image_id"] for i in ok if i["frames"] > 1]

    # 4. copies
    def groups(key):
        g = collections.defaultdict(list)
        for i in ok:
            g[i[key]].append(i["image_id"])
        return [v for v in g.values() if len(v) > 1]
    report["identical_files"] = groups("sha256_on_disk")
    report["identical_pixels"] = groups("pixel_md5")
    H = np.array([np.frombuffer(bytes.fromhex(i["dhash"]), dtype=np.uint8) for i in ok])
    M = np.array([np.frombuffer(bytes.fromhex(i["dhash_mirror"]), dtype=np.uint8) for i in ok])
    pairs = []
    for name, other in (("same", H), ("mirror", M)):
        d = hamming_matrix(H, other)
        for a, b in zip(*np.where(d <= 40)):
            if a < b:
                pairs.append((ok[a]["image_id"], ok[b]["image_id"], name, int(d[a, b])))
    pairs.sort(key=lambda p: p[3])
    with open(OUT / "near_copy_pairs.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image_a", "image_b", "kind", "bits_different_of_256")] + pairs)
    report["near_copy_pairs"] = {f"<= {t} bits": sum(p[3] <= t for p in pairs) for t in (4, 10, 20, 30, 40)}

    # 5. sizes and simple quality signals
    def q(key):
        v = np.array([i[key] for i in ok], dtype=float)
        return {p: round(float(np.percentile(v, p)), 2) for p in (0, 1, 5, 25, 50, 75, 95, 99, 100)}
    report["percentiles"] = {k: q(k) for k in ("width", "height", "min_side", "megapixels", "aspect", "sharpness", "brightness")}
    flags = collections.defaultdict(list)
    sharp_floor = np.percentile([i["sharpness"] for i in ok], 2)
    for i in ok:
        if i["min_side"] < 224: flags["small_under_224px"].append(i["image_id"])
        if i["aspect"] > 2.5: flags["very_long_shape"].append(i["image_id"])
        if i["channel_spread"] < 1.0: flags["grey_scale"].append(i["image_id"])
        if i["sharpness"] <= sharp_floor: flags["least_sharp_2pct"].append(i["image_id"])
        if i["flat_border"] >= 0.9: flags["flat_border"].append(i["image_id"])
        if i["brightness"] < 40 or i["brightness"] > 225: flags["very_dark_or_bright"].append(i["image_id"])
    report["flags"] = {k: len(v) for k, v in flags.items()}
    json.dump(flags, open(OUT / "flagged_ids.json", "w"), indent=1)

    # 6. one row per image
    flag_of = collections.defaultdict(list)
    for k, v in flags.items():
        for uid in v: flag_of[uid].append(k)
    cols = ["image_id", "element", "damage_level", "label_id", "source", "accepted_by", "width", "height", "min_side",
            "aspect", "megapixels", "format", "mode", "channel_spread", "brightness", "sharpness", "flat_border",
            "flags", "error", "relative_path", "source_url"]
    with open(OUT / "image_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for i in info:
            r = dict(by_id[i["image_id"]]); r.update(i); r["flags"] = " ".join(flag_of[i["image_id"]])
            w.writerow(r)

    # 7. review sheets: photos from the open web and the team's own collection large, datasets small
    web_first = ["team dataset", "Pexels", "Unsplash", "Flickr", "openverse/flickr", "eng_blogs", "repair_case_studies",
                 "inspectapedia", "Internet Archive", "paper_figures", "condition_reports", "bridge_reports",
                 "wikimedia_commons", "noaa_ncei_hazard_images", "usgs_media", "rdl_malatya2023"]
    def cap(r):
        return f'{r["element"][0]}{r["damage_level"][0]} {r["image_id"][-6:]}'
    index = {}
    def make(kind, chosen, tile, cols, per):
        chosen = sorted(chosen, key=lambda r: (r["source"], int(r["label_id"]), r["image_id"]))
        for n in range(0, len(chosen), per):
            part = chosen[n:n + per]
            name = f"{kind}_{n // per:02d}.jpg"
            srcs = sorted({r["source"][:28] for r in part})
            sheet([(r["image_id"], r["relative_path"], cap(r)) for r in part], OUT / "sheets" / name, tile, cols,
                  f"{name}   {len(part)} photos   sources: {', '.join(srcs)[:150]}")
            index[name] = [r["image_id"] for r in part]
    good = [r for r in rows if r["image_id"] not in {b["image_id"] for b in bad}]
    make("team", [r for r in good if r["source"] == "team dataset"], 300, 5, 20)
    make("web", [r for r in good if r["source"] in web_first[1:]], 300, 5, 20)
    make("data", [r for r in good if r["source"] not in web_first], 150, 10, 100)
    json.dump(index, open(OUT / "sheets" / "index.json", "w"))
    report["review_sheets"] = {k: sum(1 for n in index if n.startswith(k)) for k in ("team", "web", "data")}

    report["passed"] = (all(C.values()) and not report["missing_files"] and not report["files_not_in_table"]
                        and not bad and not report["identical_files"] and not report["identical_pixels"])
    json.dump(report, open(OUT / "audit_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_source",)}, indent=1))


if __name__ == "__main__":
    main()
