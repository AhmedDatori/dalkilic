#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 11: random gallery of photos where the first choice is not the label. See vision/README.md.
"""Phase 11 (21 Dec 2026): a random gallery of the photos on which the small model's first element choice differs
from the label, so a person can judge by eye whether the model's choice is also visible and cracked. No GPU.

The photos are drawn at random (fixed seed, no hand picking) from the 1,704 study photos of the five test folds, using
the same saved probabilities and the same per-rotation settings as p11_multi.py. For each photo the sheet shows the
label, the model's element probabilities in order, the list it would suggest with the threshold chosen on that
rotation's validation fold, and its damage level.

usage: p11_gallery.py RUNS_DIR[,DIR2] CP1_POOLB_JSON LABELS_CSV P11_JSON IMAGES_ROOT OUT_HTML OUT_CSV [N] [arm]
"""
import base64
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from p11_multi import ELEMENTS, LEVELS, chosen  # noqa: E402

SEED = 20261221


def thumb(path, width=420):
    im = Image.open(path).convert("RGB")
    im.thumbnail((width, width))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    dirs = sys.argv[1].split(",")
    cp = json.load(open(sys.argv[2]))
    rows = {r["image_id"]: r for r in csv.DictReader(open(sys.argv[3]))}
    p11 = json.load(open(sys.argv[4]))
    root, out_html, out_csv = Path(sys.argv[5]), sys.argv[6], sys.argv[7]
    n_show = int(sys.argv[8]) if len(sys.argv) > 8 else 12
    arm = sys.argv[9] if len(sys.argv) > 9 else "s_kd2"
    t_rot = p11["arms"][arm]["val_chosen"]["t_per_rotation"]

    cases = []
    for r, c in enumerate(chosen(arm, dirs, cp["choices"])):
        pe, pd = c["rt"]["element"].astype(float), c["rt"]["damage"].astype(float)
        rank = np.argsort(-pe, 1, kind="stable")
        for i, u in enumerate(c["rt_ids"]):
            ye, yd = int(rows[u]["element_index"]), int(rows[u]["damage_index"])
            if rank[i, 0] == ye:
                continue
            sugg = [ELEMENTS[k] for k in rank[i] if pe[i, k] >= t_rot[r] or k == rank[i, 0]]
            cases.append(dict(image_id=u, rotation=r, path=rows[u]["relative_path"],
                              label_element=ELEMENTS[ye], label_damage=LEVELS[yd],
                              order=[(ELEMENTS[k], float(pe[i, k])) for k in rank[i]],
                              label_rank=int(np.where(rank[i] == ye)[0][0]) + 1,
                              suggested=sugg, label_in_list=ELEMENTS[ye] in sugg,
                              damage_pred=LEVELS[int(np.argmax(pd[i]))]))
    assert len(cases) == 1704 - p11["arms"][arm]["counts"]["top1"], len(cases)
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(cases), size=n_show, replace=False))
    shown = [cases[k] for k in pick]

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "image_id", "rotation", "label_element", "label_damage", "first", "p_first", "second",
                    "p_second", "label_rank", "suggested", "damage_pred"])
        for n, s in enumerate(shown, 1):
            w.writerow([n, s["image_id"], s["rotation"], s["label_element"], s["label_damage"], s["order"][0][0],
                        f"{s['order'][0][1]:.2f}", s["order"][1][0], f"{s['order'][1][1]:.2f}", s["label_rank"],
                        " + ".join(s["suggested"]), s["damage_pred"]])

    cards = []
    for n, s in enumerate(shown, 1):
        probs = "".join(
            f'<li class="{"lab" if e == s["label_element"] else ""}"><span>{e}</span><b>{p * 100:.0f}%</b></li>'
            for e, p in s["order"])
        cards.append(f"""<figure>
<img alt="Photo {n}" src="data:image/jpeg;base64,{thumb(root / s['path'])}">
<figcaption><div class="hd"><span class="no">{n}</span>Label: <b>{s['label_element']}</b>, {s['label_damage']}</div>
<ol>{probs}</ol>
<div class="ft">Would suggest: <b>{' + '.join(s['suggested'])}</b> &middot; damage: {s['damage_pred']}</div></figcaption>
</figure>""")
    n_sec = sum(s["label_rank"] == 2 for s in shown)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Phase 11: random disagreements</title>
<style>
:root {{ --ink: var(--foreground, #191919); --ink2: var(--muted-foreground, #666666); --line: var(--border, #e4e4e4);
  --hi: var(--primary, #257de0); --chip: var(--secondary, #f1f1f1); }}
body {{ margin:0; color:var(--ink); font:14px/1.4 var(--font-sans, system-ui, sans-serif); }}
.title {{ font-size:15px; font-weight:600; margin:2px 0 4px; }}
p.sub {{ color:var(--ink2); font-size:13px; margin:0 0 14px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(210px,1fr)); gap:12px; }}
figure {{ margin:0; border:1px solid var(--line); border-radius:var(--radius, 8px); overflow:hidden; }}
img {{ width:100%; height:160px; object-fit:cover; display:block; background:var(--chip); }}
figcaption {{ padding:7px 9px 9px; font-size:13px; }}
.hd {{ margin-bottom:5px; }} .no {{ display:inline-block; min-width:18px; margin-right:6px; padding:0 4px;
  border-radius:4px; background:var(--chip); color:var(--ink2); text-align:center; font-size:12px; }}
ol {{ list-style:none; margin:0 0 5px; padding:0; display:flex; flex-wrap:wrap; gap:4px; }}
li {{ background:var(--chip); border-radius:4px; padding:1px 6px; font-size:12px; }}
li b {{ margin-left:4px; font-weight:600; }}
li.lab {{ outline:2px solid var(--hi); outline-offset:-2px; }}
.ft {{ color:var(--ink2); font-size:12px; }}
</style></head><body>
<div class="title">{n_show} random photos where the small model's first choice is not the label</div>
<p class="sub">Drawn at random from the {len(cases)} such photos among the 1,704 test photos (small 22M model, the
five test folds; fixed seed {SEED}, no hand picking). Chips show the model's element probabilities from highest to
lowest; the outlined chip is the label. In {n_sec} of these {n_show} the label is the model's second choice.
"Would suggest" uses the threshold chosen on validation for that fold. Question to ask of each photo: is the model's
first choice also visible here, with a crack on it?</p>
<div class="grid">{''.join(cards)}</div></body></html>"""
    Path(out_html).write_text(html)
    print(f"{len(cases)} disagreements, showing {n_show}: label second choice in {n_sec}")


if __name__ == "__main__":
    main()
