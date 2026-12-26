#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 10: chart of every arm. See vision/README.md.
"""Chart of phase 10 (the push for 85 / 70): test scores of the main systems after checkpoint 1, against the goals and
the label-ceiling estimates.

  python3 clean_cv/p10_chart.py OUT_DIR(with cp1_poolA.json cp1_poolB.json cp1_bootstrap.json ceiling.json ceiling2.json) chart.html

One self-contained HTML page in the style of p6/p7/p8_chart.py. Three panels (element macro F1, damage macro F1, both
labels right), one bar per system (grey = one small DINOv3-S network of 22M parameters, the theme's first chart colour =
one large fine-tuned network, amber = the final 3-network system, strict reading), a dashed mark at the goal, a shaded
band for the range of the element ceiling estimates, and, for the two F1 panels, the difference from the study model
with its 95% interval (paired bootstrap over scene groups). Every number is read from the files. Colours are those of
p8_chart.py (validated there on the host's surfaces, light and dark).
"""
import json
import sys
from pathlib import Path

from p6_chart import CSS, JS, MINUS, esc, num, sgn
from p8_chart import DARK_JS, EXTRA_CSS


def rs(v):
    """Signed number for a range end: one decimal, two when one decimal would print 0.0."""
    return sgn(v, 2) if 0 < abs(v) < 0.05 else sgn(v)

SYS = (  # (key in the checkpoint files, label, size note, colour class)
    ("real", "Study model", "DINOv3-S, 22M", "base"),
    ("s_attn", "Team's idea: attention after DINO", "DINOv3-S + attention pooling", "base"),
    ("s_cnn", "Team's idea: CNN before DINO", "DINOv3-S + CNN branch", "base"),
    ("mix", "Phase 8: real + synthetic", "DINOv3-S, 22M", "base"),
    ("s_kd2", "Small model taught by RADIO", "DINOv3-S, 22M, distilled", "base"),
    ("r4so_res", "C-RADIOv4 fine-tuned", "one network, 413M", "new"),
    ("pecl_ft", "PE-core-L fine-tuned", "one network, 316M", "new"),
    ("STRICT_A", "Final: 3 networks", "strict reading, 1.14B in all", "mix"),
)
BOOT = {"STRICT_A": "STRICT@cp1_poolA_pred.csv:real"}
PANELS = (("element_f1", "Element type", "macro F1, test", 85, "element"),
          ("damage_f1", "Damage level", "macro F1, test", 70, "damage"),
          ("both_right", "Both labels right", "% of test photos", None, None))
ROW_CSS = """
.row{grid-template-columns:230px minmax(0,1fr) 250px}
.goal{position:absolute;top:-4px;bottom:-4px;width:0;border-left:2px dashed var(--ink);pointer-events:none;
 left:calc(34px + (100% - 34px - 46px) * var(--g))}
.band{position:absolute;top:-4px;bottom:-4px;background:color-mix(in oklab,var(--ink) 9%,transparent);pointer-events:none;
 left:calc(34px + (100% - 34px - 46px) * var(--a));width:calc((100% - 34px - 46px) * (var(--b) - var(--a)))}
.bars{position:relative}
.val{position:relative;z-index:1;background:var(--surf);padding-right:3px}
.tag{flex-basis:26px}
.bk{display:inline-block;width:16px;height:12px;background:color-mix(in oklab,var(--ink) 9%,transparent);margin:0 5px}
.gk2{display:inline-block;width:0;height:14px;border-left:2px dashed var(--ink);margin:0 5px}
"""


def load(d):
    d = Path(d)
    A = json.load(open(d / "cp1_poolA.json"))["checkpoint"]
    B = json.load(open(d / "cp1_poolB.json"))["checkpoint"]
    boot = json.load(open(d / "cp1_bootstrap.json"))["pairs"]
    c1, c2 = json.load(open(d / "ceiling.json")), json.load(open(d / "ceiling2.json"))
    test = {k: v["test"] for k, v in {**A["per_system"], **B["per_system"]}.items()}
    test["STRICT_A"] = A["strict"]["test"]
    return test, boot, c1, c2


def build(test, boot, c1, c2):
    el_lo = 100 * c1["A_copies"]["el"]["ceiling_q"]
    el_hi = 100 * c2["B_confident_learning"]["element"]["ceiling_macro_f1"]
    span = 10
    panels, table = [], []
    for key, title, unit, goal, head in PANELS:
        rows = []
        for k, label, size, cls in SYS:
            m, sd = test[k][key]
            tip = f"mean of 5 test folds, SD {num(sd)}"
            bar = (f'<div class="bl" tabindex="0" role="img" aria-label="{esc(f"{label}, {title}: {num(m)}")}" '
                   f'data-v="{num(m)}" data-l="{esc(f"{label} · {title}")}" data-x="{esc(tip)}"><span class="tag"></span>'
                   f'<span class="track"><i class="bar {cls}" style="--v:{m / 100:.4f}"></i><span class="val">{num(m)}</span></span></div>')
            marks = ""
            if goal:
                marks += f'<i class="goal" style="--g:{goal / 100:.4f}"></i>'
            if head == "element":
                marks += f'<i class="band" style="--a:{el_lo / 100:.4f};--b:{el_hi / 100:.4f}"></i>'
            diff = '<span class="strip none"></span>'
            dtxt = ""
            if head and k != "real":
                b = boot[BOOT.get(k, f"{k}:real")][head]
                d, (lo, hi) = b["diff"], b["ci95"]
                kind = "up" if lo > 0 else ("down" if hi < 0 else "none")
                words = {"up": "clearly higher", "down": "clearly lower", "none": "no real difference"}[kind]

                def pct(x):
                    return max(0.0, min(100.0, (x + span) / (2 * span) * 100))
                cl = {"none": "", "up": " clear up", "down": " clear down"}[kind]
                diff = (f'<div class="diff{cl}" tabindex="0" role="img" aria-label="{esc(f"{label} minus study model, {title}: {sgn(d)} points, range {rs(lo)} to {rs(hi)}, {words}")}" '
                        f'data-v="{esc(sgn(d) + " points")}" data-l="{esc(label + " minus study model")}" data-x="{esc(f"Range {rs(lo)} to {rs(hi)}")}">'
                        f'<span class="strip"><i class="rail"></i><i class="zero"></i>'
                        f'<i class="wh" style="left:{pct(lo):.2f}%;width:{pct(hi) - pct(lo):.2f}%"></i>'
                        f'<i class="dot" style="left:{pct(d):.2f}%"></i></span>'
                        f'<span class="dtxt"><b>{sgn(d)}</b> <span class="rng">{rs(lo)} to {rs(hi)}</span>'
                        f'<span class="verdict">{esc(words)}</span></span></div>')
                dtxt = f"{sgn(d)} ({rs(lo)} to {rs(hi)}), {words}"
            elif head:
                diff = '<div class="dtxt" style="color:var(--ink2)">the yardstick</div>'
            elif not head:
                diff = ""
            rows.append(f'<div class="row"><div class="name">{esc(label)}<small>{esc(size)}</small></div>'
                        f'<div class="bars">{bar}{marks}</div>{diff}</div>')
            table.append(f'<tr><td>{esc(title)}</td><td>{esc(label)}</td><td class="n">{num(m)}</td><td class="n">{num(sd)}</td>'
                         f'<td>{esc(dtxt)}</td></tr>')
        sub = f"{unit}. Score out of 100, higher is better."
        if goal:
            sub += f" Dashed line: the goal ({goal})."
        if head == "element":
            sub += f" Shaded: the range of the label-ceiling estimates ({num(el_lo, 0)} to {num(el_hi, 0)})."
        right = "Right: the difference from the study model, in points." if head else ""
        panels.append(f'<section class="panel"><h3>{esc(title)}</h3><p class="sub">{esc(sub)} {esc(right)}</p>{"".join(rows)}</section>')
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 10: the push for 85 / 70</title><style>{CSS}{EXTRA_CSS}{ROW_CSS}</style></head><body>
<figure class="viz" id="viz" style="margin:0">
<div class="legend"><span class="key"><i class="sw base"></i><span>one small network (DINOv3-S, 22M parameters)</span></span>
<span class="key"><i class="sw new"></i><span>one large fine-tuned network</span></span>
<span class="key"><i class="sw mix"></i><span>final system: 3 large networks averaged</span></span>
<span class="key"><i class="gk2"></i><span>goal</span></span>
<span class="key"><i class="bk"></i><span>label-ceiling estimates</span></span></div>
{"".join(panels)}
<p class="note">All scores are on the same 1,704 study photos, five rounds, each photo tested once by models that never
saw its scene. Every system chose its settings on its own validation fold. The final system's bar is the strict
reading: in each round, the system with the best validation score among the large networks and their ensembles.
Differences are computed on all test photos together, with a 95% range from 2,000 resamples of the 1,266 scene
groups; a range that crosses 0 means no real difference. The element ceiling estimates come from the labels themselves:
photos labelled twice (lower end) and confident learning with the best model's predictions (upper end).</p>
<details class="tv"><summary>Show the numbers as a table</summary><div class="tw"><table>
<thead><tr><th>Measure</th><th>System</th><th class="n">Mean</th><th class="n">SD</th>
<th>Minus study model (95% range)</th></tr></thead><tbody>
{"".join(table)}</tbody></table></div></details>
<div id="tip" hidden><span class="t1"></span><span class="t2"></span><span class="t3"></span></div>
</figure><script>{DARK_JS}{JS}</script></body></html>
"""


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(build(*load(sys.argv[1])))
    print("wrote", sys.argv[2])
