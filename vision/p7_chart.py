#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 7: chart of synthetic-only against real-only. See vision/README.md.
"""Chart of phase 7: a model trained on the synthetic images alone against the model trained on real photos.

  python3 clean_cv/p7_chart.py --results results.json [--reserve reserve_compare.json] --out chart.html

results.json comes from p7_analyze.py, reserve_compare.json from p7_reserve_compare.py (A = the real final model,
B = the synthetic-only final model). Writes one self-contained HTML page in the style of p6_chart.py: a pair of bars
per measure (grey = trained on real photos, blue = trained on synthetic images only), a dashed mark at the guessing
level, the difference synthetic minus real with its 95% interval, a verdict, and the same numbers as a table.
Every number is read from the two files.
"""
import argparse
import json
import math

from p6_chart import CSS, JS, MINUS, esc, num, sgn

EXTRA_CSS = """
.sw.base{background:var(--c224)}.sw.new{background:var(--c448)}
.bar.base{background:var(--c224)}.bar.new{background:var(--c448)}
.tag{flex-basis:38px}
.bars{position:relative}
.guess{position:absolute;top:-2px;bottom:-2px;width:0;border-left:1.5px dashed var(--ink2);pointer-events:none;
 left:calc(46px + (100% - 46px - 46px) * var(--g))}
.gk{display:inline-block;width:0;height:14px;border-left:1.5px dashed var(--ink2);margin:0 5px}
.row{grid-template-columns:150px minmax(0,1fr) 296px}
@media (max-width:560px){.row{grid-template-columns:minmax(0,1fr)}}
"""
ROWS = (("el", "Element type", "macro F1", 25.0), ("dm", "Damage level", "macro F1", 100 / 3),
        ("both", "Both labels right", "% of images", 100 / 12), ("high", "High damage caught", "recall, %", 100 / 3))
RES_ROWS = (("element_acc", "Element type right", 25.0), ("damage_acc", "Damage level right", 100 / 3),
            ("both_right", "Both right", 100 / 12))


def words(kind):
    return dict(none="no real difference", up="synthetic clearly higher", down="synthetic clearly lower")[kind]


def kind_of(diff, lo, hi, verdict=None):
    clear = (lo > 0 or hi < 0) if verdict is None else verdict.startswith("clear")
    return "none" if not clear else ("up" if diff > 0 else "down")


def bar_line(cls, tag, who, value, label, extra):
    tip_x = f' data-x="{esc(extra)}"' if extra else ""
    return (f'<div class="bl" tabindex="0" role="img" aria-label="{esc(f"{who}, {label}: {num(value)}")}" '
            f'data-v="{num(value)}" data-l="{esc(f"{who} · {label}")}"{tip_x}><span class="tag">{tag}</span>'
            f'<span class="track"><i class="bar {cls}" style="--v:{value / 100:.4f}"></i>'
            f'<span class="val">{num(value)}</span></span></div>')


def diff_cell(span, label, diff, lo, hi, kind, extra):
    def pct(x):
        return max(0.0, min(100.0, (x + span) / (2 * span) * 100))
    cls = {"none": "", "up": " clear up", "down": " clear down"}[kind]
    rng = f"{sgn(lo)} to {sgn(hi)}"
    tip_x = f"Range {rng}" + (f" · {extra}" if extra else "")
    return (f'<div class="diff{cls}" tabindex="0" role="img" '
            f'aria-label="{esc(f"synthetic minus real, {label}: {sgn(diff)} points, range {rng}, {words(kind)}")}" '
            f'data-v="{esc(sgn(diff) + " points")}" data-l="{esc("synthetic minus real · " + label)}" data-x="{esc(tip_x)}">'
            f'<span class="strip"><i class="rail"></i><i class="zero"></i>'
            f'<i class="wh" style="left:{pct(lo):.2f}%;width:{pct(hi) - pct(lo):.2f}%"></i>'
            f'<i class="dot" style="left:{pct(diff):.2f}%"></i></span>'
            f'<span class="dtxt"><b>{sgn(diff)}</b> <span class="rng">{rng}</span>'
            f'<span class="verdict">{esc(words(kind))}</span></span></div>')


def row(name, unit, guess, bars, diff):
    return (f'<div class="row"><div class="name">{esc(name)}<small>{esc(unit)}</small></div>'
            f'<div class="bars">{bars}<i class="guess" style="--g:{guess / 100:.4f}"></i></div>{diff}</div>')


def trow(label, a, b, d, lo, hi, reading):
    return (f'<tr><td>{esc(label)}</td><td class="n">{a}</td><td class="n">{b}</td><td class="n">{d}</td>'
            f'<td class="r">{lo} to {hi}</td><td>{esc(reading)}</td></tr>')


def build(res, reserve):
    sc, cmp_ = res["scores"], {(c["first"], c["second"], c["test"]): c for c in res["comparisons"]}
    nrot = len(res["rotations"])
    charted = [cmp_[("synth|own", "real|own", t)]["measures"][m] for t in ("rt", "st") for m, *_ in ROWS]
    ends = [abs(v) for x in charted for v in (x["diff_pooled"], *x["ci95"])]
    if reserve:
        ends += [abs(v) for k, *_ in RES_ROWS for v in (reserve["all"][k]["diff_b_minus_a"], *reserve["all"][k]["ci95"])]
    span = max(10, int(math.ceil(max(ends) / 10.0)) * 10)
    panels, table = [], []

    def cv_panel(t, title, sub):
        c = cmp_[("synth|own", "real|own", t)]
        rows = []
        table.append(f'<tr class="g"><th colspan="6">{esc(title)} (mean of {nrot} rounds)</th></tr>')
        for m, name, unit, guess in ROWS:
            a, b, x = sc["real|own"][t][m], sc["synth|own"][t][m], c["measures"][m]
            kind = kind_of(x["diff_pooled"], *x["ci95"], x["verdict"])
            ahead = f'synthetic ahead in {x["folds_a_ahead"]} of {nrot} rounds'
            label = f"{name} ({unit})"
            rounds = lambda v: f"{nrot} rounds: " + ", ".join(num(q) for q in v["per_fold"])  # noqa: E731
            bars = (bar_line("base", "real", "trained on real photos", a["mean"], label, rounds(a))
                    + bar_line("new", "synth", "trained on synthetic images", b["mean"], label, rounds(b)))
            rows.append(row(name, unit, guess, bars, diff_cell(span, name, x["diff_pooled"], *x["ci95"], kind, ahead)))
            table.append(trow(label, num(a["mean"]), num(b["mean"]), sgn(x["diff_pooled"]), sgn(x["ci95"][0]),
                              sgn(x["ci95"][1]), f"{words(kind)} ({ahead})"))
        panels.append(f'<section class="panel"><h3>{esc(title)}</h3><p class="sub">{esc(sub)}</p>{"".join(rows)}</section>')

    n_rt, n_st = cmp_[("synth|own", "real|own", "rt")]["n"], cmp_[("synth|own", "real|own", "st")]["n"]
    cv_panel("rt", f"Tested on real photos: {n_rt:,} test photos, {nrot} rounds",
             "Score out of 100, higher is better. This is the test that matters for the robots.")
    cv_panel("st", f"Tested on synthetic images: {n_st:,} test images, {nrot} rounds",
             "Score out of 100, higher is better. Synthetic images made from photos that neither model had seen.")

    if reserve:
        rows = []
        for part, title, charted_ in (("all", f"Final models on the {reserve['all']['n']:,} reserve photos never used before", True),
                                      ("new_scenes", f"The {reserve['new_scenes']['n']:,} reserve photos from new scenes only", False)):
            table.append(f'<tr class="g"><th colspan="6">{esc(title)} (% of photos)</th></tr>')
            for k, name, guess in RES_ROWS:
                x = reserve[part][k]
                d, (lo, hi) = x["diff_b_minus_a"], x["ci95"]
                kind = kind_of(d, lo, hi)
                extra = (f'only the real model right on {x["only_a_right"]} photos, only the synthetic model right on '
                         f'{x["only_b_right"]}')
                if charted_:
                    bars = (bar_line("base", "real", "trained on real photos", x["acc_a"], name + " (%)", "")
                            + bar_line("new", "synth", "trained on synthetic images", x["acc_b"], name + " (%)", ""))
                    rows.append(row(name, "% of photos", guess, bars, diff_cell(span, name, d, lo, hi, kind, extra)))
                table.append(trow(name, num(x["acc_a"]), num(x["acc_b"]), sgn(d), sgn(lo), sgn(hi), f"{words(kind)} ({extra})"))
        panels.append(f'<section class="panel"><h3>Final models on the {reserve["all"]["n"]:,} reserve photos never used before</h3>'
                      '<p class="sub">Share of these real photos answered right, %. One trained model of each kind.</p>'
                      f'{"".join(rows)}</section>')

    # table only: the other readings of the same runs
    extra_tables = (
        (("synthm|own", "real|own", "rt"), "Same amount of training images, tested on real photos "
         "(first = real, second = synthetic cut to the size of the real set)"),
        (("synth|realval", "real|own", "rt"), "Second reading, tested on real photos "
         "(first = real, second = synthetic with LR and epoch chosen on real validation photos)"),
        (("synth|own", "synthm|own", "rt"), "More synthetic images, tested on real photos "
         "(first = synthetic cut to the size of the real set, second = all synthetic images)"))
    for key, title in extra_tables:
        c = cmp_[key]
        table.append(f'<tr class="g"><th colspan="6">{esc(title)}</th></tr>')
        for m, name, unit, _g in ROWS:
            x = c["measures"][m]
            a, b = sc[key[1]][key[2]][m], sc[key[0]][key[2]][m]
            v = x["verdict"]
            reading = "no real difference" if not v.startswith("clear") else (
                "second column clearly higher" if x["diff_pooled"] > 0 else "second column clearly lower")
            table.append(trow(f"{name} ({unit})", num(a["mean"]), num(b["mean"]), sgn(x["diff_pooled"]),
                              sgn(x["ci95"][0]), sgn(x["ci95"][1]),
                              f'{reading} (second column ahead in {x["folds_a_ahead"]} of {nrot} rounds)'))

    def pct(x):
        return max(0.0, min(100.0, (x + span) / (2 * span) * 100))
    demo = ('<span class="strip" aria-hidden="true"><i class="rail"></i><i class="zero"></i>'
            f'<i class="wh" style="left:{pct(-0.45 * span):.1f}%;width:{pct(0.15 * span) - pct(-0.45 * span):.1f}%"></i>'
            f'<i class="dot" style="left:{pct(-0.15 * span):.1f}%"></i>'
            f'<span class="tk l">{MINUS}{span}</span><span class="tk c">0</span><span class="tk r">+{span}</span></span>')
    ntr = res["n_train_per_rotation"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A model trained on synthetic images alone</title><style>{CSS}{EXTRA_CSS}</style></head><body>
<figure class="viz" id="viz" style="margin:0">
<div class="legend"><span class="key"><i class="sw base"></i><span><b>real</b>: trained on real photos only</span></span>
<span class="key"><i class="sw new"></i><span><b>synth</b>: trained on synthetic images only</span></span>
<span class="key"><i class="gk"></i><span>guessing level</span></span></div>
<div class="howto">{demo}<p>Dot: the measured difference, synthetic minus real, in points. Line: the range the real
difference could be in. A line that crosses 0 means no real difference.</p></div>
{"".join(panels)}
<p class="note">Same network and recipe for both; only the training images change. In every round the test images come
from scenes that neither model saw, and the synthetic model saw no real photo at all. Training images per round:
real {min(ntr["real"]):,} to {max(ntr["real"]):,}, synthetic {min(ntr["synth"]):,} to {max(ntr["synth"]):,}. Bars are the
mean of the {nrot} rounds; the difference is computed on all test images together.</p>
<details class="tv"><summary>Show the numbers as a table</summary><div class="tw"><table>
<thead><tr><th>Measure</th><th class="n">first</th><th class="n">second</th><th class="n">second {MINUS} first</th>
<th class="r">Range (95%)</th><th>Reading</th></tr></thead><tbody>
<tr><td colspan="6">In the first blocks: first = trained on real photos, second = trained on synthetic images.</td></tr>
{"".join(table)}</tbody></table></div></details>
<div id="tip" hidden><span class="t1"></span><span class="t2"></span><span class="t3"></span></div>
</figure><script>{JS}</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--reserve", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.results))
    reserve = json.load(open(a.reserve)) if a.reserve else None
    page = build(res, reserve)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {a.out} ({len(page):,} characters)")


if __name__ == "__main__":
    main()
