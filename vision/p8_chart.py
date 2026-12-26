#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 8: chart of the three training sets on the three tests. See vision/README.md.
"""Chart of phase 8: a model trained on real photos and synthetic images together ("mix"), next to the real-only and
the synthetic-only models, on three tests.

  python3 clean_cv/p8_chart.py --results results.json [--reserve-real A.json --reserve-synth B.json] --out chart.html

results.json comes from p8_analyze.py. The two reserve files come from p7_reserve_compare.py with the mixed final model
as B: A = the real final model in the first file, A = the synthetic-only final model in the second.

Writes one self-contained HTML page in the style of p6_chart.py and p7_chart.py: three bars per measure (grey = trained
on real photos, the theme's first chart colour = trained on synthetic images, amber = trained on both), a dashed mark
at the guessing level, the difference mix minus real with its 95% interval, a verdict, and all numbers as a table
(there also mix minus synthetic, and the second reading). Every number is read from the files.
"""
import argparse
import json
import math

from p6_chart import CSS, JS, MINUS, esc, num, sgn
from p7_chart import bar_line, kind_of, row

# Series colours: real = a grey (the yardstick), synth = chart-1 (as in the phase 7 chart), mix = chart-3 (amber).
# Checked with the dataviz validator on the host's surfaces, all pairs:
# - light: the theme's muted grey #71717b, #1b4ed8 and #d97706 pass every check (grey to amber: normal 20.3, CVD 15.1);
# - dark: the theme's amber (#fbbf24) is too light for a fill, so it is stepped to 83% (#c4941a). The grey is not the
#   theme's muted text colour there, because that colour differs from one app theme to the next (#818181 in the stock
#   theme, #a9a2ab in the "fable" theme, which is too close to the amber: 14.8). It is the text colour mixed half and
#   half with the background (about #757270), which passes in both themes (grey to amber: normal 19.2, CVD 17.4;
#   amber to chart-1: 35).
EXTRA_CSS = """
.viz{--cmix:var(--chart-3,#d97706)}
.viz.dk{--c224:color-mix(in oklab,var(--foreground,#f5f5f5) 50%,var(--background,#0a0a0a));
 --cmix:color-mix(in oklab,var(--chart-3,#fbbf24) 83%,#000)}
.sw.base{background:var(--c224)}.sw.new{background:var(--c448)}.sw.mix{background:var(--cmix)}
.bar.base{background:var(--c224)}.bar.new{background:var(--c448)}.bar.mix{background:var(--cmix)}
.tag{flex-basis:38px}
.bars{position:relative}
.guess{position:absolute;top:-2px;bottom:-2px;width:0;border-left:1.5px dashed var(--ink2);pointer-events:none;
 left:calc(46px + (100% - 46px - 46px) * var(--g))}
.gk{display:inline-block;width:0;height:14px;border-left:1.5px dashed var(--ink2);margin:0 5px}
.row{grid-template-columns:150px minmax(0,1fr) 296px}
.tv table{min-width:860px}
@media (max-width:560px){.row{grid-template-columns:minmax(0,1fr)}}
"""
DARK_JS = """
(function(){
  var v=getComputedStyle(document.documentElement).getPropertyValue('--background').trim();
  if(!v)return;
  var c=document.createElement('canvas');c.width=c.height=1;var x=c.getContext('2d');
  x.fillStyle=v;x.fillRect(0,0,1,1);var p=x.getImageData(0,0,1,1).data;
  if(0.2126*p[0]+0.7152*p[1]+0.0722*p[2]<110)document.getElementById('viz').classList.add('dk');
})();
"""
ROWS = (("el", "Element type", "macro F1", 25.0), ("dm", "Damage level", "macro F1", 100 / 3),
        ("both", "Both labels right", "% of images", 100 / 12), ("high", "High damage caught", "recall, %", 100 / 3))
RES_ROWS = (("element_acc", "Element type right", 25.0), ("damage_acc", "Damage level right", 100 / 3),
            ("both_right", "Both right", 100 / 12))
REAL, SYNTH, MIX, MIX2 = "real|rv", "synth|sv", "mix|rv", "mix|pooled"
WHO = {REAL: "trained on real photos", SYNTH: "trained on synthetic images", MIX: "trained on real and synthetic together"}


def words(kind, other="real"):
    return dict(none="no real difference", up="mix clearly higher", down="mix clearly lower")[kind]


def diff_cell(span, label, diff, lo, hi, kind, extra):
    def pct(x):
        return max(0.0, min(100.0, (x + span) / (2 * span) * 100))
    cls = {"none": "", "up": " clear up", "down": " clear down"}[kind]
    rng = f"{sgn(lo)} to {sgn(hi)}"
    tip_x = f"Range {rng}" + (f" · {extra}" if extra else "")
    return (f'<div class="diff{cls}" tabindex="0" role="img" '
            f'aria-label="{esc(f"mix minus real, {label}: {sgn(diff)} points, range {rng}, {words(kind)}")}" '
            f'data-v="{esc(sgn(diff) + " points")}" data-l="{esc("mix minus real · " + label)}" data-x="{esc(tip_x)}">'
            f'<span class="strip"><i class="rail"></i><i class="zero"></i>'
            f'<i class="wh" style="left:{pct(lo):.2f}%;width:{pct(hi) - pct(lo):.2f}%"></i>'
            f'<i class="dot" style="left:{pct(diff):.2f}%"></i></span>'
            f'<span class="dtxt"><b>{sgn(diff)}</b> <span class="rng">{rng}</span>'
            f'<span class="verdict">{esc(words(kind))}</span></span></div>')


def trow(label, vals, d1, r1, d2, r2):
    """One table line: the three scores, mix minus real and mix minus synthetic, each with range and reading."""
    cells = "".join(f'<td class="n">{v}</td>' for v in vals)
    return (f'<tr><td>{esc(label)}</td>{cells}<td class="n">{d1[0]}</td><td class="r">{d1[1]} to {d1[2]}</td>'
            f'<td>{esc(r1)}</td><td class="n">{d2[0]}</td><td class="r">{d2[1]} to {d2[2]}</td><td>{esc(r2)}</td></tr>')


def build(res, res_real, res_synth):
    sc, cmp_ = res["scores"], {(c["first"], c["second"], c["test"]): c for c in res["comparisons"]}
    nrot = len(res["rotations"])
    tests = ("rt", "st", "all")
    charted = [cmp_[(MIX, REAL, t)]["measures"][m] for t in tests for m, *_ in ROWS]
    ends = [abs(v) for x in charted for v in (x["diff_pooled"], *x["ci95"])]
    if res_real:
        ends += [abs(v) for k, *_ in RES_ROWS for v in (res_real["all"][k]["diff_b_minus_a"], *res_real["all"][k]["ci95"])]
    span = max(10, int(math.ceil(max(ends) / 10.0)) * 10)
    panels, table = [], []

    def read(x, first="mix", second="real"):
        kind = kind_of(x["diff_pooled"], *x["ci95"], x["verdict"])
        w = dict(none="no real difference", up=f"{first} clearly higher", down=f"{first} clearly lower")[kind]
        return kind, f'{w} ({first} ahead in {x["folds_a_ahead"]} of {nrot} rounds)'

    def cv_panel(t, title, sub):
        a_, b_ = cmp_[(MIX, REAL, t)], cmp_[(MIX, SYNTH, t)]
        rows = []
        table.append(f'<tr class="g"><th colspan="10">{esc(title)} (mean of {nrot} rounds)</th></tr>')
        for m, name, unit, guess in ROWS:
            s = {k: sc[k][t][m] for k in (REAL, SYNTH, MIX)}
            x, y = a_["measures"][m], b_["measures"][m]
            kind, reading = read(x)
            _k2, reading2 = read(y, "mix", "synth")
            label = f"{name} ({unit})"
            rounds = lambda v: f"{nrot} rounds: " + ", ".join(num(q) for q in v["per_fold"])  # noqa: E731
            bars = (bar_line("base", "real", WHO[REAL], s[REAL]["mean"], label, rounds(s[REAL]))
                    + bar_line("new", "synth", WHO[SYNTH], s[SYNTH]["mean"], label, rounds(s[SYNTH]))
                    + bar_line("mix", "mix", WHO[MIX], s[MIX]["mean"], label, rounds(s[MIX])))
            ahead = f'mix ahead of real in {x["folds_a_ahead"]} of {nrot} rounds'
            rows.append(row(name, unit, guess, bars, diff_cell(span, name, x["diff_pooled"], *x["ci95"], kind, ahead)))
            table.append(trow(label, [num(s[k]["mean"]) for k in (REAL, SYNTH, MIX)],
                              (sgn(x["diff_pooled"]), sgn(x["ci95"][0]), sgn(x["ci95"][1])), reading,
                              (sgn(y["diff_pooled"]), sgn(y["ci95"][0]), sgn(y["ci95"][1])), reading2))
        panels.append(f'<section class="panel"><h3>{esc(title)}</h3><p class="sub">{esc(sub)}</p>{"".join(rows)}</section>')

    n = res["n_test"]
    share = round(100 * n["rt"] / n["all"])
    cv_panel("rt", f"Test 1, real photos: {n['rt']:,} test photos, {nrot} rounds",
             "Score out of 100, higher is better. This is the test that matters for the robots.")
    cv_panel("st", f"Test 2, synthetic images: {n['st']:,} test images, {nrot} rounds",
             "Score out of 100, higher is better. Synthetic images made from photos that no model had seen.")
    cv_panel("all", f"Test 3, real and synthetic together: {n['all']:,} test images, {nrot} rounds",
             f"The two tests pooled: {share}% real photos, {100 - share}% synthetic images.")

    if res_real and res_synth:
        rows = []
        for part, title, charted_ in (("all", f"Final models on the {res_real['all']['n']:,} reserve photos never used before", True),
                                      ("new_scenes", f"The {res_real['new_scenes']['n']:,} reserve photos from new scenes only", False)):
            table.append(f'<tr class="g"><th colspan="10">{esc(title)} (% of photos, one trained model of each kind)</th></tr>')
            for k, name, guess in RES_ROWS:
                x, y = res_real[part][k], res_synth[part][k]
                assert x["acc_b"] == y["acc_b"], (part, k)
                d, (lo, hi) = x["diff_b_minus_a"], x["ci95"]
                kind = kind_of(d, lo, hi)
                kind2 = kind_of(y["diff_b_minus_a"], *y["ci95"])
                extra = f'only real right on {x["only_a_right"]} photos, only mix right on {x["only_b_right"]}'
                extra2 = f'only synth right on {y["only_a_right"]} photos, only mix right on {y["only_b_right"]}'
                if charted_:
                    bars = (bar_line("base", "real", WHO[REAL], x["acc_a"], name + " (%)", "")
                            + bar_line("new", "synth", WHO[SYNTH], y["acc_a"], name + " (%)", "")
                            + bar_line("mix", "mix", WHO[MIX], x["acc_b"], name + " (%)", ""))
                    rows.append(row(name, "% of photos", guess, bars, diff_cell(span, name, d, lo, hi, kind, extra)))
                table.append(trow(name, [num(x["acc_a"]), num(y["acc_a"]), num(x["acc_b"])],
                                  (sgn(d), sgn(lo), sgn(hi)), f"{words(kind)} ({extra})",
                                  (sgn(y["diff_b_minus_a"]), sgn(y["ci95"][0]), sgn(y["ci95"][1])), f"{words(kind2)} ({extra2})"))
        panels.append(f'<section class="panel"><h3>Final models on the {res_real["all"]["n"]:,} reserve photos never used before</h3>'
                      '<p class="sub">Share of these real photos answered right, %. One trained model of each kind.</p>'
                      f'{"".join(rows)}</section>')

    # table only: the second reading of the mixed model
    for t in tests:
        a_, b_ = cmp_[(MIX2, REAL, t)], cmp_[(MIX2, SYNTH, t)]
        table.append(f'<tr class="g"><th colspan="10">Second reading, {esc(res["tests"][t])}: mix chooses its settings on real '
                     'and synthetic validation images pooled</th></tr>')
        for m, name, unit, _g in ROWS:
            x, y = a_["measures"][m], b_["measures"][m]
            table.append(trow(f"{name} ({unit})", [num(sc[k][t][m]["mean"]) for k in (REAL, SYNTH, MIX2)],
                              (sgn(x["diff_pooled"]), sgn(x["ci95"][0]), sgn(x["ci95"][1])), read(x)[1],
                              (sgn(y["diff_pooled"]), sgn(y["ci95"][0]), sgn(y["ci95"][1])), read(y, "mix", "synth")[1]))

    def pct(x):
        return max(0.0, min(100.0, (x + span) / (2 * span) * 100))
    demo = ('<span class="strip" aria-hidden="true"><i class="rail"></i><i class="zero"></i>'
            f'<i class="wh" style="left:{pct(-0.45 * span):.1f}%;width:{pct(0.15 * span) - pct(-0.45 * span):.1f}%"></i>'
            f'<i class="dot" style="left:{pct(-0.15 * span):.1f}%"></i>'
            f'<span class="tk l">{MINUS}{span}</span><span class="tk c">0</span><span class="tk r">+{span}</span></span>')
    ntr = res["n_train_per_rotation"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Real photos and synthetic images together</title><style>{CSS}{EXTRA_CSS}</style></head><body>
<figure class="viz" id="viz" style="margin:0">
<div class="legend"><span class="key"><i class="sw base"></i><span><b>real</b>: trained on real photos only</span></span>
<span class="key"><i class="sw new"></i><span><b>synth</b>: trained on synthetic images only</span></span>
<span class="key"><i class="sw mix"></i><span><b>mix</b>: trained on both together</span></span>
<span class="key"><i class="gk"></i><span>guessing level</span></span></div>
<div class="howto">{demo}<p>Dot: the measured difference, mix minus real, in points. Line: the range the real
difference could be in. A line that crosses 0 means no real difference.</p></div>
{"".join(panels)}
<p class="note">Same network and recipe for all three; only the training images change. In every round the test images
come from scenes that no model saw in training. Training images per round: real {min(ntr["real"]):,} to
{max(ntr["real"]):,}, synthetic {min(ntr["synth"]):,} to {max(ntr["synth"]):,}, mix {min(ntr["mix"]):,} to
{max(ntr["mix"]):,}. Bars are the mean of the {nrot} rounds; the difference is computed on all test images together.
The real and synthetic models are the runs of the previous test, not trained again.</p>
<details class="tv"><summary>Show the numbers as a table</summary><div class="tw"><table>
<thead><tr><th>Measure</th><th class="n">real</th><th class="n">synth</th><th class="n">mix</th>
<th class="n">mix {MINUS} real</th><th class="r">Range (95%)</th><th>Reading</th>
<th class="n">mix {MINUS} synth</th><th class="r">Range (95%)</th><th>Reading</th></tr></thead><tbody>
{"".join(table)}</tbody></table></div></details>
<div id="tip" hidden><span class="t1"></span><span class="t2"></span><span class="t3"></span></div>
</figure><script>{DARK_JS}{JS}</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--reserve-real", default=None, help="reserve comparison, A = real final model, B = mixed final model")
    ap.add_argument("--reserve-synth", default=None, help="reserve comparison, A = synthetic-only final model, B = mixed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.results))
    rr = json.load(open(a.reserve_real)) if a.reserve_real else None
    rs = json.load(open(a.reserve_synth)) if a.reserve_synth else None
    page = build(res, rr, rs)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {a.out} ({len(page):,} characters)")


if __name__ == "__main__":
    main()
