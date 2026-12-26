#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 6: chart of 448 px against 224 px. See vision/README.md.
"""Chart of the 448 px test against the 224 px model.

  python3 clean_cv/p6_chart.py --in DIR --out comparison_chart.html

DIR holds the two result files of the 448 px test (Drive runs/clean_cv_v1/06_res448):
comparison.json (p6_compare.py) and reserve_finals_224_vs_448.json.

Writes one self-contained HTML page: a pair of bars per measure (224 px grey, 448 px blue), the difference
448 minus 224 with its 95% interval, a verdict, and the same numbers as a table. Every number is read from the
two files. The page takes its colours from the host's theme variables and falls back to fixed colours when it
is opened on its own.
"""
import argparse
import html
import json
import os

MINUS = "−"
SPAN = 10.0  # the difference strip runs from -SPAN to +SPAN points


def num(v, nd=1):
    return f"{v:.{nd}f}"


def sgn(v, nd=1):
    s = f"{abs(v):.{nd}f}"
    if float(s) == 0:
        return s
    return ("+" if v > 0 else MINUS) + s


def esc(s):
    return html.escape(str(s), quote=True)


def reading(diff, lo, hi, verdict=None):
    """('none'|'up'|'down', words). For cross-validation the verdict of p6_compare.py decides (interval and folds);
    for the reserve photos there are no folds, so the interval alone decides."""
    clear = (lo > 0 or hi < 0) if verdict is None else verdict.startswith("clear")
    if not clear:
        return "none", "no real difference"
    return ("up", "448 clearly higher") if diff > 0 else ("down", "448 clearly lower")


def pct(x):
    return max(0.0, min(100.0, (x + SPAN) / (2 * SPAN) * 100))


def bar_line(size, value, scale, label, extra, text=None):
    cls = "s448" if size == 448 else "s224"
    shown = text if text is not None else num(value)
    tip_x = f' data-x="{esc(extra)}"' if extra else ""
    return (f'<div class="bl" tabindex="0" role="img" aria-label="{esc(f"{size} px, {label}: {shown}")}" '
            f'data-v="{esc(shown)}" data-l="{esc(f"{size} px · {label}")}"{tip_x}>'
            f'<span class="tag">{size}</span><span class="track">'
            f'<i class="bar {cls}" style="--v:{value / scale:.4f}"></i><span class="val">{esc(shown)}</span></span></div>')


def diff_cell(label, diff, lo, hi, kind, words, extra):
    cls = {"none": "", "up": " clear up", "down": " clear down"}[kind]
    rng = f"{sgn(lo)} to {sgn(hi)}"
    tip_x = f"Range {rng}" + (f" · {extra}" if extra else "")
    return (f'<div class="diff{cls}" tabindex="0" role="img" '
            f'aria-label="{esc(f"448 minus 224, {label}: {sgn(diff)} points, range {rng}, {words}")}" '
            f'data-v="{esc(sgn(diff) + " points")}" data-l="{esc("448 minus 224 · " + label)}" data-x="{esc(tip_x)}">'
            f'<span class="strip"><i class="rail"></i><i class="zero"></i>'
            f'<i class="wh" style="left:{pct(lo):.2f}%;width:{pct(hi) - pct(lo):.2f}%"></i>'
            f'<i class="dot" style="left:{pct(diff):.2f}%"></i></span>'
            f'<span class="dtxt"><b>{sgn(diff)}</b> <span class="rng">{rng}</span>'
            f'<span class="verdict">{esc(words)}</span></span></div>')


def row(name, unit, bars, diff):
    return (f'<div class="row"><div class="name">{esc(name)}<small>{esc(unit)}</small></div>'
            f'<div class="bars">{bars}</div>{diff}</div>')


CSS = """
.viz{--c448:var(--chart-1,#1b4ed8);--c224:var(--muted-foreground,#71717b);--ink:var(--foreground,#27272a);
 --ink2:var(--muted-foreground,#71717b);--surf:var(--background,#fcfcfc);--bad:var(--destructive,#fb2c36);
 --good:var(--success,#10b981);--axis:color-mix(in oklab,var(--ink) 30%,var(--surf));
 --grid:color-mix(in oklab,var(--ink) 11%,var(--surf));position:relative;color:var(--ink);
 font-family:var(--font-sans,system-ui,-apple-system,"Segoe UI",sans-serif);font-size:14px;line-height:1.35}
.viz *{box-sizing:border-box}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:13px}
.key{display:inline-flex;align-items:center;gap:7px}
.sw{display:inline-block;width:14px;height:10px;border-radius:2px}
.sw.s224{background:var(--c224)}.sw.s448{background:var(--c448)}
.howto{display:flex;align-items:flex-start;gap:12px;margin-top:10px;font-size:12.5px;color:var(--ink2)}
.howto p{margin:0;max-width:60ch}
.howto .strip{margin-bottom:16px}
.tk{position:absolute;top:27px;font-size:11px;color:var(--ink2);font-variant-numeric:tabular-nums;white-space:nowrap}
.tk.l{left:0}.tk.c{left:50%;transform:translateX(-50%)}.tk.r{right:0}
.panel{margin-top:22px}
.panel h3{margin:0;font-size:14px;font-weight:600}
.sub{margin:2px 0 6px;font-size:12.5px;color:var(--ink2)}
.row{display:grid;grid-template-columns:150px minmax(0,1fr) 284px;column-gap:16px;align-items:center;
 padding:8px 0;border-top:1px solid var(--grid)}
.name{font-size:13.5px}
.name small{display:block;font-size:12px;color:var(--ink2)}
.bl{display:flex;align-items:stretch;gap:8px;height:18px;border-radius:4px;outline-offset:1px}
.tag{flex:0 0 26px;font-size:12px;line-height:18px;color:var(--ink2);text-align:right;font-variant-numeric:tabular-nums}
.track{flex:1 1 auto;min-width:0;display:flex;align-items:center;gap:6px;border-left:1px solid var(--axis)}
.bar{display:block;flex:0 0 auto;height:12px;width:calc((100% - 46px) * var(--v));border-radius:0 4px 4px 0}
.bar.s224{background:var(--c224)}.bar.s448{background:var(--c448)}
.bl:hover .bar,.bl:focus-visible .bar{filter:brightness(1.18)}
.val{font-size:12.5px;font-variant-numeric:tabular-nums}
.diff{display:flex;align-items:center;gap:10px;border-radius:4px;outline-offset:2px}
.strip{position:relative;flex:0 0 130px;width:130px;height:28px}
.rail{position:absolute;left:0;right:0;top:50%;height:1px;background:var(--grid)}
.zero{position:absolute;left:50%;top:3px;bottom:3px;width:1px;background:var(--axis)}
.wh{position:absolute;top:50%;height:2px;margin-top:-1px;border-radius:1px;background:var(--ink2)}
.dot{position:absolute;top:50%;width:12px;height:12px;margin:-6px 0 0 -6px;border:2px solid var(--surf);
 border-radius:50%;background:var(--ink)}
.diff.down .wh,.diff.down .dot{background:var(--bad)}
.diff.up .wh,.diff.up .dot{background:var(--good)}
.diff:hover .dot,.diff:focus-visible .dot{transform:scale(1.25)}
.dtxt{min-width:0;font-size:12.5px;line-height:1.3}
.dtxt b{font-weight:600;font-variant-numeric:tabular-nums}
.rng{color:var(--ink2);font-variant-numeric:tabular-nums;white-space:nowrap}
.verdict{display:block;color:var(--ink2)}
.clear .verdict{color:var(--ink);font-weight:600}
.down .verdict::before{content:"\\25BC\\00A0";color:var(--bad)}
.up .verdict::before{content:"\\25B2\\00A0";color:var(--good)}
.strip.none{visibility:hidden}
.bl:focus-visible,.diff:focus-visible,.tv summary:focus-visible{outline:2px solid var(--ring,#1b4ed8)}
.note{margin:14px 0 0;font-size:12px;color:var(--ink2);max-width:86ch}
.tv{margin-top:12px;font-size:12.5px}
.tv summary{cursor:pointer;color:var(--ink2);width:max-content;border-radius:4px}
.tw{overflow-x:auto;margin-top:8px}
.tv table{border-collapse:collapse;width:100%;min-width:560px;font-variant-numeric:tabular-nums}
.tv th,.tv td{padding:5px 10px 5px 0;text-align:left;border-top:1px solid var(--grid);vertical-align:top}
.tv thead th{border-top:0;color:var(--ink2);font-weight:500}
.tv .g th{padding-top:12px;font-weight:600}
.tv td.n,.tv th.n{text-align:right;white-space:nowrap}
.tv td.r,.tv th.r{white-space:nowrap}
#tip{position:absolute;z-index:5;pointer-events:none;max-width:280px;padding:8px 10px;border-radius:8px;
 background:var(--popover,#fff);color:var(--popover-foreground,#27272a);border:1px solid var(--border,#e4e4e7);
 box-shadow:0 6px 20px rgba(0,0,0,.18);font-size:12.5px;line-height:1.35}
#tip[hidden]{display:none}
#tip .t1{display:block;font-size:15px;font-weight:600;font-variant-numeric:tabular-nums}
#tip .t2,#tip .t3{display:block;color:var(--ink2)}
@media (max-width:560px){
 .row{grid-template-columns:minmax(0,1fr);row-gap:6px}
 .name small{display:inline;margin-left:6px}
 .strip.none{display:none}
}
"""

JS = """
(function(){
  var root=document.getElementById('viz'),tip=document.getElementById('tip');
  var t1=tip.querySelector('.t1'),t2=tip.querySelector('.t2'),t3=tip.querySelector('.t3');
  function show(el,x,y){
    t1.textContent=el.dataset.v||'';t2.textContent=el.dataset.l||'';
    t3.textContent=el.dataset.x||'';t3.hidden=!el.dataset.x;tip.hidden=false;
    var r=root.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight;
    var left=x-r.left+12,top=y-r.top-h-10;
    if(left+w>r.width)left=Math.max(0,r.width-w);
    if(top<0)top=y-r.top+18;
    tip.style.left=left+'px';tip.style.top=top+'px';
  }
  function hide(){tip.hidden=true}
  root.querySelectorAll('[data-v]').forEach(function(el){
    el.addEventListener('pointermove',function(e){show(el,e.clientX,e.clientY)});
    el.addEventListener('pointerleave',hide);
    el.addEventListener('focus',function(){var b=el.getBoundingClientRect();show(el,b.left+Math.min(b.width/2,110),b.top)});
    el.addEventListener('blur',hide);
  });
})();
"""


def build(comp, res, n_reserve=604, n_new=381):
    c = comp["comparison"]
    n_photos = comp["n_photos"]
    cv_rows = [("el", "Element type", "macro F1"), ("dm", "Damage level", "macro F1"),
               ("both", "Both labels right", "% of photos"), ("high", "High damage caught", "recall, %")]
    panels, table = [], []

    # 1. cross-validation
    rows = []
    table.append(f'<tr class="g"><th colspan="6">Fair test: cross-validation on the same {n_photos:,} photos '
                 f'(mean of 5 rounds)</th></tr>')
    for key, name, unit in cv_rows:
        t = c[key]
        a, b = t["mean_sd_224"][0], t["mean_sd_448"][0]
        d, (lo, hi) = t["diff_448_minus_224_pooled"], t["ci95"]
        kind, words = reading(d, lo, hi, t["verdict"])
        ahead = f'448 ahead in {t["folds_448_ahead"]} of 5 rounds'
        label = f"{name} ({unit})"
        bars = (bar_line(224, a, 100, label, "5 rounds: " + ", ".join(num(x) for x in t["per_fold_224"]))
                + bar_line(448, b, 100, label, "5 rounds: " + ", ".join(num(x) for x in t["per_fold_448"])))
        rows.append(row(name, unit, bars, diff_cell(name, d, lo, hi, kind, words, ahead)))
        table.append(f'<tr><td>{esc(label)}</td><td class="n">{num(a)}</td><td class="n">{num(b)}</td>'
                     f'<td class="n">{sgn(d)}</td><td class="r">{sgn(lo)} to {sgn(hi)}</td><td>{esc(words)} ({esc(ahead)})</td></tr>')
    panels.append(f'<section class="panel"><h3>Fair test: the same {n_photos:,} photos, 5 rounds for each size</h3>'
                  f'<p class="sub">Score out of 100, higher is better. Bars start at 0.</p>{"".join(rows)}</section>')

    # 2. reserve photos (charted) and its new-scenes part (table only)
    res_rows = [("element_acc", "Element type right"), ("damage_acc", "Damage level right"), ("both_right", "Both right")]
    rows = []
    for part, title, charted in (("all", f"Final models on the {n_reserve:,} reserve photos never used before", True),
                                 ("new_scenes", f"The {n_new:,} reserve photos from new scenes only", False)):
        table.append(f'<tr class="g"><th colspan="6">{esc(title)} (% of photos)</th></tr>')
        for key, name in res_rows:
            t = res[part][key]
            a, b, d, (lo, hi) = t["acc_224"], t["acc_448"], t["diff_448_minus_224"], t["ci95"]
            kind, words = reading(d, lo, hi)
            extra = ""
            if "only_224_right" in t:
                extra = f'only 224 right on {t["only_224_right"]} photos, only 448 right on {t["only_448_right"]}'
            if charted:
                bars = bar_line(224, a, 100, name + " (%)", "") + bar_line(448, b, 100, name + " (%)", "")
                rows.append(row(name, "% of photos", bars, diff_cell(name, d, lo, hi, kind, words, extra)))
            table.append(f'<tr><td>{esc(name)}</td><td class="n">{num(a)}</td><td class="n">{num(b)}</td>'
                         f'<td class="n">{sgn(d)}</td><td class="r">{sgn(lo)} to {sgn(hi)}</td>'
                         f'<td>{esc(words)}{" (" + esc(extra) + ")" if extra else ""}</td></tr>')
    panels.append(f'<section class="panel"><h3>Final models on the {n_reserve:,} reserve photos never used before</h3>'
                  '<p class="sub">Share of these photos answered right, %. One trained model per size.</p>'
                  f'{"".join(rows)}</section>')

    # 3. speed
    sp = comp["speed"]["benchmark_idle_gpu"]
    s224, s448 = sp["224"]["images_per_s_bs64_bf16"], sp["448"]["images_per_s_bs64_bf16"]
    m224, m448 = sp["224"]["train_step_peak_gb_bs32"], sp["448"]["train_step_peak_gb_bs32"]
    scale = max(s224, s448) * 1.0
    slower = f"448 is {s224 / s448:.1f}× slower"
    bars = (bar_line(224, s224, scale, "photos per second", "", f"{round(s224):,}")
            + bar_line(448, s448, scale, "photos per second", "", f"{round(s448):,}"))
    cell = (f'<div class="diff clear down"><span class="strip none"></span><span class="dtxt">'
            f'<span class="verdict">{esc(slower)}</span></span></div>')
    panels.append(f'<section class="panel"><h3>Speed on the {esc(sp["gpu"].replace("NVIDIA ", ""))} GPU</h3>'
                  f'<p class="sub">Photos read per second, higher is better.</p>'
                  f'{row("Photos per second", "batch of 64", bars, cell)}</section>')
    table.append(f'<tr class="g"><th colspan="6">Speed and memory ({esc(sp["gpu"])})</th></tr>')
    table.append(f'<tr><td>Photos per second</td><td class="n">{round(s224):,}</td><td class="n">{round(s448):,}</td>'
                 f'<td class="n"></td><td></td><td>{esc(slower)}</td></tr>')
    table.append(f'<tr><td>Training memory, GB</td><td class="n">{num(m224)}</td><td class="n">{num(m448)}</td>'
                 f'<td class="n"></td><td></td><td>448 needs {m448 / m224:.1f}× more</td></tr>')

    demo = ('<span class="strip" aria-hidden="true"><i class="rail"></i><i class="zero"></i>'
            f'<i class="wh" style="left:{pct(-2.5):.1f}%;width:{pct(4.5) - pct(-2.5):.1f}%"></i>'
            f'<i class="dot" style="left:{pct(1):.1f}%"></i>'
            f'<span class="tk l">{MINUS}{SPAN:.0f}</span><span class="tk c">0</span><span class="tk r">+{SPAN:.0f}</span></span>')
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>448 px against 224 px</title><style>{CSS}</style></head><body>
<figure class="viz" id="viz" style="margin:0">
<div class="legend"><span class="key"><i class="sw s224"></i><span><b>224 px</b>: the model we had</span></span>
<span class="key"><i class="sw s448"></i><span><b>448 px</b>: the new test</span></span></div>
<div class="howto">{demo}<p>Dot: the measured difference, 448 minus 224, in points. Line: the range the real
difference could be in. A line that crosses 0 means no real difference.</p></div>
{"".join(panels)}
<p class="note">In the fair test the bars are the mean of the 5 rounds and the difference is computed on all
{n_photos:,} photos together, so it can differ from the gap between the bars by a few tenths. The two final models
are single runs and also differ in learning rate and training length.</p>
<details class="tv"><summary>Show the numbers as a table</summary><div class="tw"><table>
<thead><tr><th>Measure</th><th class="n">224 px</th><th class="n">448 px</th><th class="n">448 {MINUS} 224</th>
<th class="r">Range (95%)</th><th>Reading</th></tr></thead><tbody>{"".join(table)}</tbody></table></div></details>
<div id="tip" hidden><span class="t1"></span><span class="t2"></span><span class="t3"></span></div>
</figure><script>{JS}</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="src", required=True, help="folder with comparison.json and reserve_finals_224_vs_448.json")
    ap.add_argument("--out", required=True, help="HTML file to write")
    ap.add_argument("--n-reserve", type=int, default=604, help="number of reserve photos (not in the result files)")
    ap.add_argument("--n-new", type=int, default=381, help="reserve photos from new scenes (not in the result files)")
    a = ap.parse_args()
    comp = json.load(open(os.path.join(a.src, "comparison.json")))
    res = json.load(open(os.path.join(a.src, "reserve_finals_224_vs_448.json")))
    page = build(comp, res, a.n_reserve, a.n_new)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {a.out} ({len(page):,} characters)")


if __name__ == "__main__":
    main()
