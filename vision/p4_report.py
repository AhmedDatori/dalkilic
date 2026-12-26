# Dalkılıç capstone, final vision round, phase 4: plain-English HTML report of phases 1-4. See vision/README.md.
"""Phase 4 report: plain-English HTML from the p4_analyze outputs (light work).
usage: python p4_report.py RESULTS_DIR AUDIT_DIR SPLIT_REPORT_JSON DETECTOR_EVAL_JSON OUT_HTML"""
import csv, html, json, os, sys
from collections import Counter

rdir, adir, srep, devj, out = sys.argv[1:6]
rows = list(csv.DictReader(open(f'{rdir}/results_table.csv')))
pooled = json.load(open(f'{rdir}/pooled_confusions.json'))
boot = json.load(open(f'{rdir}/bootstrap.json'))
choices = json.load(open(f'{rdir}/choices.json'))
missing = json.load(open(f'{rdir}/missing.json'))['missing_runs']
pw = json.load(open(f'{rdir}/pairwise.json')) if os.path.exists(f'{rdir}/pairwise.json') else None   # from p4_pairwise.py
sp = json.load(open(srep)); dev = json.load(open(devj))['detectors']
excl = list(csv.DictReader(open(f'{adir}/exclusions.csv')))
dupsets = list(csv.DictReader(open(f'{adir}/duplicate_sets.csv')))
NAMES = dict(dinov2_s='DINOv2 ViT-S/14', siglino_30m='SigLino-30M (TII)', eupe_t='EUPE ViT-T (Meta)', eupe_s='EUPE ViT-S (Meta)',
             eupe_cnxt_t='EUPE ConvNeXt-T (Meta)', dinov3_s='DINOv3 ViT-S/16', dinov3_splus='DINOv3 ViT-S+/16',
             dinov3_cnxt_t='DINOv3 ConvNeXt-T', deit_s='DeiT-S', deit_t='DeiT-T', swin_t='Swin-T')
COL = {'B logistic': 'var(--s1)', 'C fine-tune, element head': 'var(--s2)', 'C fine-tune, both heads': 'var(--s3)'}
f = lambda r, k: float(r[k]) if r.get(k) not in (None, '', 'None') else None
e = html.escape

def fmt(r, k, pct=True):
    m, s = f(r, k + '_mean'), f(r, k + '_std')
    if m is None: return '–'
    return f'{100 * m:.1f} ± {100 * s:.1f}' if pct else f'{m:.3f} ± {s:.3f}'

def dotchart(metric, regimes, title):
    models = sorted({r['model'] for r in rows}, key=lambda m: -max([f(r, metric + '_mean') or 0 for r in rows if r['model'] == m]))
    W, rowh, left, right = 760, 26, 190, 40
    vals = [f(r, metric + '_mean') for r in rows if r['regime'] in regimes and f(r, metric + '_mean') is not None]
    lo = max(0, min(vals) - 0.08); hi = min(1, max(vals) + 0.06)
    x = lambda v: left + (v - lo) / (hi - lo) * (W - left - right)
    H = 30 + rowh * len(models) + 30
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{e(title)}" class="chart">']
    t = lo - lo % 0.05 + 0.05
    while t < hi:
        g.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="20" y2="{H - 28}" class="grid"/><text x="{x(t):.1f}" y="{H - 12}" class="tick" text-anchor="middle">{100 * t:.0f}%</text>')
        t += 0.05
    for i, m in enumerate(models):
        y = 30 + rowh * i + rowh / 2
        g.append(f'<text x="{left - 10}" y="{y + 4:.1f}" class="lab" text-anchor="end">{e(NAMES.get(m, m))}</text>')
        for k, reg in enumerate(regimes):
            r = next((r for r in rows if r['model'] == m and r['regime'] == reg), None)
            if not r or f(r, metric + '_mean') is None: continue
            mu, sd = f(r, metric + '_mean'), f(r, metric + '_std'); yy = y + (k - (len(regimes) - 1) / 2) * 7
            g.append(f'<g class="dot"><title>{e(NAMES.get(m, m))} · {e(reg)}: {100 * mu:.1f}% ± {100 * sd:.1f} (5 rotations)</title>'
                     f'<line x1="{x(max(lo, mu - sd)):.1f}" x2="{x(min(hi, mu + sd)):.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{COL[reg]}" stroke-width="2"/>'
                     f'<circle cx="{x(mu):.1f}" cy="{yy:.1f}" r="4.5" fill="{COL[reg]}" stroke="var(--surface)" stroke-width="2"/>'
                     f'<rect x="{x(mu) - 9:.1f}" y="{yy - 9:.1f}" width="18" height="18" fill="transparent"/></g>')
    g.append('</svg>')
    leg = ''.join(f'<span class="key"><i style="background:{COL[r]}"></i>{e(r)}</span>' for r in regimes)
    return f'<figure><figcaption>{e(title)}</figcaption><div class="legend">{leg}</div>{"".join(g)}<p class="note">Dot = mean over the 5 rotations; line = ± one standard deviation. Hover a dot for the value; exact numbers are in the table below.</p></figure>'

def conf_table(c, labels):
    mx = max(max(r) for r in c) or 1
    h = ['<table class="conf"><tr><th>true \\ pred.</th>' + ''.join(f'<th>{l}</th>' for l in labels) + '<th>recall</th></tr>']
    for i, r in enumerate(c):
        tot = sum(r) or 1
        h.append(f'<tr><th>{labels[i]}</th>' + ''.join(
            f'<td style="background:color-mix(in oklab, var(--seq) {int(85 * v / mx)}%, var(--surface))" class="{"hi" if v / mx > .55 else ""}">{v}</td>' for v in r)
            + f'<td>{100 * r[i] / tot:.0f}%</td></tr>')
    return ''.join(h) + '</table>'

regimes_order = ['A kNN', 'B logistic', 'C fine-tune, element head', 'C fine-tune, both heads']
def main_table():
    h = ['<table class="data"><tr><th>model</th><th>backbone parameters</th><th>photos / s</th><th>regime</th><th>element accuracy</th><th>element macro F1</th>'
         '<th>damage accuracy</th><th>damage macro F1</th><th>High recall</th><th>both labels right</th></tr>']
    for m in sorted({r['model'] for r in rows}, key=lambda m: NAMES.get(m, m)):
        for reg in regimes_order:
            r = next((r for r in rows if r['model'] == m and r['regime'] == reg), None)
            if not r: continue
            h.append(f'<tr><td>{e(NAMES.get(m, m))}</td><td>{int(r["params_backbone"]) / 1e6:.1f} M</td><td>{float(r["images_per_s"]):.0f}</td><td>{e(reg)}'
                     f'{"" if int(r["rotations_done"]) == 5 else " (" + r["rotations_done"] + "/5 rotations)"}</td>'
                     f'<td>{fmt(r, "element_acc")}</td><td>{fmt(r, "element_macro_f1")}</td><td>{fmt(r, "damage_acc")}</td>'
                     f'<td>{fmt(r, "damage_macro_f1")}</td><td>{fmt(r, "damage_high_recall")}</td><td>{fmt(r, "both_right")}</td></tr>')
    return ''.join(h) + '</table>'

def leaders(metric, n=3, regs=None):
    c = [r for r in rows if f(r, metric + '_mean') is not None and int(r['rotations_done']) == 5 and (regs is None or r['regime'] in regs)]
    return sorted(c, key=lambda r: -f(r, metric + '_mean'))[:n]

def source_table(lead):
    h = ['<table class="data"><tr><th>model · regime</th><th>team photos (n)</th><th>element acc · team</th><th>element acc · bridge</th><th>element acc · building/other</th>'
         '<th>damage acc · team</th><th>damage acc · bridge</th><th>damage acc · building/other</th></tr>']
    for r in lead:
        p = lambda k: '–' if f(r, k) is None else f'{100 * f(r, k):.1f}%'
        h.append(f'<tr><td>{e(NAMES.get(r["model"], r["model"]))} · {e(r["regime"])}</td><td>{r["n_team"]}</td><td>{p("element_acc_team")}</td><td>{p("element_acc_bridge")}</td>'
                 f'<td>{p("element_acc_building / other")}</td><td>{p("damage_acc_team")}</td><td>{p("damage_acc_bridge")}</td><td>{p("damage_acc_building / other")}</td></tr>')
    return ''.join(h) + '</table>'

def boot_table(head):
    res = boot['results'].get(head, [])
    if not res: return '<p>Not enough finished runs for the comparison.</p>'
    h = [f'<table class="data"><tr><th>leader</th><th>compared with</th><th>difference in macro F1 (points)</th><th>95% interval</th><th>share of resamples where the leader is ahead</th></tr>']
    for r in res:
        nm = lambda t: e(NAMES.get(t.split(' | ')[0], t.split(' | ')[0]) + ' · ' + t.split(' | ')[1])
        h.append(f'<tr><td>{nm(r["leader"])}</td><td>{nm(r["other"])}</td><td>{100 * r["diff_pooled"]:+.1f}</td><td>{100 * r["ci95"][0]:+.1f} to {100 * r["ci95"][1]:+.1f}</td><td>{100 * r["share_leader_better"]:.0f}%</td></tr>')
    return ''.join(h) + '</table>'

PW_COLS = [('el', 'element macro F1'), ('dm', 'damage macro F1'), ('both', 'both labels right'), ('high', 'High recall')]
def pw_cell(c, flip=False):
    """difference (95% interval) · folds ahead; bold when the interval excludes zero and at least 4 of the 5 folds agree."""
    if not c: return '<td>–</td>'
    d, (lo, hi), k = c['diff'], c['ci95'], c['folds_a_ahead']
    if flip: d, lo, hi, k = -d, -hi, -lo, sum(x < 0 for x in c['fold_diffs'])
    clear = (lo > 0 and k >= 4) or (hi < 0 and k <= 1)
    return f'<td class="{"clear" if clear else ""}">{d:+.1f} ({lo:+.1f} to {hi:+.1f}) · {k}/5</td>'

def pair_table():
    ref = pw['reference']
    h = [f'<table class="data"><tr><th>{e(NAMES.get(ref, ref))} minus …</th>' + ''.join(f'<th>{t}</th>' for _, t in PW_COLS) + '</tr>']
    for p in pw['pairs']:
        if ref not in (p['a'], p['b']): continue
        other = p['b'] if p['a'] == ref else p['a']
        h.append(f'<tr><td>{e(NAMES.get(other, other))}</td>' + ''.join(pw_cell(p.get(k), p['b'] == ref) for k, _ in PW_COLS) + '</tr>')
    return ''.join(h) + '</table>'

def gain_table():
    by = {(w['model'], w['b']): w for w in pw['within_model']}
    h = ['<table class="data"><tr><th>model</th>' + ''.join(f'<th>{t}</th>' for _, t in PW_COLS) + '<th>element macro F1:<br>both heads minus element head only</th></tr>']
    for m in dict.fromkeys(w['model'] for w in pw['within_model']):
        fz, eo = by.get((m, 'B logistic'), {}), by.get((m, 'C fine-tune, element head'), {})
        h.append(f'<tr><td>{e(NAMES.get(m, m))}</td>' + ''.join(pw_cell(fz.get(k)) for k, _ in PW_COLS) + pw_cell(eo.get('el')) + '</tr>')
    return ''.join(h) + '</table>'

def high_f1_move():
    """Largest change of the High-class F1 (pooled) among the models whose High recall fell after fine-tuning."""
    ch = []
    for m in {r['model'] for r in rows}:
        a, b = pooled.get(f'{m} | B logistic'), pooled.get(f'{m} | C fine-tune, both heads')
        if a and b and a['damage'] and b['damage'] and b['damage']['recall'][2] < a['damage']['recall'][2]:
            ch.append(abs(b['damage']['f1'][2] - a['damage']['f1'][2]))
    return f'{100 * max(ch):.1f}' if ch else '0'

pw_html = '' if not pw else f'''
<h4>Every other model against the one with the most photos fully right</h4>
<p>{e(NAMES.get(pw["reference"], pw["reference"]))} with both heads has the highest share of photos with both labels right, so it serves as the yardstick here (a yardstick, not a verdict).
Each cell: its score minus the other model's score in points, pooled over the 5 test folds; the 95% interval from the same paired bootstrap ({pw["B"]} resamples);
and in how many of the 5 folds it is ahead. <b>Bold</b> = the interval excludes zero and at least 4 of the 5 folds agree.
The bootstrap resamples the test photos only and does not cover the run-to-run variation of training, so a gap backed by the interval alone is weak evidence.
The same numbers for every pair of models are in <code>pairwise.json</code>.</p>
{pair_table()}
<h4>What full fine-tuning adds to each model</h4>
<p>Both heads, fine-tuned, minus the same backbone frozen with logistic regression (same reading as above).
The last column shows what adding the damage head does to the element score.</p>
{gain_table()}
<p class="note">High recall often falls after fine-tuning because most fine-tuned models answer "High" less often and with higher precision:
where the recall fell, the F1 of the High class moved by {high_f1_move()} points at most.</p>'''

el_lead = leaders('element_macro_f1', 3); dm_lead = leaders('damage_macro_f1', 3); both_lead = leaders('both_right', 3)
pool_parts = []
for r in sorted({x['model'] + ' | ' + x['regime'] for x in el_lead + dm_lead}):
    p = pooled[r]; m, reg = r.split(' | ')
    pool_parts.append(f'<div class="card"><h4>{e(NAMES.get(m, m))} · {e(reg)}</h4><p>Element (F1 per class: ' + ', '.join(f'{c} {100 * v:.0f}%' for c, v in zip(['Wall', 'Beam', 'Slab', 'Column'], p['element']['f1'])) + ')</p>'
                      + conf_table(p['element']['confusion'], ['Wall', 'Beam', 'Slab', 'Column'])
                      + ('' if not p['damage'] else '<p>Damage (F1 per class: ' + ', '.join(f'{c} {100 * v:.0f}%' for c, v in zip(['Low', 'Medium', 'High'], p['damage']['f1'])) + ')</p>'
                         + conf_table(p['damage']['confusion'], ['Low', 'Medium', 'High'])) + '</div>')
n_dup = sum('duplicate' in x['reason'] for x in excl); n_np = sum('not a photograph' in x['reason'] for x in excl)
n_both = sum('not a photograph' in x['reason'] and 'duplicate' in x['reason'] for x in excl); n_ai = sum('AI-generated' in x['reason'] for x in excl)
dt = ''.join(f'<tr><td>{e(d)}</td><td>{r["auc"]:.2f}</td>' + ''.join(f'<td>{100 * r["at"][k]["caught_generated"]:.1f}%</td>' for k in ('0.005', '0.010', '0.020')) + '</tr>' for d, r in dev.items())
lic = {r['model']: r['licence'] for r in rows}
dup_photo = {}   # one entry per photo that was in the set more than once (rows of duplicate_sets.csv are copies)
for r in dupsets: dup_photo.setdefault(r['kept'], [int(x) for x in r['labels_in_set'].split('|')])   # label_id = element * 3 + damage
n_sets = len(dup_photo); n_conf = sum(len(i) > 1 for i in dup_photo.values())
n_conf_el = sum(len({x // 3 for x in i}) > 1 for i in dup_photo.values()); n_conf_dm = sum(len({x % 3 for x in i}) > 1 for i in dup_photo.values())
css = '''
.viz-root{color-scheme:light;--surface:#ffffff;--text:#191919;--text2:#666666;--grid:#e6e6e6;--s1:#257de0;--s2:#f47230;--s3:#00b894;--seq:#257de0}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface:#191919;--text:#efefef;--text2:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--seq:#338ced}}
body{margin:0} .viz-root{background:var(--surface);color:var(--text);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:auto;padding:24px 28px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:32px 0 8px;border-bottom:1px solid var(--grid);padding-bottom:4px} h4{margin:4px 0}
.note,figcaption{color:var(--text2);font-size:13px} figcaption{font-weight:600;color:var(--text);font-size:15px}
table{border-collapse:collapse;margin:8px 0 16px;font-size:13px} th,td{border:1px solid var(--grid);padding:4px 7px;text-align:right} td{white-space:nowrap} th{background:color-mix(in oklab,var(--grid) 50%,var(--surface))}
td:first-child,th:first-child{text-align:left} .conf{font-size:12px} .conf td{min-width:34px;text-align:center;padding:3px 5px} .conf th{padding:3px 5px} .conf td.hi{color:#fff}
.chart{width:100%;height:auto} .chart .grid{stroke:var(--grid)} .chart .tick,.chart .lab{fill:var(--text2);font-size:12px} .chart .lab{fill:var(--text)}
.dot:hover circle{r:6} .legend{display:flex;gap:16px;font-size:13px;margin:4px 0} .key i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(350px,1fr));gap:12px} .card{border:1px solid var(--grid);border-radius:6px;padding:8px 12px}
.data td.clear{font-weight:700}
figure,.card,tr{break-inside:avoid} h2,h4{break-after:avoid}
.box{border-left:4px solid var(--s1);padding:6px 12px;background:color-mix(in oklab,var(--s1) 7%,var(--surface))}
'''
H = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clean-start crack classification: model comparison</title><style>{css}</style></head><body><div class="viz-root">
<h1>Clean-start crack classification: model comparison</h1>
<p class="note">Phases 1–4 of the clean restart. Balanced real photos, 5-fold cross-validation with fold groups, 11 models under 30 M parameters,
three ways of using each. This report presents the results; <b>it does not pick the winner</b>: that choice is made together.</p>

<h2>1. What went into the study</h2>
<p>The clean real set has 2,373 photos. Before training, <b>{len(excl)} photos were set aside</b> (nothing deleted): {n_dup} duplicate copies of another photo
(the largest copy kept), {n_np} things that are not photographs (report figures, strain maps, collages, a screenshot, drawn-on photos;
{n_both} of them also duplicates) and {n_ai} photos flagged by an AI-image detector whose origin could not be vouched for.
The {n_dup} copies belong to {n_sets} photos that were in the set more than once; for {n_conf} of those {n_sets} photos the copies did not all carry the same label
(the element differed in {n_conf_el}, the damage level in {n_conf_dm}): a labelling issue worth a look.</p>
<p>The smallest class after this was Slab/High with {sp["n_per_class"]} photos, so <b>{sp["n_per_class"]} photos per class</b> were drawn at random
(seed {sp["seed_draw"]}): {sp["subset_size"]} photos in the study, {sp["reserve"]} held in reserve. Photos of one building, specimen, document or scene
were kept in one fold group ({sp["groups_in_subset"]} groups; none crosses folds). Fold sizes: {", ".join(map(str, sp["fold_sizes"]))}.
Each of the 5 rotations tests on one fold, picks settings on the next fold, and trains on the other three.</p>
<p><b>AI-image check.</b> Detectors were tested on 1,265 photos that are real by origin and 372 of the project's own generated images (same resize and WebP step):</p>
<table class="data"><tr><th>detector</th><th>ROC AUC</th><th>caught at 0.5% false alarms</th><th>at 1%</th><th>at 2%</th></tr>{dt}</table>
<p class="box">Even the best detector misses about 9 of 10 generated images at a 1% false-alarm rate. It cannot prove the set is free of AI images,
and the 8 photos it set aside may all be false alarms. Every flagged photo is on a sheet in <code>01_audit/set_aside/</code> so that the team can overrule the rule.</p>

<h2>2. Main results</h2>
<p>Element = Wall / Beam / Slab / Column (4 classes, chance 25%). Damage = Low / Medium / High (3 classes, chance 33%).
Macro F1 averages the classes equally. "Both labels right" needs element and damage right on the same photo (12 combinations, chance about 8%).
All numbers are mean ± standard deviation over the 5 test folds. Settings (k, C, learning rate, epoch) were chosen on validation folds only.</p>
{dotchart("element_macro_f1", ["B logistic", "C fine-tune, element head", "C fine-tune, both heads"], "Element macro F1 by model")}
{dotchart("damage_macro_f1", ["B logistic", "C fine-tune, both heads"], "Damage macro F1 by model")}
{main_table()}
<p class="note">Regimes: A = frozen backbone + nearest neighbours (cosine); B = frozen backbone + logistic regression; C = full fine-tuning
(AdamW, 15 epochs, backbone LR 3e-5 or 1e-4, head LR 1e-3, label smoothing 0.1), with an element head only or with element + damage heads.
Photos per second: frozen backbone, batch 64, bfloat16, one L4 GPU.</p>
{"<p class='box'>Not finished: " + e("; ".join(missing)) + "</p>" if missing else ""}

<h2>3. The leaders up close</h2>
<p>Pooled over the 5 test folds (every study photo is tested exactly once).</p><div class="cards">{"".join(pool_parts)}</div>

<h2>4. Are the leaders really different?</h2>
<p>Paired bootstrap ({boot["B"]} resamples of whole fold groups, so photos of one building move together), on the pooled test predictions.</p>
<h4>Element</h4>{boot_table("element")}<h4>Damage</h4>{boot_table("damage")}
{pw_html}

<h2>5. Errors by source</h2>
<p>Team photos were labelled under the older rubric (accepted by the team, no second review), so they are reported apart.
Bridge = bridge inspection sources; everything else is buildings and other structures.</p>
{source_table(list({(r["model"], r["regime"]): r for r in el_lead + dm_lead}.values()))}

<h2>6. Licences</h2>
<p>{"; ".join(f"{e(NAMES.get(m, m))}: {e(l)}" for m, l in sorted(lic.items()))}.</p>

<h2>7. Recommendation (for discussion, not a decision)</h2>
<ol>
<li><b>Fine-tuning pays off on the element label, less on damage.</b> For the four leading models full fine-tuning adds about 3 to 4 points of element
macro F1 over the frozen backbone with logistic regression, and 3 to 5.5 points of "both labels right"; nearest neighbours trail by 5 to 10 points everywhere.
On damage their gain is 1 to 4 points, and for most of the 11 models the damage gain stays inside the noise. Adding the damage head costs almost nothing on element
(within one standard deviation for every leader), so one model with both heads is a fair default.</li>
<li><b>The top group is a statistical tie.</b> Element macro F1: DINOv3-S+ 70.7, DINOv3-S 70.7 (element head) / 70.2 (both heads), EUPE-S 69.5,
SigLino-30M 69.0–69.3, all ± 1–2 points. Damage macro F1: SigLino 58.7, DINOv3-S 57.8, EUPE-ConvNeXt-T (frozen) 57.6, EUPE-S 57.4.
In the paired bootstrap every gap among the leaders is under 1.5 points and every 95% interval crosses zero: the data cannot separate them.
Both labels right: DINOv3-S 42.2, SigLino 41.0, DINOv3-S+ 40.3, EUPE-S 40.2 (chance about 8).
Below that group the gaps are real: against DINOv3-S, the six models from DINOv2-S down are clearly behind on element and on both labels right,
and EUPE-ConvNeXt-T on both labels right only (table "Every other model against…" in section 4).</li>
<li><b>So the choice can rest on practical points:</b>
<ul><li><b>DINOv3-S/16</b> (21.6 M, about 1,450 photos/s): most photos with both labels right (42.2%) and the highest High recall of the four leaders
(68%, but it swings from 53% to 81% between folds); DINOv3 licence (Meta's own terms, read on 19 Dec 2026: not limited to research use,
military and weapons uses are banned, and a copy passed on must carry the same agreement).</li>
<li><b>SigLino-30M</b> (28.6 M, about 610 photos/s, the slowest): best damage score; Apache-2.0, the most permissive licence of the leaders.</li>
<li><b>DINOv3-S+/16</b> (28.7 M): ties on element, weaker on damage (bridge photos especially).</li>
<li><b>EUPE-S and EUPE-ConvNeXt-T</b>: competitive (EUPE-ConvNeXt-T is the best frozen model), but the licence is non-commercial research only.</li>
<li>DINOv2-S, Swin-T, DINOv3-ConvNeXt-T, EUPE-T, DeiT-S and DeiT-T are 2 to 10 points behind.</li></ul>
A reasonable shortlist for the joint decision is <b>DINOv3-S</b> and <b>SigLino-30M</b>, with DINOv3-S+ and EUPE-S as alternates.</li>
<li><b>What limits every model:</b> Medium damage is the hard class (F1 about 0.43–0.47 for all leaders: it is confused with both Low and High);
among elements, Column is easiest (F1 about 0.77–0.79). For {n_conf} of the {n_sets} photos that were in the set more than once, the copies carried different labels (element in {n_conf_el}, damage level in {n_conf_dm}):
a small sample, but it says that label noise is likely a large part of the ceiling.</li>
<li><b>Caveats:</b> 142 photos per class (each test fold about 340 photos), so a 1–2 point gap is within noise. Four classes lost photos to the clean-up.
The 108 team photos in the study (older rubric, single review) score about the same as the rest, so they do not distort the comparison.
The AI-image check cannot guarantee a clean set. The damage-only control was skipped to stay within the unit budget.</li>
</ol>
</div></body></html>'''
open(out, 'w').write(H)
print('wrote', out)
