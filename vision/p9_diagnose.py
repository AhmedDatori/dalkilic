#!/usr/bin/env python3
# Dalkılıç capstone, final vision round, phase 9 (20 Dec 2026): diagnosis of why the real-photo score stays near 70 / 58 (no training). See vision/README.md.
"""Why does the score on real photos stay near 70 / 58? A diagnosis from files that already exist. No training, no GPU.

  python3 clean_cv/p9_diagnose.py --study predictions_selected.csv --labels labels.csv --p8 results.json \
      --res448 comparison.json --out diagnosis.json [--chart tried_chart.html]

Inputs: the study's per-photo test predictions (05_results/predictions_selected.csv: 11 networks x 4 set-ups, 1,704
photos), the label table of the dataset, the results of phase 8 (08_real_plus_synth/results.json) and the 448 px
comparison (06_res448/comparison.json).

It answers, with numbers:
- what every change tried so far gave (other networks, CNN-type networks, a vote of the best four, a bigger picture,
  synthetic images), as mean macro F1 over the same five test folds;
- how often the best networks give one and the same answer that differs from the label;
- which classes are mixed up, and how far off the damage answers are;
- whether the mistakes sit in one photo source;
- how many people stand behind a label.
"""
import argparse
import collections
import csv
import html
import json
import statistics

EL, DM = ["Wall", "Beam", "Slab", "Column"], ["Low", "Medium", "High"]
REG = "C fine-tune, both heads"
LEADERS = ["dinov3_s", "dinov3_splus", "eupe_s", "siglino_30m"]
CNN = ["dinov3_cnxt_t", "eupe_cnxt_t"]
TARGET = {"el": 85.0, "dm": 70.0}          # the project's target (20 Dec 2026): element 85 to 90, damage above 70


def macro_f1(pairs, names):
    out = []
    for a in names:
        tp = sum(t == a and p == a for t, p in pairs)
        fp = sum(t != a and p == a for t, p in pairs)
        fn = sum(t == a and p != a for t, p in pairs)
        if tp + fn:
            out.append(2 * tp / max(2 * tp + fp + fn, 1e-12))
    return 100 * sum(out) / len(out)


def fold_mean(ids, fold, truth, pred, names):
    per = []
    for f in sorted(set(fold.values())):
        sel = [i for i in ids if fold[i] == f]
        per.append(macro_f1([(truth[i], pred[i]) for i in sel], names))
    return dict(mean=round(statistics.mean(per), 2), sd=round(statistics.stdev(per), 2), per_fold=[round(x, 2) for x in per])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--p8", required=True)
    ap.add_argument("--res448", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chart")
    a = ap.parse_args()

    by = collections.defaultdict(dict)
    for r in csv.DictReader(open(a.study)):
        if r["regime"] == REG:
            by[r["model"]][r["image_id"]] = r
    models = sorted(by)
    ids = sorted(by["dinov3_s"])
    n = len(ids)
    assert all(sorted(by[m]) == ids for m in models) and n == 1704, (n, len(models))
    fold = {i: by["dinov3_s"][i]["test_rotation"] for i in ids}
    lab = {r["image_id"]: r for r in csv.DictReader(open(a.labels))}
    p8 = json.load(open(a.p8))
    r448 = json.load(open(a.res448))["comparison"]
    D = dict(n_photos=n, n_networks=len(models), set_up=REG, leaders=LEADERS, targets=TARGET)

    # ---- the two labels, one after the other
    tried = {}
    for key, tcol, pcol, names in (("el", "element_true", "element_pred", EL), ("dm", "damage_true", "damage_pred", DM)):
        truth = {i: by["dinov3_s"][i][tcol] for i in ids}
        pred = {m: {i: by[m][i][pcol] for i in ids} for m in models}
        per_model = {m: fold_mean(ids, fold, truth, pred[m], names) for m in models}

        def vote(ms):
            out = {}
            for i in ids:
                c = collections.Counter(pred[m][i] for m in ms)
                top = max(c.values())
                cands = [x for x in names if c.get(x, 0) == top]
                out[i] = pred["dinov3_s"][i] if pred["dinov3_s"][i] in cands else cands[0]   # ties: today's model decides
            return out
        v4, v11 = vote(LEADERS), vote(models)
        una = [i for i in ids if len({pred[m][i] for m in LEADERS}) == 1]
        una_wrong = [i for i in una if pred[LEADERS[0]][i] != truth[i]]
        all_wrong = [i for i in ids if all(pred[m][i] != truth[i] for m in LEADERS)]
        same_wrong = [i for i in all_wrong if len({pred[m][i] for m in LEADERS}) == 1]
        never = [i for i in ids if all(pred[m][i] != truth[i] for m in models)]
        p = pred["dinov3_s"]
        acc = 100 * sum(p[i] == truth[i] for i in ids) / n
        conf = [[sum(truth[i] == x and p[i] == y for i in ids) for y in names] for x in names]
        pairs = collections.Counter(tuple(sorted((truth[i], p[i]))) for i in ids if p[i] != truth[i])
        others = [m for m in models if m != "dinov3_s"]
        best_other = max(others, key=lambda m: per_model[m]["mean"])
        best_cnn = max(CNN, key=lambda m: per_model[m]["mean"])
        D[key] = dict(
            per_network=per_model,
            best_other_network=dict(name=best_other, **per_model[best_other]),
            best_cnn_network=dict(name=best_cnn, **per_model[best_cnn]),
            vote_of_4=fold_mean(ids, fold, truth, v4, names), vote_of_11=fold_mean(ids, fold, truth, v11, names),
            dinov3_s_accuracy=round(acc, 1),
            four_leaders_same_answer=dict(photos=len(una), pct=round(100 * len(una) / n, 1),
                                          match_label_pct=round(100 * (len(una) - len(una_wrong)) / len(una), 1),
                                          label_says_otherwise=len(una_wrong),
                                          label_says_otherwise_pct_of_all=round(100 * len(una_wrong) / n, 1)),
            four_leaders_all_wrong=dict(photos=len(all_wrong), pct=round(100 * len(all_wrong) / n, 1),
                                        same_wrong_answer_pct=round(100 * len(same_wrong) / len(all_wrong), 1)),
            no_network_of_11_right=dict(photos=len(never), pct=round(100 * len(never) / n, 1)),
            accuracy_if_every_unanimous_disagreement_were_a_label_mistake=round(acc + 100 * len(una_wrong) / n, 1),
            confusion_rows_true_cols_pred=dict(names=names, table=conf,
                                               recall_pct=[round(100 * conf[k][k] / sum(conf[k]), 1) for k in range(len(names))]),
            mistakes_by_pair=[dict(pair=list(k), photos=v, pct_of_mistakes=round(100 * v / sum(pairs.values()), 1))
                              for k, v in pairs.most_common()])
        s448 = r448[key]
        sc = p8["scores"]
        tried[key] = [
            dict(row="today", **per_model["dinov3_s"]),
            dict(row="other", name=best_other, **per_model[best_other]),
            dict(row="cnn", name=best_cnn, **per_model[best_cnn]),
            dict(row="vote4", **D[key]["vote_of_4"]),
            dict(row="px448", mean=s448["mean_sd_448"][0], sd=s448["mean_sd_448"][1], per_fold=s448["per_fold_448"]),
            dict(row="synth", mean=sc["synth|sv"]["rt"][key]["mean"], sd=sc["synth|sv"]["rt"][key]["sd"]),
            dict(row="mix", mean=sc["mix|rv"]["rt"][key]["mean"], sd=sc["mix|rv"]["rt"][key]["sd"]),
        ]
        # the study file must give the numbers the 448 comparison recorded for the same model
        assert abs(per_model["dinov3_s"]["mean"] - s448["mean_sd_224"][0]) < 0.06, (key, per_model["dinov3_s"], s448["mean_sd_224"])
    D["tried"] = tried
    D["repeat_of_todays_model_in_phase_7"] = {k: p8["scores"]["real|rv"]["rt"][k]["mean"] for k in ("el", "dm")}

    # ---- damage: how far off, and read as two classes
    t = {i: by["dinov3_s"][i]["damage_true"] for i in ids}
    p = {i: by["dinov3_s"][i]["damage_pred"] for i in ids}
    off = collections.Counter(abs(DM.index(p[i]) - DM.index(t[i])) for i in ids)
    D["damage_distance"] = {k: dict(photos=off[v], pct=round(100 * off[v] / n, 1)) for k, v in (("exact", 0), ("one_level_off", 1), ("two_levels_off", 2))}
    two = {}
    for name, pos in (("High_against_the_rest", {"High"}), ("Low_against_the_rest", {"Low"})):
        tt = [(t[i] in pos, p[i] in pos) for i in ids]
        two[name] = dict(accuracy=round(100 * sum(x == y for x, y in tt) / n, 1), macro_f1=round(macro_f1(tt, [True, False]), 1))
    D["damage_read_as_two_classes"] = two

    # ---- sources and label reviews
    src = collections.defaultdict(list)
    for i in ids:
        src[lab[i]["source"]].append(i)
    rows = []
    for s, sel in sorted(src.items(), key=lambda kv: -len(kv[1])):
        if len(sel) < 50:
            continue
        rows.append(dict(source=s, photos=len(sel),
                         element_acc=round(100 * sum(by["dinov3_s"][i]["element_pred"] == by["dinov3_s"][i]["element_true"] for i in sel) / len(sel), 1),
                         damage_acc=round(100 * sum(by["dinov3_s"][i]["damage_pred"] == by["dinov3_s"][i]["damage_true"] for i in sel) / len(sel), 1)))
    D["sources"] = dict(n_sources=len(src), with_50_photos_or_more=rows,
                        element_acc_range=[min(r["element_acc"] for r in rows), max(r["element_acc"] for r in rows)],
                        damage_acc_range=[min(r["damage_acc"] for r in rows), max(r["damage_acc"] for r in rows)])
    D["label_review_count"] = dict(collections.Counter(lab[i]["review_count"] for i in ids))
    D["label_accepted_by"] = dict(collections.Counter(lab[i]["accepted_by"] for i in ids))
    json.dump(D, open(a.out, "w"), indent=1)
    print("wrote", a.out)
    for key in ("el", "dm"):
        d = D[key]
        print(key, "today", d["per_network"]["dinov3_s"]["mean"], "| best other", d["best_other_network"]["name"], d["best_other_network"]["mean"],
              "| best CNN", d["best_cnn_network"]["name"], d["best_cnn_network"]["mean"], "| vote4", d["vote_of_4"]["mean"], "| vote11", d["vote_of_11"]["mean"])
        print("   leaders one answer:", d["four_leaders_same_answer"], "| all wrong:", d["four_leaders_all_wrong"])
        print("   upper bound if those were label mistakes:", d["accuracy_if_every_unanimous_disagreement_were_a_label_mistake"],
              "| pairs:", [(x["pair"], x["pct_of_mistakes"]) for x in d["mistakes_by_pair"][:3]])
    print("damage distance", D["damage_distance"], D["damage_read_as_two_classes"])
    print("sources", D["sources"]["n_sources"], D["sources"]["element_acc_range"], D["sources"]["damage_acc_range"], "| reviews", D["label_review_count"])
    if a.chart:
        open(a.chart, "w").write(chart(D))
        print("wrote", a.chart)


# ---------------------------------------------------------------- the picture: everything tried, against the target
ROWS = (("today", "Today's model", "DINOv3-S, real photos, 224 px"),
        ("other", "Best of the 10 other networks", None),
        ("cnn", "Best CNN-type network", None),
        ("vote4", "Vote of the 4 best networks", "four models answer together"),
        ("px448", "Bigger picture", "448 px instead of 224"),
        ("synth", "Synthetic images only", "4,008 generated images"),
        ("mix", "Real + synthetic images", "both together"))
NICE = dict(dinov3_s="DINOv3-S", dinov3_splus="DINOv3-S+", eupe_s="EUPE-S", siglino_30m="SigLino-30M", dinov2_s="DINOv2-S",
            dinov3_cnxt_t="DINOv3 ConvNeXt-T", eupe_cnxt_t="EUPE ConvNeXt-T", swin_t="Swin-T", eupe_t="EUPE-T",
            deit_s="DeiT-S", deit_t="DeiT-T")
CSS = """
*{box-sizing:border-box}
.viz{--bar:var(--chart-1,#1b4ed8);--ink:var(--foreground,#27272a);--ink2:var(--muted-foreground,#71717b);
 --line:var(--border,#e4e4e7);font:13px/1.45 var(--font-sans,system-ui,sans-serif);color:var(--ink);margin:0}
.panels{display:grid;grid-template-columns:1fr;gap:30px}
h3{font-size:14px;margin:0 0 2px;font-weight:650}
.sub{color:var(--ink2);font-size:12px;margin:0 0 30px}
.plot{position:relative}
.r{display:grid;grid-template-columns:200px minmax(0,1fr);align-items:center;gap:10px;min-height:36px;padding:2px 0}
.lab{line-height:1.2}.lab b{font-weight:600;font-size:12.5px}.lab span{display:block;color:var(--ink2);font-size:11px}
.r.me .lab b{font-weight:750}
.track{position:relative;height:14px;margin-right:44px}
.bar{position:absolute;left:0;top:0;height:14px;background:var(--bar);border-radius:0 4px 4px 0;min-width:2px}
.val{position:absolute;top:-2px;font-variant-numeric:tabular-nums;font-size:12.5px;font-weight:600;padding-left:6px;white-space:nowrap}
.grid{position:absolute;left:210px;right:44px;top:0;bottom:0;pointer-events:none}
.grid i{position:absolute;top:0;bottom:0;width:1px;background:var(--line)}
.goal{position:absolute;top:-22px;bottom:0;width:0;border-left:2px dashed var(--ink)}
.goal span{position:absolute;top:-2px;left:6px;font-size:11.5px;font-weight:650;white-space:nowrap}
.goal.flip span{left:auto;right:6px}
.axis{position:relative;height:18px;margin:0 44px 0 210px;color:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums}
.axis span{position:absolute;top:3px;transform:translateX(-50%)}
.note{color:var(--ink2);font-size:12px;margin:18px 0 0;max-width:640px}
details{margin-top:10px;font-size:12.5px}summary{cursor:pointer;color:var(--ink2)}
.tw{overflow-x:auto}table{border-collapse:collapse;margin-top:8px;min-width:520px}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--ink2)}
#tip{position:fixed;pointer-events:none;background:var(--popover,#fff);color:var(--popover-foreground,var(--ink));
 border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;max-width:230px;display:none;z-index:5;
 box-shadow:0 4px 14px rgba(0,0,0,.18)}
@media (max-width:700px){.val{left:auto!important;right:-44px;padding-left:0}}
@media (max-width:520px){.r{grid-template-columns:122px minmax(0,1fr);gap:8px}.grid{left:130px;right:40px}
 .track{margin-right:40px}.axis{margin:0 40px 0 130px}.val{right:-40px}}
"""
JS = """
(function(){var tip=document.getElementById('tip');
document.querySelectorAll('.r').forEach(function(r){
 r.addEventListener('mousemove',function(e){tip.textContent=r.dataset.tip;tip.style.display='block';
  var x=Math.min(e.clientX+12,window.innerWidth-240);tip.style.left=x+'px';tip.style.top=(e.clientY+14)+'px'});
 r.addEventListener('mouseleave',function(){tip.style.display='none'});
 r.addEventListener('focus',function(){var b=r.getBoundingClientRect();tip.textContent=r.dataset.tip;tip.style.display='block';
  tip.style.left=(b.left+130)+'px';tip.style.top=(b.bottom+2)+'px'});
 r.addEventListener('blur',function(){tip.style.display='none'})})})();
"""


def chart(D):
    esc = html.escape

    def panel(key, title, unit):
        goal = TARGET[key]
        out = [f"<section><h3>{esc(title)}</h3><p class='sub'>{esc(unit)}</p><div class='plot'>",
               "<div class='grid'>" + "".join(f"<i style='left:{x}%'></i>" for x in (0, 25, 50, 75, 100)) +
               f"<div class='goal{' flip' if goal > 78 else ''}' style='left:{goal}%'><span>your target: {goal:.0f}</span></div></div>"]
        for row in D["tried"][key]:
            _, name, sub = next(r for r in ROWS if r[0] == row["row"])
            if row.get("name"):
                sub = NICE.get(row["name"], row["name"])
            gap = goal - row["mean"]
            tip = f"{name}: {row['mean']:.1f} (± {row['sd']:.1f} over the 5 test folds). {gap:.1f} points below the target of {goal:.0f}."
            out.append(f"<div class='r{' me' if row['row'] == 'today' else ''}' tabindex='0' data-tip='{esc(tip, quote=True)}'>"
                       f"<div class='lab'><b>{esc(name)}</b><span>{esc(sub)}</span></div>"
                       f"<div class='track'><div class='bar' style='width:{row['mean']:.2f}%'></div>"
                       f"<div class='val' style='left:{row['mean']:.2f}%'>{row['mean']:.1f}</div></div></div>")
        out.append("</div><div class='axis'>" + "".join(f"<span style='left:{x}%'>{x}</span>" for x in (0, 25, 50, 75, 100)) + "</div></section>")
        return "".join(out)

    trs = []
    for i, (k, name, sub) in enumerate(ROWS):
        e, d = D["tried"]["el"][i], D["tried"]["dm"][i]
        extra = "" if not e.get("name") else f" ({esc(NICE.get(e['name'], e['name']))} / {esc(NICE.get(d['name'], d['name']))})"
        trs.append(f"<tr><td>{esc(name)}{extra}</td><td>{e['mean']:.1f} ± {e['sd']:.1f}</td><td>{TARGET['el'] - e['mean']:.1f}</td>"
                   f"<td>{d['mean']:.1f} ± {d['sd']:.1f}</td><td>{TARGET['dm'] - d['mean']:.1f}</td></tr>")
    rep = D["repeat_of_todays_model_in_phase_7"]
    note = (f"Every row is tested on the same {D['n_photos']:,} real photos in the same five folds; the score is the mean of the five "
            f"test folds. \"Other networks\" are the 10 other small networks of the study (5 to 29 million parameters), fine-tuned the "
            f"same way. The two synthetic rows were measured against a repeat of today's model that scored {rep['el']:.1f} and {rep['dm']:.1f}.")
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Everything tried so far against the target</title><style>{CSS}</style></head><body>"
            "<figure class='viz' role='group' aria-label='Scores on real test photos for every change tried so far, against the target'>"
            "<div class='panels'>" + panel("el", "Element type", "macro F1 on real test photos, 0 to 100") +
            panel("dm", "Damage level", "macro F1 on real test photos, 0 to 100") + "</div>"
            f"<p class='note'>{esc(note)}</p>"
            "<details><summary>Show the numbers as a table</summary><div class='tw'><table><thead><tr><th>what was tried</th>"
            "<th>element F1</th><th>below target 85</th><th>damage F1</th><th>below target 70</th></tr></thead><tbody>"
            + "".join(trs) + "</tbody></table></div></details><div id='tip' role='status'></div></figure>"
            f"<script>{JS}</script></body></html>")


if __name__ == "__main__":
    main()
