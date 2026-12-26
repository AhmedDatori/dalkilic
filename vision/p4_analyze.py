# Dalkılıç capstone, final vision round, phase 4: validation-only choices, test reading, results table, group bootstrap. See vision/README.md.
"""Phase 4: compare all models and regimes (light work, CPU).
Fine-tuning: for each model x head set-up and rotation, the backbone LR and the epoch are chosen on the validation fold only
(val_score = mean macro F1 of the heads); the test fold's prediction at that choice is then read once.
usage: python p4_analyze.py SPLIT_CSV FEATURE_DIR FROZEN_DIR FINETUNE_RUNS_DIR OUT_DIR"""
import csv, glob, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import confusion, scores

split_csv, fdir, frozen, ftdir, out = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
EL, DM = ['Wall', 'Beam', 'Slab', 'Column'], ['Low', 'Medium', 'High']
sub = {r['image_id']: r for r in csv.DictReader(open(split_csv)) if r['role'] == 'subset'}
BRIDGE = {'dacl10k v2 via Hugging Face Voxel51/dacl10k', 'bridge_reports'}
def src_group(s): return 'team' if s == 'team dataset' else ('bridge' if s in BRIDGE else 'building / other')
feat_info = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(fdir, '*.json')) if not f.endswith('failed.json')}
MODELS = sorted(feat_info)

# ---------- predictions per photo, one table per (model, regime) ----------
preds = {}   # (model, regime) -> dict(image_id -> dict(rot, el_true, el_pred, dm_true, dm_pred))
meta = {}
for m in MODELS:
    for reg, name in (('knn', 'A kNN'), ('logreg', 'B logistic')):
        p = os.path.join(frozen, f'{m}__{reg}__pred.csv')
        if not os.path.exists(p): continue
        d = {}
        for r in csv.DictReader(open(p)):
            d[r['image_id']] = dict(rot=int(r['rotation']), el_true=int(r['el_true']), el_pred=int(r['el_pred']),
                                    dm_true=int(r['dm_true']), dm_pred=int(r['dm_pred']))
        preds[(m, name)] = d
        j = json.load(open(os.path.join(frozen, f'{m}__{reg}.json')))
        meta[(m, name)] = dict(choices=[{h: x['heads'][h]['chosen'] for h in x['heads']} for x in j['rotations']])
runs = defaultdict(list)
for f in glob.glob(os.path.join(ftdir, '*.json')):
    if f.endswith('.failed.json'): continue
    j = json.load(open(f)); runs[(j['model'], j['heads'], j['rotation'])].append((j, f[:-5] + '.npz'))
missing = []
for m in MODELS:
    for heads, name in (('element', 'C fine-tune, element head'), ('both', 'C fine-tune, both heads')):
        d, ch = {}, []
        for rot in range(5):
            cand = runs.get((m, heads, rot), [])
            if len(cand) < 2: missing.append(f'{m} {heads} r{rot}: {len(cand)} of 2 LRs')
            if not cand: continue
            best = max(((h['val_score'], j['backbone_lr'], h['epoch'], j, npz) for j, npz in cand for h in j['history']), key=lambda t: t[0])
            _, lr, ep, j, npz = best
            z = np.load(npz)
            ch.append(dict(rotation=rot, lr=lr, epoch=ep, val_score=round(best[0], 4), train_seconds=j['train_seconds']))
            el = z['test_element'][ep - 1].astype(np.float32).argmax(1)
            dm = z['test_damage'][ep - 1].astype(np.float32).argmax(1) if 'test_damage' in z.files else None
            for k, u in enumerate(z['test_ids']):
                r = sub[str(u)]
                d[str(u)] = dict(rot=rot, el_true=int(r['element_index']), el_pred=int(el[k]), dm_true=int(r['damage_index']),
                                 dm_pred=None if dm is None else int(dm[k]))
        if d: preds[(m, name)] = d; meta[(m, name)] = dict(choices=ch)

# ---------- per-photo predictions of every model x regime (selected settings), with source ----------
with open(os.path.join(out, 'predictions_selected.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh); wr.writerow(['model', 'regime', 'image_id', 'source', 'accepted_by', 'group', 'test_rotation', 'element_true', 'element_pred', 'damage_true', 'damage_pred'])
    for (m, name), d in sorted(preds.items()):
        for u, x in sorted(d.items()):
            wr.writerow([m, name, u, sub[u]['source'], sub[u]['accepted_by'], sub[u]['group'], x['rot'], EL[x['el_true']], EL[x['el_pred']],
                         DM[x['dm_true']], '' if x['dm_pred'] is None else DM[x['dm_pred']]])

# ---------- metrics ----------
rows = []
pooled = {}
for (m, name), d in preds.items():
    rec = dict(model=m, regime=name, params_backbone=feat_info[m]['params_backbone'], images_per_s=feat_info[m].get('images_per_s_bs64_bf16'),
               licence=feat_info[m].get('licence', ''), n_test=len(d), rotations_done=len({v['rot'] for v in d.values()}))
    per = defaultdict(list)
    for rot in range(5):
        v = [x for x in d.values() if x['rot'] == rot]
        if not v: continue
        e = scores([x['el_true'] for x in v], [x['el_pred'] for x in v], 4)
        per['element_acc'].append(e['acc']); per['element_macro_f1'].append(e['macro_f1'])
        if v[0]['dm_pred'] is not None:
            s = scores([x['dm_true'] for x in v], [x['dm_pred'] for x in v], 3)
            per['damage_acc'].append(s['acc']); per['damage_macro_f1'].append(s['macro_f1']); per['damage_high_recall'].append(s['recall'][2])
            per['both_right'].append(float(np.mean([x['el_true'] == x['el_pred'] and x['dm_true'] == x['dm_pred'] for x in v])))
    for k, v in per.items():
        rec[k + '_mean'] = round(float(np.mean(v)), 4); rec[k + '_std'] = round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 4)
    v = list(d.values())
    pe = scores([x['el_true'] for x in v], [x['el_pred'] for x in v], 4)
    pd_ = scores([x['dm_true'] for x in v], [x['dm_pred'] for x in v], 3) if v[0]['dm_pred'] is not None else None
    pooled[f'{m} | {name}'] = dict(element=pe, damage=pd_)
    for i, c in enumerate(EL): rec[f'F1_{c}'] = pe['f1'][i]
    if pd_:
        for i, c in enumerate(DM): rec[f'F1_{c}'] = pd_['f1'][i]
    # errors by source group (pooled)
    for g in ('team', 'bridge', 'building / other'):
        w = [x for u, x in d.items() if src_group(sub[u]['source']) == g]
        rec[f'n_{g}'] = len(w)
        rec[f'element_acc_{g}'] = round(float(np.mean([x['el_true'] == x['el_pred'] for x in w])), 4) if w else None
        if w and w[0]['dm_pred'] is not None:
            rec[f'damage_acc_{g}'] = round(float(np.mean([x['dm_true'] == x['dm_pred'] for x in w])), 4)
    rows.append(rec)
rows.sort(key=lambda r: (r['regime'], -r.get('element_macro_f1_mean', 0)))
cols = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
with open(os.path.join(out, 'results_table.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
json.dump(pooled, open(os.path.join(out, 'pooled_confusions.json'), 'w'))
json.dump({f'{m} | {n}': v for (m, n), v in meta.items()}, open(os.path.join(out, 'choices.json'), 'w'), indent=1)

# ---------- paired bootstrap over fold groups ----------
grp = {u: r['group'] for u, r in sub.items()}
groups = sorted(set(grp.values())); gi = {g: i for i, g in enumerate(groups)}
def per_photo(d, key):
    ids = sorted(d)
    if key == 'element': return ids, np.array([d[u]['el_true'] for u in ids]), np.array([d[u]['el_pred'] for u in ids]), 4
    return ids, np.array([d[u]['dm_true'] for u in ids]), np.array([d[u]['dm_pred'] for u in ids]), 3
def macro_f1_w(y, p, k, wts):
    f = []
    for c in range(k):
        tp = (wts * ((y == c) & (p == c))).sum(); fp = (wts * ((y != c) & (p == c))).sum(); fn = (wts * ((y == c) & (p != c))).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1e-12))
    return float(np.mean(f))
rng = np.random.default_rng(20261218)
B = 2000
boot = {}
for head, key in (('element', 'element_macro_f1_mean'), ('damage', 'damage_macro_f1_mean')):
    cand = [r for r in rows if r.get(key) is not None and r['rotations_done'] == 5]
    top = sorted(cand, key=lambda r: -r[key])[:4]
    if len(top) < 2: continue
    draws = rng.integers(0, len(groups), size=(B, len(groups)))
    counts = np.stack([np.bincount(dr, minlength=len(groups)) for dr in draws])  # (B, G) times each group drawn
    base = top[0]; res = []
    _, yb, pb, k = per_photo(preds[(base['model'], base['regime'])], head)
    for other in top[1:]:
        ids, yo, po, _ = per_photo(preds[(other['model'], other['regime'])], head)
        g = np.array([gi[grp[u]] for u in ids])
        diffs = np.array([macro_f1_w(yb, pb, k, counts[b][g]) - macro_f1_w(yo, po, k, counts[b][g]) for b in range(B)])
        res.append(dict(leader=f"{base['model']} | {base['regime']}", other=f"{other['model']} | {other['regime']}",
                        diff_pooled=round(macro_f1_w(yb, pb, k, np.ones(len(g))) - macro_f1_w(yo, po, k, np.ones(len(g))), 4),
                        ci95=[round(float(np.quantile(diffs, .025)), 4), round(float(np.quantile(diffs, .975)), 4)],
                        share_leader_better=round(float((diffs > 0).mean()), 3)))
    boot[head] = res
json.dump(dict(B=B, resample='fold groups (photos of one building/specimen/scene move together)', results=boot),
          open(os.path.join(out, 'bootstrap.json'), 'w'), indent=1)
json.dump(dict(missing_runs=missing), open(os.path.join(out, 'missing.json'), 'w'), indent=1)
for r in rows:
    print(f"{r['model']:14s} {r['regime']:28s} el F1 {r.get('element_macro_f1_mean', 0):.3f}±{r.get('element_macro_f1_std', 0):.3f}"
          f"  dm F1 {r.get('damage_macro_f1_mean', float('nan')):.3f}±{r.get('damage_macro_f1_std', float('nan')):.3f}"
          f"  High rec {r.get('damage_high_recall_mean', float('nan')):.3f}  both {r.get('both_right_mean', float('nan')):.3f}  rot {r['rotations_done']}")
print('missing runs', len(missing)); print(json.dumps(boot, indent=1)[:3000])
