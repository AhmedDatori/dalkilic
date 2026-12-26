# Dalkılıç capstone, final vision round, phase 4 add-on: paired group bootstrap for every pair of fine-tuned models. See vision/README.md.
"""Phase 4 add-on: which gaps between models are real? (light work, CPU)
Reads the per-photo predictions written by p4_analyze.py and writes pairwise.json (all numbers in percentage points):
  - per-fold scores of every model x regime;
  - for every pair of fine-tuned models with both heads: the pooled difference, a paired bootstrap over fold groups
    (same resampling as p4_analyze.py) and the fold-by-fold differences;
  - for every model: both heads against its own frozen backbone (logistic regression), and against its element-head run.
The bootstrap resamples the test photos only. It does not cover the run-to-run variation of training, so the
fold-by-fold view (in how many of the 5 folds the first model is ahead) is given next to it.
usage: python p4_pairwise.py RESULTS_DIR"""
import csv, itertools, json, os, sys
from collections import defaultdict
import numpy as np

rdir = sys.argv[1]
EL, DM = ['Wall', 'Beam', 'Slab', 'Column'], ['Low', 'Medium', 'High']
BOTH, ELONLY, FROZEN = 'C fine-tune, both heads', 'C fine-tune, element head', 'B logistic'
MEASURES = dict(el='element macro F1', dm='damage macro F1', both='both labels right', high='High recall')
B, SEED = 4000, 20261219

P = defaultdict(dict)   # (model, regime) -> image_id -> row
for r in csv.DictReader(open(os.path.join(rdir, 'predictions_selected.csv'))):
    P[(r['model'], r['regime'])][r['image_id']] = r
first = next(iter(P.values())); ids = sorted(first)
for key, d in P.items():   # every table must describe the same photos, folds, groups and true labels
    assert sorted(d) == ids, key
    assert all((d[u]['test_rotation'], d[u]['group'], d[u]['element_true'], d[u]['damage_true']) ==
               (first[u]['test_rotation'], first[u]['group'], first[u]['element_true'], first[u]['damage_true']) for u in ids), key
N = len(ids)
rot = np.array([int(first[u]['test_rotation']) for u in ids])
groups = sorted({first[u]['group'] for u in ids}); gi = {x: i for i, x in enumerate(groups)}
g = np.array([gi[first[u]['group']] for u in ids])
et = np.array([EL.index(first[u]['element_true']) for u in ids]); dt = np.array([DM.index(first[u]['damage_true']) for u in ids])

def macro_f1(y, p, k, w):
    f = []
    for c in range(k):
        tp = (w * ((y == c) & (p == c))).sum(-1); fp = (w * ((y != c) & (p == c))).sum(-1); fn = (w * ((y == c) & (p != c))).sum(-1)
        f.append(2 * tp / np.maximum(2 * tp + fp + fn, 1e-12))
    return np.mean(f, axis=0)

def measures(ep, dp, w):
    """w: (R, N) weights, one row per resample or per fold. Returns measure -> (R,) in percent."""
    out = dict(el=100 * macro_f1(et, ep, 4, w))
    if dp is not None:
        hi = dt == 2
        out.update(dm=100 * macro_f1(dt, dp, 3, w), both=100 * (w * ((et == ep) & (dt == dp))).sum(-1) / w.sum(-1),
                   high=100 * (w * (hi & (dp == 2))).sum(-1) / np.maximum((w * hi).sum(-1), 1e-12))
    return out

rng = np.random.default_rng(SEED)
counts = np.stack([np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups)) for _ in range(B)])
W_BOOT = counts[:, g].astype(np.float32)                                   # (B, N): how often each photo's group was drawn
W_FOLD = np.stack([rot == r for r in range(5)]).astype(np.float32)         # (5, N)
W_ALL = np.ones((1, N), np.float32)

S = {}
for key, d in P.items():
    ep = np.array([EL.index(d[u]['element_pred']) for u in ids])
    dp = np.array([DM.index(d[u]['damage_pred']) for u in ids]) if d[ids[0]]['damage_pred'] != '' else None
    S[key] = dict(fold=measures(ep, dp, W_FOLD), pooled=measures(ep, dp, W_ALL), boot=measures(ep, dp, W_BOOT))

def compare(ka, kb):
    a, b, out = S[ka], S[kb], {}
    for m in MEASURES:
        if m not in a['pooled'] or m not in b['pooled']: continue
        d = a['boot'][m] - b['boot'][m]; fd = a['fold'][m] - b['fold'][m]
        out[m] = dict(diff=round(float(a['pooled'][m][0] - b['pooled'][m][0]), 2),
                      ci95=[round(float(np.quantile(d, .025)), 2), round(float(np.quantile(d, .975)), 2)],
                      share_a_ahead=round(float((d > 0).mean()), 3),
                      fold_diffs=[round(float(v), 1) for v in fd], folds_a_ahead=int((fd > 0).sum()))
    return out

mean = lambda key, m: float(S[key]['fold'][m].mean())
models = sorted({k[0] for k in P if k[1] == BOTH}, key=lambda m: -mean((m, BOTH), 'el'))
reference = max(models, key=lambda m: mean((m, BOTH), 'both'))
pairs = [dict(a=a, b=b, **compare((a, BOTH), (b, BOTH))) for a, b in itertools.combinations(models, 2)]
within = []
for m in models:
    for other in (FROZEN, ELONLY):
        if (m, other) in S: within.append(dict(model=m, a=BOTH, b=other, **compare((m, BOTH), (m, other))))
out = dict(B=B, seed=SEED, n_photos=N, n_groups=len(groups), measures=MEASURES, unit='percentage points; diff = a minus b, pooled over the 5 test folds',
           resample='fold groups (photos of one building/specimen/scene move together); test photos only, training variation not covered',
           reference=reference, reference_rule='fine-tuned model with both heads that has the highest mean of "both labels right"',
           per_fold={f'{k[0]} | {k[1]}': {m: [round(float(v), 2) for v in s['fold'][m]] for m in s['fold']} for k, s in sorted(S.items())},
           pairs=pairs, within_model=within)
json.dump(out, open(os.path.join(rdir, 'pairwise.json'), 'w'), indent=1)

def show(c):
    return '  '.join(f"{m} {c[m]['diff']:+5.1f} [{c[m]['ci95'][0]:+5.1f},{c[m]['ci95'][1]:+5.1f}] {c[m]['folds_a_ahead']}/5" for m in MEASURES if m in c)
print(f'{N} photos, {len(groups)} groups, B {B}; reference (most photos fully right): {reference}')
print('reference minus each other model (pooled difference [95% interval] folds ahead):')
for p in pairs:
    if reference not in (p['a'], p['b']): continue
    c = {m: p[m] for m in MEASURES}
    if p['b'] == reference:   # flip so that the reference comes first
        c = {m: dict(diff=-v['diff'], ci95=[-v['ci95'][1], -v['ci95'][0]], folds_a_ahead=sum(x < 0 for x in v['fold_diffs'])) for m, v in c.items()}
    print(f"  vs {(p['b'] if p['a'] == reference else p['a']):14s} {show(c)}")
print('both heads minus the same model frozen / with the element head only:')
for w in within: print(f"  {w['model']:14s} vs {w['b']:26s} {show(w)}")
