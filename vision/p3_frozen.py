# Dalkılıç capstone, final vision round, phase 3: frozen regimes A (kNN) and B (logistic regression). See vision/README.md.
"""Phase 3, regimes A (kNN, cosine) and B (logistic regression) on frozen backbone features. Light work (CPU).
Per rotation r: train = three folds, val = fold r+1, test = fold r. k or C chosen on val macro F1 per head; test read once.
usage: python p3_frozen.py FEATURE_DIR SPLIT_CSV OUT_DIR"""
import csv, json, os, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import scores

fdir, split_csv, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
rows = [r for r in csv.DictReader(open(split_csv)) if r['role'] == 'subset']
ids = [r['image_id'] for r in rows]
fold = np.array([int(r['fold']) for r in rows])
Y = dict(element=np.array([int(r['element_index']) for r in rows]), damage=np.array([int(r['damage_index']) for r in rows]))
K = dict(element=4, damage=3)
KS = [1, 3, 5, 7, 11, 15, 21, 31]
CS = [0.001, 0.01, 0.1, 1.0, 10.0]
models = sorted(f[:-4] for f in os.listdir(fdir) if f.endswith('.npz'))


def knn_predict(Xtr, ytr, Xq, k, ncls):
    s = Xq @ Xtr.T
    nn = np.argpartition(-s, kth=min(k, len(Xtr) - 1), axis=1)[:, :k]
    votes = np.zeros((len(Xq), ncls))
    for j in range(k):
        np.add.at(votes, (np.arange(len(Xq)), ytr[nn[:, j]]), 1 + 1e-3 * s[np.arange(len(Xq)), nn[:, j]])  # ties -> closer
    return votes / votes.sum(1, keepdims=True)


summary = []
for m in models:
    z = np.load(os.path.join(fdir, m + '.npz'))
    pos = {u: i for i, u in enumerate(z['ids'])}
    X = z['feats'][[pos[u] for u in ids]].astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    for regime in ('knn', 'logreg'):
        if os.path.exists(os.path.join(out, f'{m}__{regime}__pred.csv')):
            continue  # resumable
        t0 = time.time()
        preds = []
        res = dict(model=m, regime=regime, rotations=[])
        for r in range(5):
            te, va = fold == r, fold == (r + 1) % 5
            tr = ~(te | va)
            rot = dict(rotation=r, heads={})
            prob_te = {}
            for h in ('element', 'damage'):
                y = Y[h]; best = None
                if regime == 'knn':
                    for k in KS:
                        p = knn_predict(X[tr], y[tr], X[va], k, K[h]); s = scores(y[va], p.argmax(1), K[h])['macro_f1']
                        if best is None or s > best[0]: best = (s, k)
                    pt = knn_predict(X[tr], y[tr], X[te], best[1], K[h])
                else:
                    sc = StandardScaler().fit(X[tr]); A, B, Cq = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
                    for c in CS:
                        clf = LogisticRegression(C=c, max_iter=3000).fit(A, y[tr])
                        s = scores(y[va], clf.predict(B), K[h])['macro_f1']
                        if best is None or s > best[0]: best = (s, c, clf)
                    pt = best[2].predict_proba(Cq)
                prob_te[h] = pt
                rot['heads'][h] = dict(chosen=best[1], val_macro_f1=round(best[0], 4), test=scores(y[te], pt.argmax(1), K[h]))
            both = (prob_te['element'].argmax(1) == Y['element'][te]) & (prob_te['damage'].argmax(1) == Y['damage'][te])
            rot['both_right'] = float(both.mean())
            res['rotations'].append(rot)
            for j, i in enumerate(np.where(te)[0]):
                preds.append([ids[i], rows[i]['source'], rows[i]['accepted_by'], r, Y['element'][i], int(prob_te['element'][j].argmax()),
                              Y['damage'][i], int(prob_te['damage'][j].argmax()),
                              *np.round(prob_te['element'][j], 4), *np.round(prob_te['damage'][j], 4)])
        res['seconds'] = round(time.time() - t0, 1)
        for h in ('element', 'damage'):
            v = [x['heads'][h]['test']['macro_f1'] for x in res['rotations']]; a = [x['heads'][h]['test']['acc'] for x in res['rotations']]
            res[f'{h}_macro_f1_mean'], res[f'{h}_macro_f1_std'] = float(np.mean(v)), float(np.std(v, ddof=1))
            res[f'{h}_acc_mean'], res[f'{h}_acc_std'] = float(np.mean(a)), float(np.std(a, ddof=1))
        b = [x['both_right'] for x in res['rotations']]; res['both_right_mean'], res['both_right_std'] = float(np.mean(b)), float(np.std(b, ddof=1))
        json.dump(res, open(os.path.join(out, f'{m}__{regime}.json'), 'w'), indent=1)
        with open(os.path.join(out, f'{m}__{regime}__pred.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['image_id', 'source', 'accepted_by', 'rotation', 'el_true', 'el_pred', 'dm_true', 'dm_pred',
                                           'p_wall', 'p_beam', 'p_slab', 'p_column', 'p_low', 'p_medium', 'p_high']); w.writerows(preds)
        line = f"{m:15s} {regime:6s} element F1 {res['element_macro_f1_mean']:.3f}±{res['element_macro_f1_std']:.3f}  damage F1 {res['damage_macro_f1_mean']:.3f}±{res['damage_macro_f1_std']:.3f}  both {res['both_right_mean']:.3f}  ({res['seconds']}s)"
        print(line, flush=True); summary.append(line)
open(os.path.join(out, 'summary.txt'), 'w').write('\n'.join(summary) + '\n')
