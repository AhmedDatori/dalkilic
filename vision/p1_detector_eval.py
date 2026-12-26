# Dalkılıç capstone, final vision round, phase 1: detector test on our kind of picture; cut-off at 1% false alarms. See vision/README.md.
"""Test the AI-image detectors on our kind of picture and fix the cut-off (rule of 18 Dec).
Negatives = real-by-origin survey and laboratory photos; positives = project's generated images
(full size -> same resize + WebP as the dataset). Cut-off = score flagging ~1% of the negatives.
usage: python p1_detector_eval.py IMAGE_TABLE DET_DIR GPU_DETECTORS_CSV OUT_JSON"""
import csv, json, sys
import numpy as np


def roc_auc_score(y, s):
    # Mann-Whitney U with average ranks for ties (no sklearn needed)
    y = np.asarray(y); s = np.asarray(s, float)
    order = np.argsort(s, kind='mergesort'); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1: ranks[m] = ranks[m].mean()
    n1 = (y == 1).sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

table, ddir, gcsv, out = sys.argv[1:5]
NEG_SOURCES = {'dch_aci133_turkey2023', 'dch_ecuador2016', 'dch_lowrise454', 'dch_nepal2015', 'dch_haiti2010',
               'IDEA (Eucentre) via Zenodo', 'EPFL EESD lap-splice tests via Zenodo', 'rdl_malatya2023'}
src = {r['image_id']: r['source'] for r in csv.DictReader(open(table))}
neg_ids = sorted(i for i, s in src.items() if s in NEG_SOURCES)

def evaluate(real, gen):
    n = np.array([real[i] for i in neg_ids]); p = np.array(list(gen.values()))
    y = np.r_[np.zeros(len(n)), np.ones(len(p))]; s = np.r_[n, p]
    r = dict(n_neg=len(n), n_pos=len(p), auc=round(float(roc_auc_score(y, s)), 4), at={})
    for fa in (0.005, 0.01, 0.02):
        cut = float(np.quantile(n, 1 - fa, method='higher'))
        r['at'][f'{fa:.3f}'] = dict(cutoff=cut, false_alarm_real=round(float((n >= cut).mean()), 4),
                                    caught_generated=round(float((p >= cut).mean()), 4),
                                    flagged_all_real=int(sum(v >= cut for v in real.values())))
    r['at_0.5'] = dict(false_alarm_real=round(float((n >= .5).mean()), 4), caught_generated=round(float((p >= .5).mean()), 4))
    return r

res = {}
cf = list(csv.DictReader(open(f'{ddir}/commfor_scores.csv')))
res['OwensLab/commfor-model-384'] = evaluate({r['id']: float(r['p_ai']) for r in cf if r['set'] == 'real'},
                                              {r['id']: float(r['p_ai']) for r in cf if r['set'] == 'generated'})
greal = {}
for r in csv.DictReader(open(gcsv)):
    if r['set'] == 'real': greal.setdefault(r['detector'], {})[r['id']] = float(r['p_ai'])
ggen = {}
for r in csv.DictReader(open(f'{ddir}/others_generated.csv')): ggen.setdefault(r['detector'], {})[r['id']] = float(r['p_ai'])
for d in ggen:
    if d in greal: res[d] = evaluate(greal[d], ggen[d])
json.dump(dict(negative_sources=sorted(NEG_SOURCES), detectors=res), open(out, 'w'), indent=1)
for d, r in res.items():
    a = r['at']['0.010']
    print(f"{d:42s} AUC {r['auc']:.3f} | 1%: cut {a['cutoff']:.4f} FA {a['false_alarm_real']:.3f} caught {a['caught_generated']:.3f} flagged {a['flagged_all_real']} "
          f"| 0.5%: caught {r['at']['0.005']['caught_generated']:.3f} | 2%: caught {r['at']['0.020']['caught_generated']:.3f} | @0.5 FA {r['at_0.5']['false_alarm_real']:.3f} caught {r['at_0.5']['caught_generated']:.3f}")
