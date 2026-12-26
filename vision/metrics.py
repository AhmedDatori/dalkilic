# Dalkılıç capstone, final vision round, phases 3-4: the metrics fixed before training (numpy only). See vision/README.md.
"""Metrics fixed before training (no torch; used by the frozen regimes and the phase-4 analysis)."""
import numpy as np


def confusion(y, p, k):
    c = np.zeros((k, k), int)
    np.add.at(c, (np.asarray(y), np.asarray(p)), 1)
    return c


def scores(y, p, k):
    c = confusion(y, p, k)
    tp = np.diag(c).astype(float)
    prec = tp / np.maximum(c.sum(0), 1); rec = tp / np.maximum(c.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return dict(acc=float(tp.sum() / c.sum()), macro_f1=float(f1.mean()), f1=f1.round(4).tolist(),
                recall=rec.round(4).tolist(), confusion=c.tolist())
