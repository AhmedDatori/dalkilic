# Dalkılıç capstone, release notebooks: shared helpers (new code for the notebooks; the phase scripts are unchanged). See vision/README.md.
"""Helpers shared by the notebooks in notebooks/.

Scores use the study's definitions (common.scores in the phase scripts): macro F1 over all classes, "both right" =
element and damage level both right, High recall; mean and sample standard deviation (ddof = 1) over the five test
folds. Every table in the notebooks is recomputed from the saved per-photo predictions or run files in results/, then
compared with the number written in the progress log (check) or in the saved summary file (check_saved).
"""
import contextlib
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
WORK = REPO / "work"          # scratch folder for decompressed copies (git-ignored)

ELEMENTS = ["Wall", "Beam", "Slab", "Column"]
LEVELS = ["Low", "Medium", "High"]

# Chart colours: a validated categorical palette (checked for colour-vision deficiency and contrast on white).
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

CHECKS = []
_QUIET = [False]


# ----------------------------------------------------------------------------------------------------------- setup
def setup(repo=None):
    """Point the helpers at the repository and set the chart style."""
    global REPO, RESULTS, WORK
    if repo is not None:
        REPO = Path(repo).resolve()
        RESULTS, WORK = REPO / "results", REPO / "work"
    WORK.mkdir(exist_ok=True)
    try:
        import matplotlib as mpl
        mpl.rcParams.update({
            "figure.dpi": 110, "savefig.dpi": 110, "font.size": 10, "axes.titlesize": 11,
            "axes.edgecolor": BASE, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
            "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
            "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
            "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        })
    except ImportError:
        pass
    return REPO


def res(*parts):
    """Path inside results/."""
    return RESULTS.joinpath(*parts)


def plain(rel):
    """A plain (not gzipped) copy of results/<rel> for the original scripts, which read plain CSV files."""
    src = RESULTS / rel
    if src.exists():
        return src
    gz = RESULTS / (rel + ".gz")
    dst = WORK / rel
    if not dst.exists() or dst.stat().st_mtime < gz.stat().st_mtime:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(gz, "rb") as a, open(dst, "wb") as b:
            shutil.copyfileobj(a, b)
    return dst


def read_csv(rel, **kw):
    """Read results/<rel> or results/<rel>.gz."""
    p = RESULTS / rel
    return pd.read_csv(p if p.exists() else RESULTS / (rel + ".gz"), **kw)


def read_json(rel):
    return json.loads((RESULTS / rel).read_text())


def run_script(args, show=12):
    """Run one of the original phase scripts (python vision/<script> ...) and print the last lines of its output."""
    cmd = [sys.executable, str(REPO / "vision" / args[0])] + [str(a) for a in args[1:]]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    out = (p.stdout + p.stderr).strip().splitlines()
    if show:
        print("\n".join(out[-show:]))
    if p.returncode != 0:
        raise RuntimeError(f"{args[0]} failed with exit code {p.returncode}")
    return out


# ----------------------------------------------------------------------------------------------------------- scores
def confusion(y, p, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (np.asarray(y, int), np.asarray(p, int)), 1)
    return m


def f1_per_class(y, p, k):
    m = confusion(y, p, k)
    tp = np.diag(m).astype(float)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)


def recall_per_class(y, p, k):
    m = confusion(y, p, k)
    return np.diag(m) / np.maximum(m.sum(1), 1)


def to_index(values, names):
    """Class names or indices -> integer indices."""
    v = pd.Series(values)
    if not pd.api.types.is_numeric_dtype(v):
        v = v.map({n: i for i, n in enumerate(names)})
    return v.fillna(-1).astype(int).to_numpy()      # -1: no prediction (e.g. an element-only head has no damage answer)


def photo_measures(et, ep, dt, dp):
    """Per-fold measures in points for one set of photos (indices; -1 = no prediction)."""
    fe = f1_per_class(et, ep, 4)
    if (np.asarray(dp) < 0).any():              # no damage answers: damage measures are left empty
        fd, rd = np.full(3, np.nan), np.full(3, np.nan)
        both, dacc = np.nan, np.nan
    else:
        fd, rd = f1_per_class(dt, dp, 3), recall_per_class(dt, dp, 3)
        both, dacc = 100 * float(np.mean((et == ep) & (dt == dp))), 100 * float(np.mean(dt == dp))
    out = dict(element_f1=100 * fe.mean(), damage_f1=100 * fd.mean(), both_right=both, high_recall=100 * rd[2],
               element_acc=100 * float(np.mean(et == ep)), damage_acc=dacc)
    out.update({f"F1 {n}": 100 * fe[i] for i, n in enumerate(ELEMENTS)})
    out.update({f"F1 {n}": 100 * fd[i] for i, n in enumerate(LEVELS)})
    out.update({f"recall {n}": 100 * rd[i] for i, n in enumerate(LEVELS)})
    return out


def fold_table(df, rot="test_rotation", et="element_true", ep="element_pred", dt="damage_true", dp="damage_pred"):
    """Every measure per test fold (rows = folds), from per-photo predictions."""
    rows, folds = [], []
    for r, g in df.groupby(rot):
        rows.append(photo_measures(to_index(g[et], ELEMENTS), to_index(g[ep], ELEMENTS),
                                   to_index(g[dt], LEVELS), to_index(g[dp], LEVELS)))
        folds.append(r)
    t = pd.DataFrame(rows, index=pd.Index(folds, name="test fold"))
    assert len(t) == 5, f"expected five test folds, got {len(t)}"
    return t


def fold_scores(df, **kw):
    """Mean and SD (ddof = 1) over the test folds of every measure, from per-photo predictions."""
    t = fold_table(df, **kw)
    return {k: (float(t[k].mean()), float(t[k].std(ddof=1))) for k in t.columns}


def pm(ms, d=1):
    """(mean, sd) -> '70.0 ± 2.1'."""
    return f"{ms[0]:.{d}f} ± {ms[1]:.{d}f}"


def score_table(named_scores, keys=("element_f1", "damage_f1", "both_right", "high_recall"), d=1):
    """{name: fold_scores} -> a table of 'mean ± sd' strings."""
    nice = {"element_f1": "element macro F1", "damage_f1": "damage macro F1", "both_right": "both right (%)",
            "high_recall": "High recall (%)"}
    return pd.DataFrame({nice.get(k, k): [pm(s[k], d) for s in named_scores.values()] for k in keys},
                        index=list(named_scores))


# ----------------------------------------------------------------------------------------------------------- checks
def _decimals(text):
    text = str(text)
    return len(text.split(".")[1]) if "." in text else 0


def check(what, value, logged, note="", saved=None):
    """Compare a recomputed number with the number written in the progress log, at the log's precision.

    `logged` is the log's number as text ("70.0"); the check passes when the recomputed value rounds to it. `saved`
    (optional) is the value stored with two decimals in the summary file the log was written from: when the log
    differs only because it rounded that stored value a second time, the mismatch stays a mismatch and says so."""
    d = _decimals(logged)
    ok = abs(float(value) - float(logged)) <= 0.5 * 10 ** -d + 1e-9
    if not ok and saved is not None and f"{float(saved):.{d}f}" == f"{float(logged):.{d}f}":
        note = (note + "; " if note else "") + f"rounded twice: the log rounded the saved value {saved} again"
    shown = d + 2 if d else (0 if float(value).is_integer() else 2)     # two more decimals than the log shows
    CHECKS.append(dict(what=what, recomputed=f"{float(value):.{shown}f}", written=str(logged), against="log",
                       match="yes" if ok else "NO", note=note))
    if not ok or not _QUIET[0]:
        print(f"{'ok      ' if ok else 'MISMATCH'} {what}: recomputed {float(value):.{shown}f}, log {logged}"
              + (f"  ({note})" if note else ""))
    return ok


def check_saved(what, value, saved, tol=0.011, note=""):
    """Compare a recomputed number with the value stored in a saved summary file (two decimals as a rule)."""
    ok = abs(float(value) - float(saved)) <= tol
    CHECKS.append(dict(what=what, recomputed=f"{float(value):.4f}", written=str(saved), against="saved file",
                       match="yes" if ok else "NO", note=note))
    if not ok or not _QUIET[0]:
        print(f"{'ok      ' if ok else 'MISMATCH'} {what}: recomputed {float(value):.4f}, saved {saved}"
              + (f"  ({note})" if note else ""))
    return ok


def check_equal(what, value, expected, note=""):
    """Exact comparison (ids, counts, choices)."""
    ok = value == expected
    CHECKS.append(dict(what=what, recomputed=str(value)[:60], written=str(expected)[:60], against="exact",
                       match="yes" if ok else "NO", note=note))
    if not ok or not _QUIET[0]:
        print(f"{'ok      ' if ok else 'MISMATCH'} {what}: {str(value)[:80]}" + ("" if ok else f" vs {str(expected)[:80]}")
              + (f"  ({note})" if note else ""))
    return ok


@contextlib.contextmanager
def quietly(title):
    """Run many checks but print one summary line; a mismatch is still printed in full (and listed at the end)."""
    n0 = len(CHECKS)
    _QUIET[0] = True
    try:
        yield
    finally:
        _QUIET[0] = False
        new = CHECKS[n0:]
        bad = sum(c["match"] != "yes" for c in new)
        print(f"{'ok      ' if not bad else 'MISMATCH'} {title}: {len(new)} checks, {len(new) - bad} match"
              + (f", {bad} do not match (listed above)" if bad else ""))


def report_checks():
    """Table of every check made in this notebook; mismatches are listed, never hidden."""
    t = pd.DataFrame(CHECKS)
    if t.empty:
        print("no checks")
        return t
    n_bad = int((t["match"] != "yes").sum())
    print(f"{len(t)} checks, {len(t) - n_bad} match, {n_bad} do not match")
    return t


# ----------------------------------------------------------------------------------------------------------- charts
def ax_clean(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis)
    ax.grid(False, axis="x" if grid_axis == "y" else "y")
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASE)
    return ax


def diff_plot(ax, labels, diffs, title, xlabel="difference (points), 95% interval"):
    """Horizontal dot-and-interval chart of paired differences: diffs = [(mean, low, high), ...]."""
    y = np.arange(len(labels))[::-1]
    for yi, (m, lo, hi) in zip(y, diffs):
        clear = lo > 0 or hi < 0
        ax.plot([lo, hi], [yi, yi], color=BLUE if clear else INK2, lw=2, solid_capstyle="round")
        ax.plot([m], [yi], "o", ms=8, color=BLUE if clear else "white", mec=BLUE if clear else INK2, mew=2)
        ax.annotate(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]", (max(hi, 0), yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)       # right of the interval and of the zero line
    ax.axvline(0, color=INK2, lw=1.5, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax_clean(ax, "x")
    lo_all = min(d[1] for d in diffs)
    hi_all = max(d[2] for d in diffs)
    span = max(hi_all, 0) - min(lo_all, 0)
    ax.set_xlim(min(lo_all, 0) - 0.05 * span - 0.5, max(hi_all, 0) + 0.45 * span + 1)
    return ax


# ----------------------------------------------------------------------------------------------------------- bootstrap
def boot_weights(ids, groups=None, B=4000, rng=None):
    """Resampling weights (B x n): by scene group when `groups` is given (photos of one scene move together), else
    image by image. The order of the random draws is that of p7_analyze.py / p8_analyze.py."""
    n = len(ids)
    if groups is not None:
        names = sorted(set(groups))
        gi = {x: i for i, x in enumerate(names)}
        g = np.array([gi[x] for x in groups])
        counts = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(B)])
        return counts[:, g].astype(np.float32)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)


def weighted_measures(et, ep, dt, dp, w):
    """Element / damage macro F1, both right, High recall and per-class F1 under weights w (rows = resamples)."""
    def f1s(y, p, k):
        out = []
        for c in range(k):
            tp = (w * ((y == c) & (p == c))).sum(-1)
            fp = (w * ((y != c) & (p == c))).sum(-1)
            fn = (w * ((y == c) & (p != c))).sum(-1)
            out.append(2 * tp / np.maximum(2 * tp + fp + fn, 1e-12))
        return out
    fe, fd = f1s(et, ep, 4), f1s(dt, dp, 3)
    hi = dt == 2
    m = dict(element_f1=100 * np.mean(fe, 0), damage_f1=100 * np.mean(fd, 0),
             both_right=100 * (w * ((et == ep) & (dt == dp))).sum(-1) / w.sum(-1),
             high_recall=100 * (w * (hi & (dp == 2))).sum(-1) / np.maximum((w * hi).sum(-1), 1e-12))
    m.update({f"F1 {n}": 100 * fe[i] for i, n in enumerate(ELEMENTS)})
    m.update({f"F1 {n}": 100 * fd[i] for i, n in enumerate(LEVELS)})
    return m


def compare(a, b, w_boot, folds, need=4):
    """Paired difference a - b for every measure: pooled difference, 95% interval of the resamples, folds ahead, and
    the verdict of the study's rule (clear only if the interval excludes 0 AND at least `need` of 5 folds agree)."""
    one = np.ones((1, len(a["et"])), np.float32)
    fw = np.stack([folds == r for r in range(5)]).astype(np.float32)
    A = {k: weighted_measures(a["et"], a["ep"], a["dt"], a["dp"], W) for k, W in (("boot", w_boot), ("all", one), ("fold", fw))}
    Bm = {k: weighted_measures(b["et"], b["ep"], b["dt"], b["dp"], W) for k, W in (("boot", w_boot), ("all", one), ("fold", fw))}
    rows = {}
    for m in A["all"]:
        d = A["boot"][m] - Bm["boot"][m]
        fd = A["fold"][m] - Bm["fold"][m]
        diff = float(A["all"][m][0] - Bm["all"][m][0])
        lo, hi = float(np.quantile(d, .025)), float(np.quantile(d, .975))
        ahead, behind = int((fd > 0).sum()), int((fd < 0).sum())
        clear = (lo > 0 or hi < 0) and (ahead >= need if diff > 0 else behind >= need)
        rows[m] = dict(diff=diff, low=lo, high=hi, folds_ahead=ahead,
                       verdict=("clear: first better" if diff > 0 else "clear: second better") if clear
                       else "no measurable difference")
    return pd.DataFrame(rows).T
