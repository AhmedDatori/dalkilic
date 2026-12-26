#!/usr/bin/env python3
"""The README figure: five-fold test scores of the final vision round, recomputed from the saved per-photo answers.

usage (from the repository root): python docs/figures/make_results_overview.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "vision"))
import nb_helpers as H  # noqa: E402

H.setup(REPO)
KW = dict(rot="rotation", et="el_true", ep="el_pred", dt="dm_true", dp="dm_pred")
A = H.read_csv("10_push/cp1_poolA_pred.csv")
B = H.read_csv("10_push/cp1_poolB_pred.csv")
SYSTEMS = [("Study model\nDINOv3 ViT-S, real photos", B[B.system == "real"]),
           ("Robot-sized model\nDINOv3 ViT-S taught by C-RADIOv4", B[B.system == "s_kd2"]),
           ("Best system\n2–3 large networks (strict reading)", A[A.system == "STRICT"])]
GOALS = {"element_f1": 85, "damage_f1": 70}
TITLES = {"element_f1": "Structural element (4 classes)", "damage_f1": "Damage level (3 classes)"}

tables = [H.fold_table(df, **KW) for _, df in SYSTEMS]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, m in zip(axes, ("element_f1", "damage_f1")):
    for i, t in enumerate(tables):
        y = len(tables) - 1 - i
        v = t[m].to_numpy()
        ax.plot(v, np.full(len(v), y), "o", ms=5, color=H.BLUE, alpha=0.35, mec="none")
        ax.plot([v.mean()], [y], "o", ms=10, color=H.BLUE, mec="white", mew=1.5)
        ax.annotate(f"{v.mean():.1f} ± {v.std(ddof=1):.1f}", (v.mean(), y), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=10, color=H.INK)
    ax.axvline(GOALS[m], color=H.INK2, lw=1.2, ls=(0, (4, 3)))
    ax.annotate(f"target {GOALS[m]}", (GOALS[m], len(tables) - 0.45), xytext=(-4, 0), textcoords="offset points",
                ha="right", fontsize=9, color=H.INK2)
    ax.set_title(TITLES[m], loc="left", fontsize=11, color=H.INK)
    ax.set_xlabel("macro F1 (points)")
    ax.set_xlim(50, 90)
    ax.set_ylim(-0.6, len(tables) - 0.3)
    H.ax_clean(ax, "x")
axes[0].set_yticks(range(len(tables)))
axes[0].set_yticklabels([n for n, _ in SYSTEMS][::-1], fontsize=9.5)
fig.suptitle("Five-fold test on 1,704 real photos (big dot: mean ± SD; small dots: the five test folds)",
             x=0.01, ha="left", fontsize=11.5, color=H.INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = REPO / "docs" / "figures" / "results_overview.png"
fig.savefig(out, dpi=150, facecolor="white")
print("wrote", out.relative_to(REPO))
for (n, _), t in zip(SYSTEMS, tables):
    print(n.replace("\n", ": "), {m: f"{t[m].mean():.1f} ± {t[m].std(ddof=1):.1f}" for m in ("element_f1", "damage_f1", "both_right")})
