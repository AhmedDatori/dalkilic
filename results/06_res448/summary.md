# 448 px against 224 px: DINOv3 ViT-S, both heads (19 Dec 2026)

**Question (19 Dec):** does the chosen model get better with 448 px pictures instead of 224 px?

**Answer: no measurable difference in cross-validation, and 448 px is about 5.4 times slower.**
On every measure the gap is within the noise. Element F1 is 1 point higher at 448, while damage F1, "both labels
right" and High recall are slightly lower. No difference passes the rule fixed in advance: the 95% interval must
exclude zero AND at least 4 of 5 folds must agree.

## How it was measured

- The same five-fold cross-validation as the study, on the same 1,704 photos (142 per class), the same folds, seeds
  and recipe. Only the picture size changed: input 448 x 448, photos first squashed to 768 x 768 (same ratio as
  384 to 224, so the random crop behaves the same and never enlarges).
- Ten runs: backbone LR 3e-5 and 1e-4 x 5 rotations, 15 epochs each. For each rotation the LR and epoch were picked on
  the validation fold only, then the test fold was read once at that choice (as in the study).
  Picked: rotation 0 LR 1e-4 epoch 4; rotation 1 1e-4 / 5; rotation 2 1e-4 / 6; rotation 3 1e-4 / 12; rotation 4 3e-5 / 13.
- 224 side: the study's own selected predictions for the same model (`05_results/predictions_selected.csv`).
- Paired bootstrap over scene groups (4,000 resamples) and the count of folds where 448 is ahead.

## Results (mean ± SD over 5 test folds; difference pooled, 448 minus 224)

| measure | 224 px | 448 px | difference [95% interval] | folds 448 ahead | verdict |
|---|---|---|---|---|---|
| element macro F1 | 70.2 ± 1.8 | 71.2 ± 2.5 | +1.0 [−0.7, +2.8] | 3 of 5 | no measurable difference |
| damage macro F1 | 57.8 ± 2.7 | 57.6 ± 2.1 | −0.5 [−2.7, +1.7] | 2 of 5 | no measurable difference |
| both labels right | 42.2% ± 2.5 | 40.3% ± 2.0 | −1.9 [−4.1, +0.4] | 1 of 5 | no measurable difference |
| High recall | 67.9% ± 10.6 | 65.0% ± 7.1 | −2.3 [−5.5, +0.9] | 2 of 5 | no measurable difference |
| F1 Low (pooled) | 62.2 | 60.5 | −1.8 [−4.6, +1.0] | 1 of 5 | no measurable difference |
| F1 Medium (pooled) | 44.5 | 46.0 | +1.4 [−2.4, +5.3] | 3 of 5 | no measurable difference |
| F1 High (pooled) | 68.5 | 67.3 | −1.2 [−3.7, +1.3] | 3 of 5 | no measurable difference |

Per-fold values are in `comparison.json`.

## Speed and cost

- Inference on an NVIDIA L4, batch 64, bfloat16, idle GPU: **224 px 1,472 photos/s, 448 px 271 photos/s**.
- Training memory at batch 32: 1.7 GB against 6.1 GB. One 15-epoch run: about 70 s against about 363 s (two runs
  sharing the GPU in both cases).

## Final 448 px model

A final 448 px model was trained on all 1,704 photos (seed 20261219). It used LR 1e-4 and stopped after
epoch 12 of the 15-epoch schedule: the best mean validation score over the five rotations (64.88; LR 3e-5 had 64.77
at epoch 13). It is saved in `models/clean_cv_v1_dinov3_vits_448_final/` next to the untouched 224 px model.
All checks passed: loss falls every epoch, the saved file reloads exactly, and `predict.py` matches the training
pipeline. It nearly memorised its training photos (99.7% fully right; 224 px model 66.6%).

On the 604 reserve photos (not used for training; 223 of them share a scene group with study photos; unequal
classes; sanity check only) the 448 px model got the element right less
often than the 224 px model: 69.2% against 75.0% (−5.8 points, interval −9.1 to −2.3). Damage: 60.4% against 57.5%,
no clear difference. On the 381 reserve photos from new scenes: element 70.1% against 76.4%, damage 57.5% against
58.5%, both labels right 38.6% against 44.6%. The two final models also differ in learning rate and training length
and are single runs, so this gap is not proof that the size causes it. Still, nothing here argues for 448 px.

**Decision:** the 224 px model is kept. It is as accurate in cross-validation, better on the
reserve photos for the element, and 5.4 times faster. The 448 px model stays in the
project's Drive folder.

## Files here

- `runs/`: the ten run files (`.json` with per-epoch history, `.npz` with validation and test probabilities per epoch).
- `predictions_selected_448.csv`: per-photo test predictions at the chosen settings, same columns as the study's table.
- `comparison.json`: everything above with per-fold numbers, choices, validation curves and speed.
- `reserve_finals_224_vs_448.json`: the paired reserve comparison of the two final models.
- `speed.json`: the idle-GPU speed and memory benchmark.
- `comparison_chart.html`: the comparison as a picture (bars for both sizes, the difference with its interval, and
  a table), drawn by `vision/p6_chart.py` from `comparison.json` and `reserve_finals_224_vs_448.json` (added 20 Dec).

Something went wrong once: the first Colab machine was reclaimed after rotation 1 had finished but before
its files were copied off. Rotation 0 was kept. Rotations 1 to 4 were rerun on a new machine with the same seeds. Only
the rerun results are used. GPU training is not bit-for-bit repeatable: the lost rotation-1 runs had best validation
scores of 0.677 and 0.670, the reruns 0.670 and 0.673.
