# A model trained on the synthetic images alone (phase 7, 20 Dec 2026)

**Question (20 Dec):** train a model on the synthetic images alone, with cross-validation, then test it on
real photos and on synthetic images.

**Answer: on real photos the synthetic-only model is as good as the real-photo model at the building element, and
clearly worse at the damage level.**

- Element: F1 69.4 against 70.0 (no measurable difference).
- Damage level: F1 53.1 against 57.6 (clearly lower, in all five folds).
- Both labels right: 37.9% against 41.9% (clearly lower, in all five folds).
- High damage caught: 67.7% against 68.5% (no measurable difference).
- On synthetic test images it is almost perfect (99.2% both labels right). The synthetic test is far easier than
  the real one, so a score on synthetic images says little about real photos.

**Where it loses: Low damage.** On real photos it calls most Low photos Medium (Low recall 31.2% against
65.5%). The likely cause: the synthetic images look milder than real photos with the same label, so the model
learns the damage levels one notch too mild. Details below.

No real photo was used to train the synthetic-only models or to make any choice for them.

## How it was measured

- **Same folds as the study.** A synthetic image belongs to the fold of the four real photos it was made from. In
  rotation r the test fold is r and the validation fold is r+1, for real photos and synthetic images alike. A
  synthetic-only model trains on the synthetic images of the three other folds, so nothing it trains on comes from a
  scene of its test or validation fold (checked in code for every run).
- **Three kinds of training set**, same network (DINOv3 ViT-S/16, both heads, 224 px) and same recipe as the study:
  - synthetic only: all synthetic images of the three training folds (2,322 to 2,493 per rotation);
  - synthetic only, same amount as real: the same pool cut at random to the real count per class (987 to 1,060);
  - real only: the study's own runs, repeated (987 to 1,060), as the yardstick and as a check of the script.
- **30 runs** = 3 training sets x 2 backbone learning rates (3e-5, 1e-4) x 5 rotations, 15 epochs each. After every
  epoch four sets were predicted: real validation, synthetic validation, real test, synthetic test.
- **Choice of learning rate and epoch, fixed before any number existed.** A synthetic-only model chooses on the
  *synthetic* validation images, so no real photo is used anywhere. The real model chooses on real validation photos,
  as in the study. Only then is the matching test prediction read. A second reading lets the synthetic models choose on
  real validation photos instead.
- **Differences** are pooled over the five test folds, with a 95% interval from a paired bootstrap (4,000 resamples):
  over the 1,266 scene groups for real test photos, over single images for synthetic test images (these share reference
  photos, so that interval is somewhat too narrow). The rule of phase 6: a difference is "clear" only if the interval
  excludes zero AND at least 4 of 5 folds agree.
- Chosen settings, synthetic only: rotation 0 LR 3e-05 epoch 6; rotation 1 LR 0.0001 epoch 12; rotation 2 LR 3e-05 epoch 11; rotation 3 LR 0.0001 epoch 8; rotation 4 LR 0.0001 epoch 9.

## Tested on real photos (1,704 test photos; mean ± SD over the 5 test folds)

| measure | real only | synthetic only | synthetic minus real [95% interval] | folds synthetic ahead | verdict |
|---|---|---|---|---|---|
| element macro F1 | 70.0 ± 2.1 | 69.4 ± 1.1 | −0.7 [−2.9, +1.4] | 2 of 5 | no measurable difference |
| damage macro F1 | 57.6 ± 2.8 | 53.1 ± 3.6 | −5.0 [−7.7, −2.1] | 0 of 5 | clear: real better |
| both labels right | 41.9% ± 3.2 | 37.9% ± 3.2 | −4.0 [−6.8, −1.1] | 0 of 5 | clear: real better |
| High-damage recall | 68.5% ± 10.5 | 67.7% ± 4.2 | −0.2 [−4.4, +4.1] | 2 of 5 | no measurable difference |
| F1 Low | 61.8 ± 7.2 | 42.1 ± 6.8 | −20.0 [−24.9, −15.3] | 0 of 5 | clear: real better |
| F1 Medium | 43.1 ± 7.0 | 50.5 ± 4.1 | +6.4 [+2.5, +10.3] | 5 of 5 | clear: synthetic better |
| F1 High | 68.0 ± 3.4 | 66.8 ± 3.2 | −1.3 [−4.5, +1.9] | 2 of 5 | no measurable difference |
| F1 Wall | 66.6 ± 1.8 | 66.7 ± 3.0 | +0.1 [−3.0, +3.4] | 3 of 5 | no measurable difference |
| F1 Beam | 66.5 ± 3.5 | 65.4 ± 3.6 | −1.3 [−5.2, +2.4] | 3 of 5 | no measurable difference |
| F1 Slab | 68.1 ± 4.5 | 68.8 ± 2.3 | +0.7 [−2.5, +4.1] | 2 of 5 | no measurable difference |
| F1 Column | 79.0 ± 2.0 | 76.6 ± 1.5 | −2.5 [−5.8, +0.6] | 1 of 5 | no measurable difference |

## Tested on synthetic images (4,008 test images; mean ± SD over the 5 test folds)

| measure | real only | synthetic only | synthetic minus real [95% interval] | folds synthetic ahead | verdict |
|---|---|---|---|---|---|
| element macro F1 | 95.0 ± 1.2 | 99.3 ± 0.2 | +4.2 [+3.6, +4.8] | 5 of 5 | clear: synthetic better |
| damage macro F1 | 75.4 ± 10.1 | 99.9 ± 0.1 | +23.8 [+22.6, +25.1] | 5 of 5 | clear: synthetic better |
| both labels right | 73.1% ± 8.9 | 99.2% ± 0.3 | +25.9 [+24.6, +27.3] | 5 of 5 | clear: synthetic better |
| High-damage recall | 80.6% ± 15.8 | 100.0% ± 0.0 | +19.5 [+17.4, +21.7] | 5 of 5 | clear: synthetic better |
| F1 Low | 80.7 ± 5.2 | 99.9 ± 0.1 | +19.4 [+18.0, +20.9] | 5 of 5 | clear: synthetic better |
| F1 Medium | 58.0 ± 18.0 | 99.9 ± 0.1 | +40.4 [+38.1, +42.8] | 5 of 5 | clear: synthetic better |
| F1 High | 87.6 ± 10.0 | 100.0 ± 0.1 | +11.7 [+10.4, +13.1] | 5 of 5 | clear: synthetic better |

The real-photo model has never seen a synthetic image and still gets 73.1% of them fully right, against 41.9% on real
photos: the synthetic images are much cleaner examples of their class than real photos are.

## Two extra readings

- **Same amount of data.** With the synthetic set cut to the size of the real set, the scores on real photos are:
  element F1 68.7 ± 2.2, damage F1 52.7 ± 4.0, both right 36.6% ± 2.8, High recall 68.1% ± 6.1.
  All synthetic images against the same amount as real: element macro F1 +0.8 [−0.9, +2.5], 4 of 5 folds ahead (no measurable difference); damage macro F1 +0.5 [−1.2, +2.2], 4 of 5 folds ahead (no measurable difference); both labels right +1.4 [−0.6, +3.4], 3 of 5 folds ahead (no measurable difference); High-damage recall −0.3 [−3.1, +2.3], 3 of 5 folds ahead (no measurable difference).
  So 2.4 times more synthetic images of this kind do not help measurably, and the gap to the real model is not a matter of quantity.
- **Choosing on real validation photos** (the synthetic models may then look at real photos for the choice only):
  element F1 69.0 ± 1.4, damage F1 51.8 ± 2.3, both right 36.9% ± 2.9. Against the real model: element macro F1 −1.1 [−3.3, +1.1], 3 of 5 folds ahead (no measurable difference); damage macro F1 −6.3 [−9.0, −3.5], 0 of 5 folds ahead (clear: real better); both labels right −5.0 [−7.8, −2.2], 0 of 5 folds ahead (clear: real better); High-damage recall −0.9 [−4.7, +3.1], 2 of 5 folds ahead (no measurable difference).
  The gap stays, so it does not come from the way the settings were chosen.

## What goes wrong: Low damage

Damage answers on the real test photos, pooled over the folds (568 photos per true level):

| true level | real-only model answers | synthetic-only model answers |
|---|---|---|
| Low | Low 372 (65%), Medium 152 (27%), High 44 (8%) | Low 177 (31%), Medium 342 (60%), High 49 (9%) |
| Medium | Low 194 (34%), Medium 239 (42%), High 135 (24%) | Low 59 (10%), Medium 359 (63%), High 150 (26%) |
| High | Low 56 (10%), Medium 125 (22%), High 387 (68%) | Low 29 (5%), Medium 153 (27%), High 386 (68%) |

The synthetic-only model calls 342 of the 568 real Low photos Medium. Its F1 for Low is −20.0 points
[−24.9, −15.3] against the real model, in all five folds. For Medium it is +6.4 points
[+2.5, +10.3] better, in all five folds. For High there is no measurable difference.

The mirror image shows the cause. The real-only model, shown the synthetic test images, answers:
synthetic Low: Low 1324 (99%), Medium 12 (1%), High 0 (0%); synthetic Medium: Low 630 (47%), Medium 681 (51%), High 25 (2%); synthetic High: Low 0 (0%), Medium 260 (19%), High 1076 (81%).
To a model that learned from real photos, about half of the synthetic Medium images look Low and a fifth of the
synthetic High images look Medium. Both directions say the same thing: **the synthetic images look milder than real
photos of the same label.** A model that learns the levels from them puts its borders one notch too mild, and then
real Low photos land in Medium. This is how the two models see the images; nobody has checked it by eye yet.

## The synthetic labels, judged by the real-trained model

Each synthetic image was judged by the real-only model of the rotation in which its reference photos are the test
fold, so that model never saw those photos or anything made from them. It agrees with the synthetic label on the
element for 95.1% of the 4,008 images and on the damage level for 76.9% (both: 73.3%). On real test photos the
same models are right 70.2% and 58.6% of the time. Per class, damage agreement is 98 to 100% for Low, 75 to 87% for
High and only 43 to 57% for Medium (table in `results.json`, key `label_check_by_real_model`). This judge is itself
wrong on 4 of 10 real photos for the damage level, so this is a hint about the Medium images, not a verdict.

## Check: the script repeats the study

The real-only runs are the study's runs with the same seeds. Rerun against the study's saved predictions: element F1
70.0 against 70.2, damage F1 57.6 against 57.8, both right 41.9% against 42.2%, High recall 68.5% against
67.9%; no measurable difference on any of them. The same answer on 98.5% of the photos for the element and
97.8% for the damage level. Folds 0, 1 and 3 gave identical scores and fold 2 differs by a few photos. In fold 4
the rerun chose epoch 7 where the study chose epoch 14 (same learning rate); GPU training is not bit-for-bit repeatable.

## Final synthetic-only model

Trained on all 4,008 synthetic images (334 per class) and on no real photo, with LR 3e-05 and stopped after epoch
8: the best mean synthetic-validation score over the five rotations (99.56). Saved in
`models/clean_cv_v1_dinov3_vits_synth_only_final/`. All checks passed: the loss fell every epoch, the saved file
reloads exactly, `predict.py` gives the same answers as the training pipeline on 24 files. It fits its own training
images 100%.

On the 604 reserve photos (real, not used for training, unequal classes, 223 of them share a scene group with study photos; a
sanity check, not the headline), next to the real
224 px final model:

| reserve photos | model | element acc | element macro F1 | damage acc | damage macro F1 | both right |
|---|---|---|---|---|---|---|
| all (604) | real photos only (224 px final) | 75.0% | 61.2 | 57.5% | 56.3 | 43.2% |
| all (604) | synthetic images only | 69.7% | 56.4 | 60.6% | 52.7 | 41.2% |
| new scenes (381) | real photos only (224 px final) | 76.4% | 62.2 | 58.5% | 58.5 | 44.6% |
| new scenes (381) | synthetic images only | 70.1% | 55.8 | 57.0% | 51.0 | 39.1% |

Paired comparison (synthetic minus real, bootstrap over scene groups): element accuracy −5.3 [−8.7, −1.7] on all
photos and −6.3 [−10.7, −1.5] on new scenes; damage accuracy +3.1 [−2.0, +8.3] and −1.6 [−8.3, +5.1]; both labels right
−2.0 [−6.5, +2.6] and −5.5 [−11.6, +0.5].

Recall per class for the synthetic-only model, all reserve photos (photos in brackets): Wall 69.3% (332), Beam 69.7% (33), Slab 78.6% (14), Column 69.8% (225);
Low 20.0% (110), Medium 68.7% (211), High 70.3% (283). The real 224 px model: Wall 67.2% (332), Beam 75.8% (33), Slab 78.6% (14), Column 86.2% (225); Low 68.2% (110), Medium 47.9% (211), High 60.4% (283).
The same weakness shows: the synthetic-only model answers Low for only 8.6% of the reserve photos (real model
29.5%) and calls 79 of the 110 Low photos Medium.

On the reserve photos the element is clearly worse than with the real model, while in cross-validation it was equal.
Each final model is a single training run and the reserve classes are unequal, so the cross-validation numbers remain
the main result.

## What this means

- Synthetic images alone give a model close to the real-photo one: equal for the element and for catching High
  damage, 4 points behind on getting both labels right.
- The weak point is specific and has a likely cause: the synthetic images are milder than real photos of the same
  damage label, most of all at the Low/Medium border.
- More images of the same kind do not help. What might help is either real photos in the training mix, or synthetic
  images whose damage matches real photos better. Neither was tested here (phase 8 tests the first).

## Cost and what went wrong on the way

- One NVIDIA L4 for 67 minutes: about 2.9 compute units. One cross-validation run took about 4 minutes
  for the synthetic set and 2.3 minutes for the others (two runs sharing the GPU); the final model 68 seconds.
- The GPU was not free for 4.5 hours before the runs. No result was affected: all 30 runs finished, none failed, and the
  copied files have the same checksums as on the machine.

## Files here

- `runs/`: the 30 run files (`.json` with the per-epoch history, `.npz` with the probabilities of the four sets per epoch).
- `results.json`: everything above with per-fold numbers, choices, validation curves, confusion tables, the label
  check and the reproduction check.
- `predictions_selected_p7.csv`: per-image test predictions at the chosen settings.
- `reserve_real224_vs_synth_only.json`: the paired reserve comparison of the two final models.
- `synth_only_chart.html`: the results as a picture, drawn by `vision/p7_chart.py`.
- `inputs/`: `synth_labels.csv` (each synthetic image with its label, fold and reference photos) and `p7_design.json`.
- `logs/`: the logs of the two training processes, the smoke test and the final training.

Code: `vision/p7_prepare.py`, `p7_synth_cv.py`, `p7_analyze.py`, `p7_final_train.py`, `p7_reserve_compare.py`,
`p7_chart.py`.
