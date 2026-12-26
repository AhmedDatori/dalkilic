# A model trained on real photos and synthetic images together (phase 8, 20 Dec 2026)

**Question (20 Dec):** combine the real images and the synthetic images, train a model on both, and test it
on the three tests: the real images, the synthetic images, and both together. Exactly as in the previous phase.

**Answer.** The model trained on real photos and synthetic images together is the best of the three on the synthetic test and on the combined test. On real photos it is about as good as the model trained on real photos alone, not reliably better.

- **Test 1, real photos (the test that matters for the robots):** both labels right 42.7% against 41.9% for the real-only model (+0.8 points, interval [−1.7, +3.4]: no real difference). Only the element type is clearly better (72.4 against 70.0 macro F1, +2.2 [+0.1, +4.4], 4 of 5 folds), and only just: the interval nearly touches zero. Damage level and High-damage recall show no real difference. Against the synthetic-only model the mixed model is clearly better on real photos (both labels right +4.8 points [+1.9, +7.5]).
- **Test 2, synthetic images:** 98.6% both labels right, practically the level of the synthetic-only model (99.2%; the −0.6 points are clear but tiny) and far above the real-only model (73.1%).
- **Test 3, both together:** 81.9% both labels right, the highest of the three (synthetic-only 80.9%, real-only 63.8%; +1.0 points over the synthetic-only model, [+0.1, +1.8], clear).
- **The weak point of the synthetic-only model is gone:** that model found only 31.2% of the Low-damage real photos; the mixed model finds 63.7% (real-only 65.5%).
- **One warning from the reserve photos:** on the 604 real photos kept aside, the final mixed model is clearly worse than the real-only final model at the element type (68.4% against 75.0% right) and clearly better at the damage level (62.7% against 57.5%); both labels right is the same (42.2% against 43.2%). So the small element gain of the cross-validation does not hold up there.

**In one sentence:** adding the synthetic images to the real photos gives one model that handles both kinds of images, with no reliable gain and no overall loss on real photos.

## How it was measured

- **Same folds as the study and as phase 7.** A synthetic image belongs to the fold of the four real photos it was
  made from. In rotation r the test fold is r and the validation fold is r+1, for real photos and synthetic images
  alike. The mixed model trains on the real photos **and** the synthetic images of the three other folds, as one set
  (3,309 to 3,553 images per rotation = 987 to 1,060 real + 2,322 to 2,493 synthetic; real photos are about 30% of it).
  Nothing it trains on comes from a scene of its test or validation fold (checked on the tables before the start and
  in code for every run).
- **Same network and recipe** as the study and phase 7 (DINOv3 ViT-S/16, both heads, 224 px, 15 epochs, two backbone
  learning rates 3e-5 and 1e-4, same seeds). **10 new runs** = 2 learning rates x 5 rotations. After every epoch four
  sets were predicted: real validation, synthetic validation, real test, synthetic test.
- **The two yardsticks were not trained again:** the real-only and the synthetic-only models are the runs of phase 7
  (same code, same seeds, same test images), read from their saved predictions.
- **Three tests per rotation:** the real photos of the test fold (1,704 over the five folds), the synthetic images
  of the test fold (4,008), and both together (5,712; pooled by image, so 30% real and 70% synthetic).
- **Choice of learning rate and epoch, fixed before any number existed.** The mixed model chooses on the real
  validation photos, the same rule as the real model: real photos are the target, and a model that trains on real
  photos may use real validation photos. The real and synthetic models keep their phase 7 choices (real validation;
  synthetic validation). Only then is the matching test prediction read. A second reading lets the mixed model choose
  on real and synthetic validation images pooled.
- **Differences** are pooled over the five test folds, with a 95% interval from a paired bootstrap (4,000 resamples):
  over the 1,266 scene groups for real test photos, over single images for synthetic test images (these share
  reference photos, so that interval is somewhat too narrow), and both at once for the combined test. The rule of
  phases 6 and 7: a difference is "clear" only if the interval excludes zero AND at least 4 of 5 folds agree.
- Chosen settings, mixed model: rotation 0 LR 0.0001 epoch 5; rotation 1 LR 3e-05 epoch 7; rotation 2 LR 0.0001 epoch 7; rotation 3 LR 3e-05 epoch 14; rotation 4 LR 0.0001 epoch 14.

## Test 1: real photos (1,704 test photos; mean ± SD over the 5 test folds)

| measure | real only | synthetic only | real + synthetic | mix minus real [95% interval], folds mix ahead | verdict | mix minus synthetic [95% interval], folds mix ahead | verdict |
|---|---|---|---|---|---|---|---|
| element macro F1 | 70.0 ± 2.1 | 69.4 ± 1.1 | 72.4 ± 2.4 | +2.2 [+0.1, +4.4], 4 of 5 | clear: mix better | +2.9 [+0.6, +5.3], 4 of 5 | clear: mix better |
| damage macro F1 | 57.6 ± 2.8 | 53.1 ± 3.6 | 58.8 ± 2.1 | +0.9 [−1.3, +3.2], 3 of 5 | no measurable difference | +5.8 [+3.3, +8.3], 5 of 5 | clear: mix better |
| both labels right | 41.9% ± 3.2 | 37.9% ± 3.2 | 42.7% ± 1.9 | +0.8 [−1.7, +3.4], 4 of 5 | no measurable difference | +4.8 [+1.9, +7.5], 5 of 5 | clear: mix better |
| High-damage recall | 68.5% ± 10.5 | 67.7% ± 4.2 | 66.1% ± 9.5 | −1.9 [−5.7, +1.9], 3 of 5 | no measurable difference | −1.8 [−6.1, +2.5], 2 of 5 | no measurable difference |
| F1 Low | 61.8 ± 7.2 | 42.1 ± 6.8 | 63.0 ± 5.0 | +0.9 [−2.2, +4.1], 2 of 5 | no measurable difference | +20.9 [+16.6, +25.2], 5 of 5 | clear: mix better |
| F1 Medium | 43.1 ± 7.0 | 50.5 ± 4.1 | 46.2 ± 3.2 | +2.4 [−1.2, +6.1], 3 of 5 | no measurable difference | −4.0 [−7.5, −0.6], 1 of 5 | clear: synthetic better |
| F1 High | 68.0 ± 3.4 | 66.8 ± 3.2 | 67.3 ± 3.5 | −0.6 [−3.4, +2.2], 2 of 5 | no measurable difference | +0.7 [−2.5, +3.9], 2 of 5 | no measurable difference |
| F1 Wall | 66.6 ± 1.8 | 66.7 ± 3.0 | 68.0 ± 2.9 | +1.2 [−2.1, +4.7], 3 of 5 | no measurable difference | +1.1 [−2.2, +4.6], 4 of 5 | no measurable difference |
| F1 Beam | 66.5 ± 3.5 | 65.4 ± 3.6 | 69.6 ± 2.7 | +3.0 [−0.1, +6.2], 4 of 5 | no measurable difference | +4.3 [+0.4, +8.2], 4 of 5 | clear: mix better |
| F1 Slab | 68.1 ± 4.5 | 68.8 ± 2.3 | 72.2 ± 5.0 | +3.7 [+0.7, +6.9], 5 of 5 | clear: mix better | +3.0 [−0.3, +6.4], 4 of 5 | no measurable difference |
| F1 Column | 79.0 ± 2.0 | 76.6 ± 1.5 | 80.0 ± 1.5 | +0.8 [−1.9, +3.8], 3 of 5 | no measurable difference | +3.3 [+0.1, +6.5], 5 of 5 | clear: mix better |

## Test 2: synthetic images (4,008 test images; mean ± SD over the 5 test folds)

| measure | real only | synthetic only | real + synthetic | mix minus real [95% interval], folds mix ahead | verdict | mix minus synthetic [95% interval], folds mix ahead | verdict |
|---|---|---|---|---|---|---|---|
| element macro F1 | 95.0 ± 1.2 | 99.3 ± 0.2 | 99.2 ± 0.3 | +4.2 [+3.5, +4.8], 5 of 5 | clear: mix better | −0.1 [−0.3, +0.2], 3 of 5 | no measurable difference |
| damage macro F1 | 75.4 ± 10.1 | 99.9 ± 0.1 | 99.3 ± 0.6 | +23.2 [+22.0, +24.6], 5 of 5 | clear: mix better | −0.6 [−0.8, −0.3], 0 of 5 | clear: synthetic better |
| both labels right | 73.1% ± 8.9 | 99.2% ± 0.3 | 98.6% ± 0.8 | +25.3 [+23.9, +26.7], 5 of 5 | clear: mix better | −0.6 [−0.9, −0.2], 1 of 5 | clear: synthetic better |
| High-damage recall | 80.6% ± 15.8 | 100.0% ± 0.0 | 99.6% ± 0.4 | +19.1 [+17.0, +21.3], 5 of 5 | clear: mix better | −0.4 [−0.8, −0.1], 0 of 5 | no measurable difference |
| F1 Low | 80.7 ± 5.2 | 99.9 ± 0.1 | 99.4 ± 0.7 | +18.9 [+17.5, +20.4], 5 of 5 | clear: mix better | −0.6 [−0.9, −0.3], 0 of 5 | clear: synthetic better |
| F1 Medium | 58.0 ± 18.0 | 99.9 ± 0.1 | 99.0 ± 0.9 | +39.5 [+37.2, +41.9], 5 of 5 | clear: mix better | −0.9 [−1.3, −0.5], 0 of 5 | clear: synthetic better |
| F1 High | 87.6 ± 10.0 | 100.0 ± 0.1 | 99.7 ± 0.2 | +11.4 [+10.1, +12.8], 5 of 5 | clear: mix better | −0.3 [−0.6, −0.1], 0 of 5 | clear: synthetic better |

## Test 3: real photos and synthetic images together (5,712 test images; mean ± SD over the 5 test folds)

| measure | real only | synthetic only | real + synthetic | mix minus real [95% interval], folds mix ahead | verdict | mix minus synthetic [95% interval], folds mix ahead | verdict |
|---|---|---|---|---|---|---|---|
| element macro F1 | 87.6 ± 0.4 | 90.4 ± 0.4 | 91.2 ± 0.6 | +3.6 [+2.8, +4.4], 5 of 5 | clear: mix better | +0.8 [+0.1, +1.5], 4 of 5 | clear: mix better |
| damage macro F1 | 70.1 ± 7.5 | 86.3 ± 1.0 | 87.3 ± 0.8 | +16.6 [+15.4, +17.9], 5 of 5 | clear: mix better | +1.0 [+0.2, +1.8], 4 of 5 | clear: mix better |
| both labels right | 63.8% ± 6.5 | 80.9% ± 0.8 | 81.9% ± 0.6 | +18.0 [+16.6, +19.4], 5 of 5 | clear: mix better | +1.0 [+0.1, +1.8], 5 of 5 | clear: mix better |
| High-damage recall | 77.0% ± 14.0 | 90.4% ± 1.3 | 89.6% ± 3.1 | +12.8 [+10.8, +14.9], 4 of 5 | clear: mix better | −0.8 [−2.2, +0.5], 2 of 5 | no measurable difference |
| F1 Low | 75.8 ± 3.8 | 86.2 ± 1.3 | 88.6 ± 1.4 | +12.9 [+11.7, +14.2], 5 of 5 | clear: mix better | +2.4 [+1.2, +3.5], 5 of 5 | clear: mix better |
| F1 Medium | 53.1 ± 14.1 | 82.7 ± 1.6 | 83.1 ± 0.9 | +28.6 [+26.4, +30.7], 5 of 5 | clear: mix better | +0.4 [−0.7, +1.5], 3 of 5 | no measurable difference |
| F1 High | 81.3 ± 7.9 | 90.0 ± 0.9 | 90.2 ± 0.7 | +8.3 [+7.0, +9.8], 5 of 5 | clear: mix better | +0.2 [−0.7, +1.1], 2 of 5 | no measurable difference |

Read this test with care: 70% of its images are synthetic, so it mostly repeats test 2. The real-only model is low here because it never saw a synthetic image, not because it got worse on real photos.

## Low damage, the weak point of the synthetic-only model

Damage answers on the real test photos, pooled over the folds (568 photos per true level):

| true level | real-only model answers | synthetic-only model answers | real + synthetic model answers |
|---|---|---|---|
| Low | Low 372 (65%), Medium 152 (27%), High 44 (8%) | Low 177 (31%), Medium 342 (60%), High 49 (9%) | Low 362 (64%), Medium 175 (31%), High 31 (5%) |
| Medium | Low 194 (34%), Medium 239 (42%), High 135 (24%) | Low 59 (10%), Medium 359 (63%), High 150 (26%) | Low 163 (29%), Medium 268 (47%), High 137 (24%) |
| High | Low 56 (10%), Medium 125 (22%), High 387 (68%) | Low 29 (5%), Medium 153 (27%), High 386 (68%) | Low 49 (9%), Medium 143 (25%), High 376 (66%) |

The synthetic-only model called 342 of the 568 Low photos Medium and found only 31.2% of them. With the real photos in the training set this is gone: the mixed model finds 63.7% of the Low photos (real-only 65.5%) and calls 175 of them Medium (real-only 152). Its three damage recalls (Low 63.7%, Medium 47.2%, High 66.2%) look like the real-only model's (65.5%, 42.1%, 68.1%), not like the synthetic-only model's (31.2%, 63.2%, 68.0%).

F1 for Low: mix minus synthetic +20.9 [+16.6, +25.2] (clear), mix minus real +0.9 [−2.2, +4.1] (no real difference). The price against the synthetic-only model is Medium: F1 −4.0 [−7.5, −0.6] (clear: synthetic better), because that model answers Medium far more often.

## Second reading: the mixed model chooses on real and synthetic validation images pooled

Chosen settings: rotation 0 LR 3e-05 epoch 9; rotation 1 LR 3e-05 epoch 3; rotation 2 LR 0.0001 epoch 7; rotation 3 LR 3e-05 epoch 15; rotation 4 LR 0.0001 epoch 14.
On real photos: element F1 72.8 ± 2.7, damage F1 58.8 ± 2.0, both right 43.0% ± 2.1, High recall 66.8% ± 6.8.
Against the real model: element macro F1 +2.6 [+0.5, +4.8], 4 of 5 folds ahead (clear: mix better); damage macro F1 +0.7 [−1.6, +3.2], 4 of 5 folds ahead (no measurable difference); both labels right +1.0 [−1.6, +3.8], 4 of 5 folds ahead (no measurable difference); High-damage recall −1.4 [−5.2, +2.5], 2 of 5 folds ahead (no measurable difference).
Against the synthetic model: element macro F1 +3.3 [+1.0, +5.6], 4 of 5 folds ahead (clear: mix better); damage macro F1 +5.7 [+3.3, +8.1], 5 of 5 folds ahead (clear: mix better); both labels right +5.0 [+2.2, +7.8], 5 of 5 folds ahead (clear: mix better); High-damage recall −1.2 [−5.5, +2.9], 2 of 5 folds ahead (no measurable difference).
Same picture as the main reading: only the element type is clearly above the real-only model (+2.6 [+0.5, +4.8]); damage level, both labels right and High recall show no real difference. The result does not depend on which validation images the mixed model chooses on.

## Checks

- **The yardsticks are the ones reported in phase 7.** This phase's script recomputed phase 7's scores, choices and
  differences from the same run files: all identical (yes).
- **One phase 7 run repeated on this phase's machine** (`real__lr3e-05__r0`, 15 epochs, same 1,060 training
  photos): identical to the phase 7 run in every number: the loss and the validation scores of all 15 epochs, and the saved probabilities of all four image sets at every epoch (largest difference 0). So the numbers of the two phases can be compared directly.
- All 10 runs finished, none failed, no NaN. Library versions as in phase 7.

## Final real + synthetic model

Trained on all 1,704 real photos of the study and all 4,008 synthetic images (5,712 images, 476 per class), with LR 0.0001 and
stopped after epoch 13: the best mean real-validation score over the five rotations (65.71). Saved in
`models/clean_cv_v1_dinov3_vits_real_plus_synth_final/`. Checks: the loss fell in every epoch (from 1.59 to 0.66) and stayed finite; the saved file reloaded into a fresh network gives the same answers on all 5,712 training images; `predict.py` gives the same answers as the training pipeline on 24 original files; on its own training images the model gets both labels right for 99.96% (99.88% of the real photos, 100.00% of the synthetic images; a fit check, not a performance number). Training took 155 seconds.

On the 604 reserve photos (real, not used for training, unequal classes, 223 of them share a scene group with study photos; a
sanity check, not the headline), next to the real
224 px final model and the synthetic-only final model:

| reserve photos | model | element acc | element macro F1 | damage acc | damage macro F1 | both right |
|---|---|---|---|---|---|---|
| all (604) | real photos only (224 px final) | 75.0% | 61.2 | 57.5% | 56.3 | 43.2% |
| all (604) | synthetic images only | 69.7% | 56.4 | 60.6% | 52.7 | 41.2% |
| all (604) | real + synthetic | 68.4% | 54.3 | 62.7% | 60.1 | 42.2% |
| new scenes (381) | real photos only (224 px final) | 76.4% | 62.2 | 58.5% | 58.5 | 44.6% |
| new scenes (381) | synthetic images only | 70.1% | 55.8 | 57.0% | 51.0 | 39.1% |
| new scenes (381) | real + synthetic | 67.5% | 54.6 | 62.2% | 61.4 | 40.7% |

Paired comparison, mix minus real (bootstrap over scene groups): element accuracy −6.6 [−9.7, −3.6] on all photos
and −8.9 [−13.0, −5.0] on new scenes; damage accuracy +5.3 [+1.2, +9.7] and +3.7 [−1.6, +9.0]; both labels right
−1.0 [−5.1, +3.1] and −3.9 [−9.0, +1.3].
Mix minus synthetic-only: element accuracy −1.3 [−5.0, +2.3] and −2.6 [−7.3, +2.0]; damage accuracy
+2.2 [−2.3, +6.8] and +5.2 [−0.8, +11.3]; both labels right +1.0 [−3.5, +5.5] and +1.6 [−4.2, +7.3].

Recall per class, all reserve photos (photos in brackets). Real + synthetic: Wall 57.8% (332), Beam 66.7% (33), Slab 78.6% (14), Column 83.6% (225);
Low 60.0% (110), Medium 50.7% (211), High 72.8% (283). Real 224 px: Wall 67.2% (332), Beam 75.8% (33), Slab 78.6% (14), Column 86.2% (225); Low 68.2% (110), Medium 47.9% (211), High 60.4% (283).
Synthetic only: Wall 69.3% (332), Beam 69.7% (33), Slab 78.6% (14), Column 69.8% (225); Low 20.0% (110), Medium 68.7% (211), High 70.3% (283).
Share of reserve photos answered Low: real + synthetic 23.3%, real 29.5%, synthetic only 8.6%
(true share 18.2%).

**Reading.** On these photos the mixed final model and the real-only final model get the same share fully right (42.2% against 43.2%, −1.0 [−5.1, +3.1]), but not in the same way:

- **Element type: clearly worse** (68.4% against 75.0%, −6.6 [−9.7, −3.6]; on new scenes −8.9 [−13.0, −5.0]). The loss is in the Wall photos, which are more than half of the reserve set: the mixed model calls 55 of the 332 Wall photos Slab (real-only 28, synthetic-only 44), so its Wall recall is 58% against 67%.
- **Damage level: clearly better** (62.7% against 57.5%, +5.3 [+1.2, +9.7]; on new scenes the gain is not clear, +3.7 [−1.6, +9.0]). It catches more High photos (73% against 60%) and finds 60% of the Low photos (real-only 68%, synthetic-only 20%).

This does not match the cross-validation, where the element type was slightly better and the damage level unchanged. Two reasons to read the reserve check with care: each final model is a single training run, and its intervals cover the choice of photos only, not the variation from one training run to the next; and the reserve set is not balanced. What both checks agree on is the number that counts most: the share of photos with both labels right does not move.

Against the synthetic-only final model none of the three differences is clear (element −1.3 [−5.0, +2.3], damage +2.2 [−2.3, +6.8], both +1.0 [−3.5, +5.5]).

## What this means

- **For the robots (real photos) the mixed model is not a step up.** Cross-validation: both labels right 42.7% against 41.9%, no real difference; element type slightly better. Reserve photos: both labels right equal, element type worse, damage level better. Taken together: no gain that holds in both checks, and no loss overall.
- **What mixing does give:** one model that is also right on synthetic images (98.6% both labels right against 73.1% for the real-only model), without the Low-damage weakness of the synthetic-only model. If a single model has to cover both kinds of images, this is the one.
- **On real photos the synthetic images added no reliable gain to what the real photos already teach.** A likely reason (not tested): every synthetic image was generated from four of these same real photos, so it shows the same cracks and scenes again in another form.
- **Not tested:** other shares of real and synthetic images (here real photos are about 30% of the training set and nothing was weighted), training on synthetic images first and on real photos afterwards, and newly generated images. Each would be a new experiment.
- The real-photo model in `models/clean_cv_v1_dinov3_vits_final/` was not changed and stays the simpler choice for real photos alone.

## Cost and what went wrong on the way

One Colab L4 machine for 43 minutes, about 1.8 compute units.

No run failed. One small thing: the first two mixed runs took 435 seconds instead of about 305, because the repeated phase 7 run and a one-epoch trial of the final training shared the GPU with them (no result is affected).

## Files here

- `runs/`: the 10 mixed runs and the repeated real run (`.json` with the per-epoch history, `.npz` with the
  probabilities of the four sets per epoch). The real-only and synthetic-only runs are in `../07_synth_only/runs/`.
- `results.json`: everything above with per-fold numbers, choices, validation curves, confusion tables, the repeat
  check and the check against phase 7.
- `predictions_selected_p8.csv`: per-image test predictions at the chosen settings, for the three models.
- `reserve_real224_vs_real_plus_synth.json`, `reserve_synth_only_vs_real_plus_synth.json`: the paired reserve
  comparisons of the final models.
- `real_plus_synth_chart.html`: the results as a picture, drawn by `vision/p8_chart.py`.
- `inputs/`: `SHA256SUMS` of the files sent to the machine (the images, labels and split of phase 7, unchanged, and
  the new code archive) and `code.tar`, the code that ran there. The synthetic labels are in `../07_synth_only/inputs/`.
- `logs/`: the logs of the two training processes, the cache build, the repeated run, the one-epoch trial of the
  final training, the final training, the progress checks, and what the analysis script printed.

Code: `vision/p7_synth_cv.py` (the `mix` training set), `p8_analyze.py`, `p7_final_train.py --train-set mix`,
`p7_reserve_compare.py` and `p8_chart.py`.

