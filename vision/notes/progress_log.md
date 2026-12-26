# Clean-start crack classification study: scientific log

This is the log of the final vision round (18–21 Dec 2026). It was written during the work: the rules were fixed before
the results were read (exceptions are stated where they happened), and the notebooks check their numbers against it. For publication (26 Dec 2026) it was cut to the
scientific entries: notes about machines, file transfers and budgets were removed. No rule, result or decision was
changed. The few sentences added later are marked "added 26 Dec". Times are the times of the entries; they show what
was fixed before what was read.

Task (18 Dec 2026): phases 1–4. Balanced real set, five-fold cross-validation, small models (< 30M parameters)
including Meta's EUPE and TII's SigLino, all results presented for a joint choice. No duplicates, no AI-generated photos.

## 18 Dec 2026
- 22:30 **Phase 1a, file audit (CPU only, no neural network):** all 2,373 photos present, every checksum matches the
  table and the checksum file, every photo opens (all WebP, RGB, none animated), no extra files, class counts match the manifest
  (smallest class 150). No two files are identical, and no two photos have identical pixels. 8 photo pairs look very alike on a
  coarse picture fingerprint (36 pairs at a looser setting): these go to the duplicate review.
  Sizes: median 1024 × 960 px; 17 photos have a short side under 224 px (smallest 97 px); 55 are grey-scale.
- 22:35 Found the project's own AI-generated images for the cross-check: the November training pack (798 + 1,800) and the
  original upload folder (1,260 in the class folders, plus the zip archives of the generated sets).
- 22:45 Generated images catalogued: 6,262 distinct files (3,660 full-size originals at 1536 × 1024, the rest resized copies);
  5,859 more copies sit in other archives.
- 22:50 **Frozen features done for all 11 models** on a Colab L4. Every model loads and gives finite
  features. SigLino-30M checked against its official code: same output (largest difference 4e-6). Backbone sizes and speed
  (photos per second, batch 64, bfloat16): DINOv2-S 21.6M 1,548; SigLino-30M 28.6M 610; EUPE-T 5.5M 3,359; EUPE-S 21.6M 1,455;
  EUPE-ConvNeXt-T 27.8M 1,161; DINOv3-S 21.6M 1,448; DINOv3-S+ 28.7M 1,163; DINOv3-ConvNeXt-T 27.8M 1,161; DeiT-S 21.7M 2,308;
  DeiT-T 5.5M 5,601; Swin-T 27.5M 821. All under 30M.
- 22:55 Fine-tune timing (15 epochs, one run): DINOv2-S 47 s, SigLino 88 s, Swin-T 72 s -> all 220 runs about 3.5-4 h.
- 22:57 **The AI check was changed, before any flagged photo was seen:** only (A) where the photo came from, (B) dates and
  camera data, (C) a detector model, now the main method. Dropped: the cross-check against our own generated images and
  the "real vs our generated" probe (not computed: no result exists), and judging "AI or not" by eye. Earlier
  "looks AI-generated" notes made by eye were withdrawn; none is used to set a photo aside. (Added 26 Dec: the six photos
  concerned are listed in `01_audit/visual_notes.csv`; three carry a stock-site watermark. The detector rule below set two
  of the six aside; the other four are in the study set.)
- 23:00 Looked at every thumbnail sheet (team and web photos at 300 px, dataset photos at 150 px) for things that are not
  photographs: 20 set aside (report figures with printed captions, false-colour strain maps, collages with insets,
  arrows or line drawings, a phone screenshot, a photo with text labels drawn on). All dataset sheets: plain photos.
- 23:10 **Detector test on our kind of picture.** Main detector Community Forensics (OwensLab/commfor-model-384, ViT-S 21.8M):
  authors' own class and test preprocessing (resize 440, centre crop 384); weights load with no missing or unexpected keys;
  the authors' DALL-E 2 test images score 0.79-1.00. Negatives: 1,265 photos that are real by origin (post-earthquake surveys
  and lab tests). Positives: 372 of our own generated images at full size, put through the dataset's own step (long side
  1,280 px, WebP quality 80; quality inferred from the dataset files, as the export code is not in the repo).
  | detector | ROC AUC | caught at 0.5% / 1% / 2% false alarms |
  |---|---|---|
  | Community Forensics (main) | 0.74 | 0.3% / 1.9% / 3.5% |
  | haywoodsloan/ai-image-detector-deploy | 0.77 | 9.7% / 11.0% / 14.0% |
  | umm-maybe / Organika / Ateeqq / dima806 | 0.42-0.63 | 0% / 0% / 0% |
  The main detector is weak on our images. haywoodsloan is clearly better on the same test, so it decides (as the rule
  allows), but it still misses about 9 of 10 generated images: **no detector here can prove the set is free of AI images.**
  Rule fixed before looking: flagged at the 1% cut-off (score >= 0.186) AND neither source nor date/camera data vouches ->
  set aside. 25 photos flagged: 17 real by origin or vouched (Wikimedia "Ghost Town": Sony RX100 data, 2017; Izmit 1999:
  NOAA archive) -> kept as false alarms; **8 set aside** (6 team photos with no source, date or camera data; 2 Pexels photos
  whose pages refuse lookup and whose files carry no camera data). These 8 may well all be false alarms.
  Every flagged photo (also the 19 flagged only by the main detector) is on a sheet, so that the team can overrule the decision.
- 23:20 **Duplicates.** Copy-detection features (Meta SSCD) and DINOv2 on six views per photo (full, mirrored, four crops),
  plus a rotation pass (90/180/270 and flips: one research set holds turned copies). 207 candidate pairs looked at on pair
  sheets: 54 "same photo" (copies, crops, resizes, rotations), 109 "same scene" (different shots), the rest unrelated.
  40 copies set aside, the largest copy kept. **26 of the 40 copies carry a different label from the kept copy** (e.g. the
  same photo labelled Wall/Low and Column/Medium): a labelling-consistency issue to report, not fixed here.
  Copies came mostly from the two Mendeley sets (20) and the team photos (12).
- 23:25 **Exclusions: 65 photos** (40 duplicates incl. 3 also not photos, 17 not photographs, 8 detector + no vouch).
  Class sizes after: W/L 219, W/M 252, W/H 287, B/L 144, B/M 162, B/H 153, S/L 149, S/M 149, **S/H 142**, C/L 166, C/M 216,
  C/H 269. Four classes are now under 150; nothing topped up.
- 23:27 **Phase 2 (on Colab):** 142 photos per class drawn with seed 20261218 -> 1,704 in the study, 604 in reserve.
  Groups: building/specimen from catalogue titles, same document, plus the 163 same-photo/same-scene pairs -> 1,266 groups
  (largest 64 photos, one survey building). StratifiedGroupKFold, 20 seeds tried, most even kept (seed 3): fold sizes
  322/322/384/333/343, class counts per fold 21-38. **No group crosses folds.** Rotation r: test fold r, val fold r+1.
- 23:52 **Fine-tuning started** (Colab L4): 11 models x 2 head set-ups x 2 learning rates x 5 rotations = 220 runs, two
  runs side by side.
- 00:12 **Frozen regimes done** (A kNN, B logistic regression). k and C chosen on validation folds only.
  Logistic regression beats kNN for every model. Element macro F1 (mean ± SD over 5 test folds): DINOv3-S+ 67.6 ± 0.5,
  EUPE-ConvNeXt-T 67.3 ± 0.7, DINOv3-S 67.2 ± 1.2, DINOv3-ConvNeXt-T 66.3, EUPE-S 65.4, DINOv2-S 64.8, SigLino 64.6,
  Swin-T 63.8, EUPE-T 62.2, DeiT-S 59.6, DeiT-T 56.6. Damage macro F1: EUPE-ConvNeXt-T 57.6, SigLino 57.3, EUPE-S 56.3,
  DINOv2-S 55.6. Both labels right: EUPE-ConvNeXt-T 39.5, SigLino 37.6, DINOv3-S+ 37.3. Results in 03_frozen/results.
- 03:01 **Fine-tuning done: 220 of 220 runs, none failed** (`04_finetune/runs`).
  LR and epoch chosen per rotation on the validation fold only; test read once at that choice.
- The optional damage-only control was skipped to stay inside the compute budget. Phases 1–4 used 11.47 Colab compute
  units.
- 03:20 **Phase 4 report** in 05_results (report.html and report.pdf, results_table.csv, predictions_selected.csv with
  source per photo, pooled confusions, choices, group-level paired bootstrap).
  Fine-tuned element macro F1: DINOv3-S+ 70.7 ± 2.0, DINOv3-S 70.7 ± 2.1 (element head) / 70.2 ± 1.8 (both heads),
  EUPE-S 69.5, SigLino-30M 69.3 / 69.0, DINOv3-ConvNeXt-T 68.8, DINOv2-S 67.7, EUPE-ConvNeXt-T 68.4, Swin-T 66.3,
  EUPE-T 66.0, DeiT-S 63.1, DeiT-T 60.6. Damage macro F1: SigLino 58.7, DINOv3-S 57.8, EUPE-ConvNeXt-T (frozen) 57.6,
  EUPE-S 57.4. Both labels right: DINOv3-S 42.2, SigLino 41.0, DINOv3-S+ 40.3, EUPE-S 40.2.
  Bootstrap: every gap among the leaders < 1.5 points, all 95% intervals cross zero -> statistical tie.
  Shortlist offered (not a decision): DINOv3-S and SigLino-30M; alternates DINOv3-S+ and EUPE-S.
- 03:21 **Pairwise check added** (`p4_pairwise.py` -> `05_results/pairwise.json`). Every pair of fine-tuned models is compared with the group
  bootstrap (4000 resamples) and with the fold-by-fold count; a gap counts as clear only when both agree.
  The four leaders (DINOv3-S, DINOv3-S+, EUPE-S, SigLino-30M) cannot be separated on element F1, damage F1 or both
  labels right. Against DINOv3-S (most photos fully right) the six models from DINOv2-S down are clearly behind on
  element and on both labels right; EUPE-ConvNeXt-T on both labels right only.
  Fine-tuning against the frozen backbone: +3 to +4 element F1 and +3 to +5.5 both labels right for the leaders;
  damage +1 to +4, inside the noise for most models. High recall often falls after fine-tuning (the models answer
  "High" less often; the High-class F1 moves by 2.3 points at most).
  Report wording corrected: DINOv3-S High recall swings 53-81% between folds (it was called steady); DINOv3 licence
  terms read (not limited to research use; military and weapons uses banned; copies carry the same agreement).
- 03:27 **Duplicate label conflicts counted per photo**: the 40 copies set aside belong to 30
  photos that were in the set more than once; for 18 of those 30 the copies did not all carry the same label
  (element differed in 13, damage level in 12). Small sample, but a sign that label disagreement caps the scores.

## 19 Dec 2026: choice of the model

- 10:44 **The team chose DINOv3 ViT-S** (both labels). To see why the results are so close, a same-mistakes check
  was run (`p4_overlap.py` -> `05_results/error_overlap.json`, no GPU): the four leaders give the same damage
  answer on 70.6% of photos (pairs 68.5-72.8%) but match the label on only 56.9-58.5%; on 19.5% of photos all four are
  wrong, and in 76.2% of those they give the same wrong answer (unrelated mistakes would give 3.2%). Element: they agree
  on 79.5%, match the label on 69.0-70.8%, all four wrong on 15.6% (same wrong answer in 74.0%; unrelated: 0.8%).
  No model of the 11 gets the damage level right on 138 photos (element: 130); the ids are in the json.
  Reading: the limit is in the photos and labels, not in the model. All models saw 224 x 224 px input.

## 19 Dec 2026: final model (phase 5) and the 448 px test (phase 6)

Decision (19 Dec): DINOv3 ViT-S, trained on the balanced set only (142 photos per class, 1,704 photos).

- 10:40 **Recipe checked** from the ten run files `dinov3_s__both__lr*__r*.json`. Mean validation score by epoch,
  LR 3e-5: 49.2, 57.9, 61.1, 62.0, 63.6, **63.7 (epoch 6, best)**, 63.4, 63.4, 63.1, 63.3, 63.1, 63.6, 63.3, 63.3, 63.0;
  LR 1e-4 best 63.0 at epoch 5. Test folds not looked at.
- 10:58 **Final 224 px model trained** (`p5_final_train.py`): 1,704 subset photos (asserted 142 per
  class), seed 20261219, backbone LR 3e-5, head LR 1e-3, 54 steps per epoch, 15-epoch schedule, stopped after epoch 6
  (324 steps), 23 s of training on the L4. Loss per epoch 2.40, 1.95, 1.71, 1.59, 1.50, 1.40 (finite, falls every
  epoch; the study's runs at this LR: 2.44, 2.13, 1.84, 1.67, 1.55, 1.46 on about 1,060 photos and fewer steps).
  Checks: round trip (166 float32 tensors identical; probabilities on all 1,704 photos within 2.4e-7, same answers);
  `predict.py` on 24 original files (2 per class) gives the same answers, its 384 px photo tensors are byte-identical
  to the training cache, and with TF32 off its probabilities equal the training path exactly (with TF32 on, gap up to
  0.00044 from GPU arithmetic); training-set fit (fit check only) element 88.7%, damage 75.4%, both 66.6%.
  Reserve photos (604, never used for training; unequal classes, no Slab/High): element acc 75.0% / macro F1 61.2, damage 57.5% /
  56.3, both right 43.2%; new scenes only (381): element 76.4% / 62.2, damage 58.5% / 58.5, both 44.6%.
  (Added 26 Dec: 223 of the 604 reserve photos share a scene group with study photos; the 381 in new scenes do not.)
- 10:55 **A 448 px test was added** (cross-validation as in the study, only the picture size changed: input 448,
  photo cache 768; then a final 448 model whatever the result). Input size and cache side became parameters of
  `common.py` / `p3_finetune.py` with defaults 224 / 384 (study results unchanged; checked by re-deriving the study's
  dinov3_s numbers with `p6_compare.py`: identical).
- 11:03 448 runs started, two side by side, batch 32. About 7.7 minutes per run when paired (224: 72 s). The first
  machine was reclaimed at 11:28, after rotation 1 had finished but before its files were copied off; rotation 0 was
  safe, rotation 1 was run again.
- 12:20 **448 cross-validation done**: 10 of 10 runs, none failed. Rotation 1 was rerun after the lost machine; the
  lost copy's best validation scores were 0.677 / 0.670, the rerun's 0.670 / 0.673 (GPU training is not bit-for-bit
  repeatable). Choices on validation only: r0 LR 1e-4 epoch 4, r1 1e-4/5, r2 1e-4/6, r3 1e-4/12, r4 3e-5/13.
  Speed on the idle L4 (batch 64, bf16): 224 px 1,472 photos/s, 448 px 271 (5.4x slower); training memory at batch 32
  1.7 GB vs 6.1 GB; one run about 363 s vs 70 s (paired).
- 12:21 **Comparison** (`p6_compare.py`, same 1,704 test photos, group bootstrap 4,000, rule fixed before: clear only if
  the interval excludes 0 AND >= 4 of 5 folds agree), 448 minus 224: element F1 71.2 ± 2.5 vs 70.2 ± 1.8, +1.0
  [-0.7, +2.8], 3/5 folds; damage F1 57.6 vs 57.8, -0.5 [-2.7, +1.7], 2/5; both right 40.3% vs 42.2%, -1.9
  [-4.1, +0.4], 1/5; High recall 65.0% vs 67.9%, -2.3 [-5.5, +0.9], 2/5; F1 Low -1.8, Medium +1.4, High -1.2.
  **No measurable difference on any measure.**
- 12:22 **Final 448 px model**: LR 1e-4, stopped after epoch 12 of 15 (best mean validation, 64.88;
  LR 3e-5 had 64.77 at epoch 13), seed 20261219, 218 s training. Loss 2.31, 1.84, 1.60, 1.44, 1.27, 1.11, 0.98,
  0.88, 0.80, 0.76, 0.74, 0.72. Checks all pass (round trip within 2.4e-7; predict.py 24/24 same answers, max
  difference 1e-6, 768 px pixels byte-identical). Training fit 99.9% / 99.8% / 99.7% (near memorisation).
  Reserve: element 69.2% (224: 75.0%), damage 60.4% (57.5%), both 40.6% (43.2%); new scenes: element 70.1% (76.4%),
  damage 57.5% (58.5%), both 38.6% (44.6%). Paired group bootstrap: element -5.8 [-9.1, -2.3] (all), -6.3
  [-10.1, -2.5] (new scenes); damage not clear. The two finals also differ in LR and length, single runs.
- Phases 5 and 6 used 4.10 Colab compute units.

## 20 Dec 2026: phase 7, a model trained on the synthetic images alone

Decision (20 Dec): the 448 px model is not used. Next question: a model trained on the synthetic images alone, with
cross-validation, tested on real test photos and on synthetic test images.

**Plan, fixed at 14:45 before any number exists:**
- **Folds.** A synthetic image belongs to the fold of the four real photos it was made from (`fold_of_references`;
  checked on 20 Dec: all four references of every image lie in that fold, and no scene crosses folds). The study's
  rotation is kept: in rotation r the test fold is r and the validation fold is r+1. So no training image, real or
  synthetic, comes from a scene of the test fold or of the validation fold.
- **Recipe.** The study's, unchanged (`p3_finetune.py`): DINOv3 ViT-S/16, both heads, 224 px, 15 epochs, backbone LR
  3e-5 and 1e-4, seed 1000 + 17 r. Only the training images change.
- **Arms.** `synth`: all synthetic images of the three training folds (2,322 to 2,493 per rotation).
  `real`: the real photos of the three training folds, i.e. the study's own runs repeated in the same script. It is
  the check that the script is right and the only way to test a real-trained model on the synthetic images.
  `synthm`: synthetic images cut at random to the number of real training photos per class (same amount of data).
- **Tests, each read once at the chosen setting:** the real photos of the test fold (1,704 over the five rotations)
  and the synthetic images of the test fold (4,008 over the five rotations).
- **Choice of LR and epoch, per rotation:** best validation score (mean of element and damage macro F1), as in the
  study. Main rule: each arm chooses on validation images of its own kind, so the synthetic arms use no real photo
  anywhere. Second reading for the synthetic arms: the same runs with the choice made on the real validation photos.
- **Measures:** element macro F1, damage macro F1, both labels right, High recall; mean ± SD over the five test folds.
  Main question: synthetic-only against real-only on the same real test photos, judged with the rule of phase 6
  (clear only if the 95% interval of the group bootstrap, 4,000 resamples, excludes zero AND at least 4 of 5 folds
  agree). On the synthetic test images the bootstrap resamples images one by one; they share reference photos, so
  that interval is somewhat too narrow.
- **Final model:** one model trained on all 4,008 synthetic images, LR and stopping epoch from the best mean
  synthetic-validation score over the five rotations (the rule of the two earlier final models), then the 604 reserve
  photos as a sanity check against the 224 px real model.

- 14:47 Scripts written (`p7_prepare.py`, `p7_synth_cv.py`, `p7_final_train.py`, `p7_analyze.py`,
  `p7_reserve_compare.py`, `p7_chart.py`). `p7_prepare.py`: all 4,008 synthetic images present, 334 per
  class, every reference in the image's own fold and class, no scene crosses folds. Training images per rotation:
  synthetic 2,493 / 2,348 / 2,322 / 2,418 / 2,443, real 1,060 / 998 / 987 / 1,028 / 1,039.
  Checks without GPU: the analysis code gives the study's own numbers from the study's saved predictions (element
  70.17 ± 1.81, damage 57.77 ± 2.74, both 42.21 ± 2.48, High recall 67.94 ± 10.56), and `p7_reserve_compare.py`
  gives the saved 224 against 448 reserve comparison (same differences, intervals within 0.2).
- The GPU was not free for 4.5 hours. Meanwhile the fold selection and leak checks of `p7_synth_cv.py` were run on the
  real tables for all five rotations and three arms: they pass, the size-matched arm has exactly the real counts per
  class, and its random draw repeats.
- 19:35 One NVIDIA L4, with the same library versions as the 224 model (torch 2.14.1+cu130, timm 1.0.32, torchvision
  0.29.1+cu130, pillow 13.0.0, numpy 2.4.6, safetensors 0.8.0). All checksums OK: 2,373 real photos, 4,008 synthetic
  images. A smoke test (two one-epoch runs) passed.
- 19:53 **The 30 runs started** (two processes side by side). The real arm of rotation 0 chooses LR 1e-4 and epoch 6, the
  same as the study did.
- 20:36 **All 30 runs finished**, none failed, no NaN. 20:37 `p7_analyze.py`; 20:38 to 20:40 final model on the same
  machine (LR 3e-5, stopped after epoch 8: best mean synthetic-validation score, 99.56). About 2.9 compute units.

### Phase 7 results (20 Dec 2026)

Rules as fixed at 14:45, nothing changed after seeing numbers. Mean ± SD over the five test folds; differences are
synthetic minus real, pooled over the folds, 95% interval from 4,000 paired resamples (by scene group on real photos).

**Tested on real photos (1,704):**

| measure | real only | synthetic only | difference [95% interval] | folds synthetic ahead | verdict |
|---|---|---|---|---|---|
| element macro F1 | 70.0 ± 2.1 | 69.4 ± 1.1 | −0.7 [−2.9, +1.4] | 2 of 5 | no measurable difference |
| damage macro F1 | 57.6 ± 2.8 | 53.1 ± 3.6 | −5.0 [−7.7, −2.1] | 0 of 5 | clear: real better |
| both labels right | 41.9% ± 3.2 | 37.9% ± 3.2 | −4.0 [−6.8, −1.1] | 0 of 5 | clear: real better |
| High recall | 68.5% ± 10.5 | 67.7% ± 4.2 | −0.2 [−4.4, +4.1] | 2 of 5 | no measurable difference |
| F1 Low | 61.8 ± 7.2 | 42.1 ± 6.8 | −20.0 [−24.9, −15.3] | 0 of 5 | clear: real better |
| F1 Medium | 43.1 ± 7.0 | 50.5 ± 4.1 | +6.4 [+2.5, +10.3] | 5 of 5 | clear: synthetic better |
| F1 High | 68.0 ± 3.4 | 66.8 ± 3.2 | −1.3 [−4.5, +1.9] | 2 of 5 | no measurable difference |

**Tested on synthetic images (4,008):** synthetic only 99.3 / 99.9 / 99.2% / 100.0% (element F1, damage F1, both
right, High recall); real only 95.0 ± 1.2 / 75.4 ± 10.1 / 73.1% ± 8.9 / 80.6% ± 15.8. The synthetic test is far easier
than the real one.

- **Where the synthetic-only model loses: Low damage.** On real test photos it calls 342 of the 568 Low photos Medium
  (Low recall 31.2%, real model 65.5%). The mirror image: the real-only model calls 630 of the 1,336 synthetic Medium
  images Low and 260 of the 1,336 synthetic High images Medium. Both say that the synthetic images look milder than
  real photos of the same label (as the models see them; not checked by eye).
- **Same amount of data** (synthetic cut to the real count): element F1 68.7, damage F1 52.7, both right 36.6%. All
  synthetic images against that: +0.8, +0.5, +1.4, none clear. More images of this kind do not help measurably.
- **Second reading** (synthetic models choose on real validation): damage F1 −6.3 [−9.0, −3.5] and both right −5.0
  [−7.8, −2.2] against the real model. The gap does not come from the choice rule.
- **Labels judged by the real-trained model** (each image by the model that never saw its reference photos): element
  agrees 95.1%, damage level 76.9% (Low 98 to 100%, High 75 to 87%, Medium 43 to 57%). The judge itself is right on
  58.6% of real photos for the damage level.
- **The script repeats the study:** rerun of the real model against the study's saved predictions: element F1 70.0
  against 70.2, damage F1 57.6 against 57.8, both right 41.9% against 42.2%; same answer on 98.5% (element) and 97.8%
  (damage) of the photos. Folds 0, 1 and 3 gave identical scores; in fold 4 the rerun chose epoch 7, the study 14.
- **Final synthetic-only model** (all 4,008 images, no real photo): all checks passed. Reserve photos (604, real,
  not used for training), against the real 224 px final model: element 69.7% against 75.0% (−5.3 [−8.7, −1.7]), damage 60.6%
  against 57.5% (+3.1 [−2.0, +8.3]), both right 41.2% against 43.2% (−2.0 [−6.5, +2.6]). New scenes (381): 70.1% against
  76.4%, 57.0% against 58.5%, 39.1% against 44.6% (−5.5 [−11.6, +0.5]). It answers Low for 8.6% of the reserve photos
  (real model 29.5%).
- Not tested here: real photos and synthetic images mixed in training (phase 8); synthetic images regenerated to match the
  damage of real photos.

## 20 Dec 2026 (evening): phase 8, real photos and synthetic images together

**Question:** train on the real photos and the synthetic images together and test on the same three tests: the real
photos, the synthetic images, and both together, measured exactly as in phase 7.

**Design, fixed at 21:50 before any number exists:**
- **New training set `mix`:** the real photos and the synthetic images of the three training folds together, as one
  set (3,309 to 3,553 images per rotation; real photos are about 30% of it). Same folds, network, recipe, seeds, two
  learning rates and 15 epochs as phase 7. 10 runs. Checked on the real tables before the start: the set is exactly
  the `real` set plus the `synth` set of phase 7, the old sets are unchanged, and no scene is shared between
  training and the held-out images.
- **Yardsticks, not retrained:** the `real` and `synth` runs of phase 7 (same code, seeds and test images). One of
  them (`real`, LR 3e-5, rotation 0) is repeated on the new machine as a check that machine and code give phase 7's
  numbers again.
- **Three tests per rotation:** the real test photos, the synthetic test images, and both together (pooled by image,
  so about 30% real and 70% synthetic).
- **Choice of learning rate and epoch for `mix`: on the real validation photos**, the same rule as the real model.
  Real photos are the target, and a model that trains on real photos may use real validation photos. The `real` and
  `synth` models keep their phase 7 choices (real validation; synthetic validation). Second reading: `mix` chooses
  on the real and synthetic validation images pooled.
- **Measures and verdicts as in phase 7:** element macro F1, damage macro F1, both labels right, High recall, F1 per
  class. Differences `mix − real` and `mix − synth`, pooled over the five test folds, 95% interval from 4,000 paired
  resamples (scene groups for real photos, single images for synthetic images, both at once for the combined test).
  "Clear" only if the interval excludes zero and at least 4 of 5 folds agree.
- **Final model:** all 1,704 real photos and all 4,008 synthetic images, with the LR and stop epoch of the best mean
  real-validation score over the five rotations; the same checks; the 604 reserve photos against the real 224 px
  final model and the synthetic-only final model.

- 21:48 One NVIDIA L4, same library versions as in phase 7. Every checksum right: 2,373 real photos, 4,008 synthetic
  images. 21:54 runs started: the 10 `mix` runs and the repeated `real` run.
- 21:58 **Repeat check passed:** `real__lr3e-05__r0` on this machine is identical to the phase 7 run: the loss and the
  validation scores of all 15 epochs and the saved probabilities of all four image sets at every epoch (largest
  difference 0). 22:00 a one-epoch trial of the final-model script on the mixed set ran through all its steps.
- 22:22 **All 10 `mix` runs done**, none failed, no NaN. About 305 s per run; the first two took 435 s because the
  repeated run and the trial shared the GPU with them.
- 22:26 Final model started with the setting the rule gives (LR 0.0001, stop after epoch 13); done 22:29. About 1.8 compute
  units.

### Phase 8 results (20 Dec 2026)

Rules as fixed at 21:50, nothing changed after seeing numbers. Mean ± SD over the five test folds; differences are
pooled over the folds, 95% interval from 4,000 paired resamples. The real-only and synthetic-only columns are the
phase 7 runs; this phase's script recomputed phase 7's scores, choices and differences from them: all identical.

**Test 1, real photos (1,704):**

| measure | real only | synthetic only | real + synthetic | mix minus real [95% interval] | folds mix ahead | verdict |
|---|---|---|---|---|---|---|
| element macro F1 | 70.0 ± 2.1 | 69.4 ± 1.1 | 72.4 ± 2.4 | +2.2 [+0.1, +4.4] | 4 of 5 | clear: mix better |
| damage macro F1 | 57.6 ± 2.8 | 53.1 ± 3.6 | 58.8 ± 2.1 | +0.9 [−1.3, +3.2] | 3 of 5 | no measurable difference |
| both labels right | 41.9% ± 3.2 | 37.9% ± 3.2 | 42.7% ± 1.9 | +0.8 [−1.7, +3.4] | 4 of 5 | no measurable difference |
| High-damage recall | 68.5% ± 10.5 | 67.7% ± 4.2 | 66.1% ± 9.5 | −1.9 [−5.7, +1.9] | 3 of 5 | no measurable difference |
| F1 Low | 61.8 ± 7.2 | 42.1 ± 6.8 | 63.0 ± 5.0 | +0.9 [−2.2, +4.1] | 2 of 5 | no measurable difference |
| F1 Medium | 43.1 ± 7.0 | 50.5 ± 4.1 | 46.2 ± 3.2 | +2.4 [−1.2, +6.1] | 3 of 5 | no measurable difference |
| F1 High | 68.0 ± 3.4 | 66.8 ± 3.2 | 67.3 ± 3.5 | −0.6 [−3.4, +2.2] | 2 of 5 | no measurable difference |

Mix minus synthetic on real photos: element F1 +2.9 [+0.6, +5.3] (clear: mix better); damage F1 +5.8 [+3.3, +8.3] (clear: mix better); both right +4.8 [+1.9, +7.5] (clear: mix better); High recall −1.8 [−6.1, +2.5] (no measurable difference).

**Test 2, synthetic images (4,008)** (element F1 / damage F1 / both right / High recall): real + synthetic
99.2 ± 0.3 / 99.3 ± 0.6 / 98.6% ± 0.8 / 99.6% ± 0.4; synthetic only 99.3 ± 0.2 / 99.9 ± 0.1 / 99.2% ± 0.3 / 100.0% ± 0.0; real only
95.0 ± 1.2 / 75.4 ± 10.1 / 73.1% ± 8.9 / 80.6% ± 15.8. Mix minus synthetic: element F1 −0.1 [−0.3, +0.2] (no measurable difference); damage F1 −0.6 [−0.8, −0.3] (clear: synthetic better); both right −0.6 [−0.9, −0.2] (clear: synthetic better); High recall −0.4 [−0.8, −0.1] (no measurable difference).
Mix minus real: all four clearly higher (both right +25.3 [+23.9, +26.7] (clear: mix better)).

**Test 3, both together (5,712; 70% synthetic):** real + synthetic 91.2 ± 0.6 / 87.3 ± 0.8 / 81.9% ± 0.6 / 89.6% ± 3.1;
synthetic only 90.4 ± 0.4 / 86.3 ± 1.0 / 80.9% ± 0.8 / 90.4% ± 1.3; real only 87.6 ± 0.4 / 70.1 ± 7.5 / 63.8% ± 6.5 / 77.0% ± 14.0.
Mix minus synthetic: element F1 +0.8 [+0.1, +1.5] (clear: mix better); damage F1 +1.0 [+0.2, +1.8] (clear: mix better); both right +1.0 [+0.1, +1.8] (clear: mix better); High recall −0.8 [−2.2, +0.5] (no measurable difference).
Mix minus real: element F1 +3.6 [+2.8, +4.4] (clear: mix better); damage F1 +16.6 [+15.4, +17.9] (clear: mix better); both right +18.0 [+16.6, +19.4] (clear: mix better); High recall +12.8 [+10.8, +14.9] (clear: mix better).

- **Chosen settings of the mixed model** (on real validation): rotation 0 LR 0.0001 epoch 5; rotation 1 LR 3e-05 epoch 7; rotation 2 LR 0.0001 epoch 7; rotation 3 LR 3e-05 epoch 14; rotation 4 LR 0.0001 epoch 14.
- **The Low-damage weakness of the synthetic-only model is gone.** Low recall on real test photos: real + synthetic
  63.7%, real only 65.5%, synthetic only 31.2%. Low photos called Medium: 175, 152 and 342 of 568.
  Against the synthetic-only model the mixed model loses a little at Medium (F1 −4.0 [−7.5, −0.6]).
- **Second reading** (the mixed model chooses on real and synthetic validation pooled), on real photos against the
  real model: element F1 +2.6 [+0.5, +4.8] (clear: mix better); damage F1 +0.7 [−1.6, +3.2] (no measurable difference); both right +1.0 [−1.6, +3.8] (no measurable difference); High recall −1.4 [−5.2, +2.5] (no measurable difference). Same picture.
- **Final real + synthetic model** (5,712 images, 476 per class, LR 0.0001, stopped after epoch 13, 155 s): the loss
  falls in every epoch (1.59 to 0.66); the saved file reloaded gives the same answers on all 5,712 images;
  `predict.py` agrees on 24 original files; fit on its own training images 99.96% both right.
- **Reserve photos (604, real, not used for training), the three final models** (real 224 px / synthetic only / real + synthetic):
  element right 75.0% / 69.7% / 68.4%; damage right 57.5% / 60.6% / 62.7%; both right 43.2% / 41.2% / 42.2%.
  Mix minus real: element −6.6 [−9.7, −3.6], damage +5.3 [+1.2, +9.7], both −1.0 [−5.1, +3.1]; on new scenes
  (381): −8.9 [−13.0, −5.0], +3.7 [−1.6, +9.0], −3.9 [−9.0, +1.3]. Mix minus synthetic only: −1.3 [−5.0, +2.3],
  +2.2 [−2.3, +6.8], +1.0 [−3.5, +5.5]. The mixed model calls 55 of the 332 reserve Wall photos Slab (real 28,
  synthetic only 44).
- **Reading.** The cross-validation (the main evidence) and the reserve check do not agree on the parts: element type
  slightly better in cross-validation and clearly worse on the reserve photos; damage level unchanged in
  cross-validation and clearly better on the reserve photos. Each final model is a single training run and the reserve
  set is not balanced. Both agree that the share of photos with both labels right does not move. So on real photos
  the mixed model brings no reliable gain and no overall loss; what it adds is one model that is also right on
  synthetic images, without the Low-damage weakness of the synthetic-only model.
- Not tested here: other shares of real and synthetic images or weighting, training on synthetic images first and on
  real photos afterwards, newly generated images.

## 20 Dec 2026 (night): why the real-photo score stays near 70 / 58 (no GPU)

**Question:** the team's target for the real-photo test is more than 85 (up to 90) element F1 and more than 70 damage F1.
What would have to change, also in the architecture (a CNN before DINO? an attention layer after it?). This is a
diagnosis from existing files; nothing was trained and no GPU was used.

`p9_diagnose.py` reads the study's per-photo test predictions (11 networks), the label table, the phase 8 results and
the 448 px comparison, and writes `diagnosis.json` and `tried_chart.html` (`09_diagnosis/`).

- **Everything tried lands in the same place** (element / damage macro F1, mean of the five test folds, same
  1,704 real test photos): today's model (DINOv3-S, 224 px) 70.2 / 57.8; best of the 10 other networks
  70.7 / 58.7; best CNN-type network (ConvNeXt-T) 68.4 / 56.1; a vote of the 4 best networks 71.3 / 58.8
  (all 11: 70.6 / 59.8); 448 px 71.2 / 57.6; synthetic images only 69.4 / 53.1; real + synthetic
  72.4 / 58.8. Nothing moved the score by more than about 2 points. The targets are 85 and 70.
- **The networks agree with each other against the label.** The 4 best give one and the same element answer on
  64.7% of the photos, and on 196 photos (11.5% of all) that shared answer is not the label; damage: 49.7%,
  253 photos (14.8%). When all four are wrong they give the same wrong answer in 74.0% (element) and
  76.2% (damage) of the cases. No network of the 11 is right on 130 photos (element) and 138 (damage).
  If every one of those shared answers were right and the label wrong (an upper bound, not a finding), today's model
  would measure 81.9% accuracy on the element (now 70.4%) and 73.4% on the damage level (now 58.5%).
- **One person stands behind a label.** Review count in the label table: once for 1,588 of the 1,704 photos, twice
  for 8, none recorded for the 108 team photos. (From the audit of 18 Dec: of 30 photos that were in the set more
  than once, 18 carried different labels on their copies.)
- **Which answers get mixed up.** Element mistakes by pair: Beam/Slab 26%, Slab/Wall 22%, Column/Wall 16%, Beam/Column 15%, Beam/Wall 15%, Column/Slab 6%.
  Damage: exact 58.5%, one level off 36.2%, two levels off 5.3%; Medium recall 43.5%
  (Low 64.4%, High 67.6%). Read as two classes, the same answers give: High against the rest accuracy
  79.2%, macro F1 76.5; Low against the rest 73.9%, 71.2.
- **No single source is to blame.** 26 sources; in the 12 sources with 50 photos or more, element accuracy runs
  from 63.0% to 85.2% and damage accuracy from 50.0% to 61.7%.
- **Outside reference** (PEER Report 2019/07, Gao and Mosalam, "PEER Hub ImageNet (Φ-Net)", read on 20 Dec 2026): the
  same two questions on 5,334 images (component type: beam, column, wall, others) and 4,636 images (damage level:
  none, minor, moderate, heavy), every image labelled by majority vote of at least three people. Best test accuracy in
  the report: component type 77.0% (VGG-19), damage level 74.5% (ResNet-50); best of the 2018 challenge teams: 76.29%
  and 79.94% (means 71.61% and 66.23%). These are accuracies on unequal classes with networks of 2018, and their damage
  scale has an "undamaged" class, so they are a rough yardstick only.
- **Proposed next steps (nothing started):** (1) an agreement test: two engineers label the same few
  hundred photos without seeing any label; (2) if agreement is low, written rules and three votes per photo, then
  retrain and retest in the same folds; (3) one GPU run of model-side changes in the same folds: a larger DINOv3
  (ViT-B, which needs the under-30M limit lifted), the damage level as an ordered scale, an attention-pooling head,
  test-time augmentation, and a learning curve (25/50/75/100% of the training photos) to see whether more photos help.

## 21 Dec 2026: phase 10, the push for 85 / 70

**Target:** element macro F1 at least 85 (90 as a stretch) and damage macro F1 at least 70 on the real-photo five-fold test,
with no new photos and no label changes.

**Plan and rules, fixed at 00:05 before any phase 10 number exists:**
- **Test unchanged:** the 1,704 study photos, five folds, rotation r = test fold r, validation fold r+1, training the
  other three; metrics from `common.scores`, mean ± SD over the five test folds.
- **Search steered by validation only.** Training scripts compute validation scores only; test probabilities are
  saved but not scored. Test numbers are read at three checkpoints at most (after the screening, after the main
  fine-tuning round, at the end), and before each the arms being read and their validation basis are written here.
- **Final claim = strict reading:** in each rotation the arm (backbone, recipe, ensemble, offsets) is chosen on that
  rotation's own validation fold, then its test fold is predicted. Also the main reading (one arm chosen by the mean
  validation score over the five rotations) and the gap between the two.
- **Training data allowed:** the study photos of the three training folds; the synthetic images of those folds; the
  604 reserve photos only if no photo of their scene group is in the validation or test fold of that rotation
  (asserted in code). Reserve photos never enter validation or test.
- **At most 3 networks** in a final system. Parameter count and L4 speed reported for every result; a large winner is
  also distilled into a student of 30M parameters or less inside each rotation.
- A validation jump of more than about 6 points over the last best is treated as a leak until shown otherwise.
- **Order of work:** (0) setup, reproduction of the study's DINOv3-S run, ceiling estimate from existing files;
  (1) frozen screening of large backbones with linear probes (validation only); (2) fine-tuning of the best 2-3
  families; (3) reserve and synthetic data; (4) noisy-label methods; (5) decisions (class offsets, flip TTA, ensemble
  of at most 3, distillation). The team's two architecture ideas are each tested as their own arm: an attention-pooling head over
  the patch tokens ("attention after DINO") and a zero-initialised residual CNN stem in front of the patch embedding
  ("CNN before DINO").
- 00:06 One NVIDIA L4 (23 GB). Same library versions as phases 7-8 (torch 2.14.1+cu130, timm 1.0.32, torchvision
  0.29.1+cu130); scikit-learn 1.6.1. All checksums OK (2,373 real photos, 4,008 synthetic images).
- 00:14 Frozen features started (`p10_features.py`): 22 large backbones (list in the screening table below), each
  photo squashed (the study's preprocessing) and letterboxed (whole photo kept with its shape, grey padding), as is and
  mirrored; pooled feature and mean of the patch tokens.
- 00:25 and 01:10 **Reproduction check.** `p10_train.py` with every option at its default against phase 7's
  `real__lr3e-05__r0`: run alone on the GPU it is **identical** (same training loss in all 15 epochs, largest
  difference of any saved probability 0). The first try, which shared the GPU with two feature processes, had the same
  training losses to four decimals but probabilities up to 0.026 apart (validation F1 within 0.4 points per epoch, same
  chosen epoch): runs that share the GPU are not bit-repeatable. Phase 10 runs will share the GPU, so differences of
  that size between repeats are noise.
- 00:30 Probes (`p10_probe.py`): logistic regression per head, C from 0.003 to 3 chosen on the validation fold, each
  training photo as is and mirrored, validation scored on the mean of both views.
- 00:40 **Ceiling estimate** (`p10_ceiling.py`, `10_push/ceiling.json`): (A) the 30 photos that were in the
  set more than once carry independent labellings; two labels of the same photo agree on the element in 61% of the
  pairs (54 pairs) and on the damage level in 70%. With wrong labels spread evenly over the other classes this means
  one labelling is right about 77% of the time for the element (95% interval 64 to 87) and 83% for the damage level
  (67 to 92): what a model that is always right would score. (B) Confident learning on out-of-fold probabilities (the
  phase 7 real-only and phase 8 mixed models, averaged): about 19% of element labels look wrong, ceiling element macro
  F1 about 81; its damage figure (62) is not trustworthy because the models are too weak at damage for this method.
  (C) Phase 9's upper bound: 82% element and 73% damage accuracy. So an element macro F1 of 85 lies at or above every
  estimate of what these labels allow; damage 70 may lie inside it.
- 01:25 **Stage 1 results: frozen screening, validation only** (mean validation macro F1 over the five rotations,
  element / damage; C chosen on the same fold, so a little optimistic for every row alike). Yardsticks on the same
  footing: frozen DINOv3-S 67.6 / 55.1; the study's fine-tuned DINOv3-S (phase 7 runs, LR and epoch chosen on
  validation) 71.5 / 58.0; real + synthetic (phase 8) 73.4 / 59.8.

  | backbone (timm) | parameters | best variant | element | damage |
  |---|---|---|---|---|
  | C-RADIOv4-SO400M (`vit_so400m_patch16_radio_v4.c_radio`) | 413M | squashed, pooled | 72.4 | 60.0 |
  | C-RADIOv4-H (`vit_huge_patch16_radio_v4.c_radio`) | 631M | letterboxed, pooled | 71.9 | 60.4 |
  | C-RADIOv3-L | 303M | letterboxed, pooled + mean | 71.1 | 59.3 |
  | PE-core-L/14 | 316M | letterboxed, pooled | 71.5 | 57.7 |
  | CLIP DFN5B ViT-H/14 | 631M | squashed, pooled | 70.9 | 58.2 |
  | SigLIP2 So400m/14 | 428M | letterboxed, pooled + mean | 70.1 | 58.7 |
  | EVA02-L CLIP | 303M | letterboxed, pooled | 70.2 | 57.1 |
  | DINOv3 ViT-H+/16 | 841M | letterboxed, pooled | 70.2 | 56.9 |
  | SigLIP2 giant-opt | 1.16B | squashed, pooled | 70.2 | 56.8 |
  | DINOv3 ViT-L/16 | 303M | squashed, pooled | 70.1 | 56.2 |
  | DINOv3 ViT-B/16 | 86M | letterboxed, pooled | 69.6 | 56.7 |
  | AIMv2-1B / -L / -H | 1.23B / 309M / 681M | pooled | 69.2 / 67.2 / 67.4 | 57.1 / 58.9 / 56.1 |
  | DINOv3 ViT-7B/16 (squashed only) | 6.7B | pooled | 69.1 | 56.9 |
  | CLIP ViT-L/14-336 (OpenAI) | 304M | squashed, pooled + mean | 68.5 | 56.4 |
  | DINOv3 ConvNeXt-L / -B | 196M / 88M | letterboxed | 68.5 / 67.1 | 56.3 / 54.9 |
  | PE-core-G, PE-spatial-L/G | 1.9B / 0.3B / 1.9B | | 64 / 66 / 63 | 55-56 |

  All 160 probe rows: `10_push/probes/`. Squashed against letterboxed: no consistent difference. Feature
  concatenations: RADIOv4-SO400M + RADIOv4-H 72.6 / 60.6; + DFN5B + PE-core-L 72.8 / 56.3: nothing gained.
  Reserve photos added to the probes' training: DINOv3-S 67.4 / 57.3, RADIOv4-SO400M 71.3 / 61.2 (damage up 1 to 2,
  element mixed; the reserve is mostly Wall and Column).
  The speeds in the feature files were measured while two processes shared the GPU and are not used.
- 01:28 **Stage 2 started: full fine-tuning of C-RADIOv4-SO400M** (arm `r4so_ft`): two linear heads on its pooled
  feature, 224 px squashed, layer-wise LR decay 0.8, drop-path 0.1, gradient checkpointing, otherwise the study's
  recipe. Rotation 0 at LR 2e-5 and 6e-5: best validation score 69.6 and 67.6 (6e-5 overfits from epoch 8). The study
  model scores 62.3 on that fold, more than 6 points less, so it was checked as a possible leak: the frozen RADIO probe
  already scores 66.4 on the same fold (frozen DINOv3-S 60.7), so fine-tuning adds +3.2, about what it added to
  DINOv3-S (+1.6). The gain comes from the backbone. (RADIO's teachers were pretrained on web images, as DINOv3 was;
  they never saw our labels.) LR 6e-5 dropped on that validation evidence; rotations 1-4 at 2e-5 only, about 26
  minutes a run with two side by side.
- 02:45 **`r4so_ft` done** (5 runs, none failed, ~26 minutes each with two side by side). Validation, LR 2e-5,
  epoch and view chosen per rotation on validation: **element 76.4, damage 63.5, score 69.9** (per rotation 69.6,
  70.8, 69.5, 70.2, 69.4); the study's DINOv3-S on the same footing 71.5 / 58.0 / 64.8. The LR 6e-5 run of rotation
  0 is kept aside (not part of the arm, so every rotation has the same choices). Validation peaks at epochs 4-7, so
  later RADIO arms use 10 epochs. Ensembles (at most three) of `r4so_ft` with frozen probes or the phase 8 model:
  element up to 76.9 but damage down; none above the single model on the validation score.
- 02:48 **C-RADIOv4 licence** (official model card on Hugging Face, NVIDIA Open Model License of 14 June 2024, read in
  full): models "commercially useable", derived models may be made and distributed, NVIDIA claims no ownership of
  outputs; unlawful uses banned (illegal surveillance, illegal biometric processing, harassment, deception); the
  licence ends for anyone who sues claiming the model infringes copyright or patents; whoever distributes it must pass
  on the licence and a NOTICE file ("Licensed by NVIDIA Corporation under the NVIDIA Open Model License"); US export
  rules apply. No research-only or field restriction. Trained by NVIDIA by distillation from SigLIP2-g, DINOv3-7B and
  SAM3 on NVIDIA's image-text data.
- 03:08 RADIO frozen at 448 px (native 512): squashed 73.0 / 59.8 (224 px: 72.2 / 59.9), letterboxed 72.1 / 58.7;
  both summary tokens 73.4 / 59.0. +0.8 element for four times the compute: fine-tuning stays at 224 px.
- 03:28 **The team's two architecture ideas, measured on DINOv3-S** (same script and seeds as the study model, both LRs, five
  rotations; validation): attention-pooling head over all output tokens, concatenated with the CLS feature (arm
  `s_attn`): element 72.5, damage 56.7, score 64.6; CNN branch (four stride-2 conv layers, zero-initialised 1x1
  projection added to the patch embeddings, arm `s_cnn`): 69.6 / 59.7 / 64.6; the study model: 71.5 / 58.0 / 64.8.
  Each moves one head up and the other down; neither changes the score. Read on test at checkpoint 1.
- 03:41 Two more RADIO arms: `r4so_res` (+ reserve photos allowed in that rotation, class-balanced sampling, 10 epochs)
  and `r4so_syn` (+ 100 synthetic images per class from the training folds, 10 epochs).
- 05:08 `r4so_res` done: validation 77.1 / 63.3, score 70.2 (`r4so_ft` 69.9); within noise. Teacher soft labels for
  distillation made from it (`p10_soft.py`: epoch per rotation chosen on that rotation's validation fold, 10/5/6/8/8,
  probabilities on its own training photos only). Student `s_kd` (DINOv3-S, 21.6M, distill weight 0.5, + reserve,
  balanced sampling) started. 05:12 a second strong family queued as an ensemble
  partner: PE-core-L/14 fine-tuned (`pecl_ft`, same recipe as `r4so_res` without reserve, 10 epochs).
- 05:20 **Independent leak review** (a separate agent given the code and the rules, not the results). **No data leak**:
  in all 42 saved run files the training, validation and test ids equal an independent recomputation from
  `split.csv`; reserve eligibility 223 / 381 as expected; synthetic references all in the image's own fold; teacher
  soft labels hold only the teacher's training photos; replacing every saved test array by random numbers leaves every
  choice of `p10_select.py` byte-identical. Two protocol points, both accepted:
  (1) the **main reading** picks one arm by the mean validation score over all rotations, and rotation r-1's
  validation fold is rotation r's test fold, so the main reading's choice partly sees test labels. As in earlier
  phases it is reported, but labelled so; **the claim is the strict reading only.**
  (2) **Dropping LR 6e-5** was decided on rotation 0's validation fold = fold 1 = rotation 1's test fold. Repair: LR
  6e-5 is also run in rotation 1 for `r4so_ft`, `r4so_res` and `r4so_syn` (and the rotation 0 run at 6e-5 goes back
  into `r4so_ft`), so rotation 1 chooses its LR on its own validation fold (fold 2). Not repairable within budget and
  therefore disclosed: the 10-epoch length of the later RADIO arms was set after seeing the `r4so_ft` validation curves
  of all five rotations (best epochs 14, 5, 4, 5, 7), a design choice informed by folds that are test folds of other
  rotations. Its effect can only be small (it shortens a schedule whose validation peak is chosen anyway).
  Minor points noted: validation scores of ensembles, offsets and the distilled student are somewhat optimistic
  (chosen and scored on the same fold); test checkpoints are kept to the planned few.
- 06:53 `r4so_syn` done (+ 100 synthetic images per class, 10 epochs): validation 77.6 / 62.0, score 69.8.
  Ensembles of the RADIO arms (validation; each member keeps its own per-rotation choice): all three 77.6 / 63.4,
  score 70.5; `r4so_res` + `r4so_syn` 78.0 / 62.9 / 70.4. Second student `s_kd2` (distilled from `r4so_syn`, with
  its synthetic images) started. DINOv3-S arms on validation (study model 71.5 / 58.0 / 64.8): `s_kd` (distilled from
  `r4so_res`) 73.0 / 60.3 / 66.6; `s_gce` (generalised cross-entropy) 71.5 / 60.0 / 65.8; `s_res` (+ reserve,
  balanced) 71.4 / 58.3 / 64.9; `s_ord` (soft ordinal damage labels) 70.6 / 58.4 / 64.5; `s_attn` 72.5 / 56.7 /
  64.6; `s_cnn` 69.6 / 59.7 / 64.6.
- 07:05 **Class offsets** (per-class additions to the log-probabilities tuned for macro F1): scored on the fold they
  were tuned on they add about +1.5 to every system's validation score, which would bias the strict pick towards
  them. Their validation score is now cross-fitted (tuned on one half of the validation fold, split by scene group,
  scored on the other half and the reverse; the offsets applied to the test fold are tuned on the whole fold). Honest
  verdict: offsets **lower** the score by about 1.4 for every RADIO system (they overfit 330 photos). They stay in the
  candidate set; the strict pick decides on validation.
- 08:27 Last repair run (`r4so_syn` LR 6e-5, rotation 1) done; validation tables unchanged in order (best system
  `r4so_res` + `r4so_syn` + `pecl_ft` 78.0 / 64.1, score 71.05). `s_joint` (one joint 12-class head) 71.7 / 57.3 /
  64.5. **Final models started**, trained on all 1,704 study photos with the recipe of each arm
  and the stop epoch / LR / view of the best mean validation curve (all plain view, LR 2e-5): `r4so_res` (epoch 10),
  `r4so_syn` (epoch 9, 167 synthetic images per class = the runs' ratio of synthetic to real), `pecl_ft` (epoch 10),
  then the student `s_kd2` (LR 1e-4, epoch 12) distilled from the final `r4so_syn`.
- 08:35 **Test checkpoint 1 of 3, written before reading.** What is read, all at once, from the saved run files
  (choices per rotation on validation only, as in every table above):
  pool A, big networks (the final claim): arms `r4so_ft`, `r4so_res`, `r4so_syn`, `pecl_ft`, every ensemble of up to
  3 of them, each with and without class offsets (28 systems); strict reading = per rotation the system with the best
  validation score; main reading = the system with the best mean validation score (labelled as partly seeing test
  labels).
  pool B, single networks of at most 30M parameters (DINOv3-S): `real` (study model), `mix` (phase 8), `s_kd`,
  `s_kd2`, `s_gce`, `s_res`, `s_ord`, `s_attn`, `s_cnn`, `s_joint`, each with and without offsets (20 systems);
  strict and main as above.
  Plus every system's own test reading (for the table of all arms and the team's two architecture ideas against `real`) and
  per-photo predictions for paired bootstrap comparisons by scene group. Frozen probes are not read (validation only).
  Checkpoints 2 and 3 stay unused unless something new is trained.
- 08:36 **Checkpoint 1 read** (test, mean ± SD over the five test folds; F1 = macro F1). Saved in
  `10_push/checkpoints.jsonl`, `cp1_poolA.json`, `cp1_poolB.json`, per-photo predictions `cp1_pool*_pred.csv`.
  **Pool A, strict reading (the claim): element 76.9 ± 2.0, damage 63.3 ± 2.3, both labels right 48.8 ± 2.4%,
  High recall 66.6 ± 10.0.** Picks per rotation: the 3-network ensemble `r4so_res + r4so_syn + pecl_ft` (r0, r1 with
  offsets), `r4so_ft + r4so_syn + pecl_ft` (r2, r3 with offsets), `r4so_res + pecl_ft` with offsets (r4). Main
  reading (`r4so_res + r4so_syn + pecl_ft` everywhere): 77.2 ± 1.1 / 63.2 ± 2.5, both 48.5%, High recall 67.9.
  Gap main − strict: +0.3 element, −0.1 damage. Per class (strict): Wall 73.3, Beam 75.2, Slab 77.0, Column 82.0;
  Low 67.3, Medium 52.1, High 70.4.
  **Pool B (≤ 30M), strict: 72.2 ± 2.9 / 59.7 ± 1.8, both 43.3%**; picks `s_kd2` ×3, `mix`, `s_kd`. Main (`s_kd2`):
  72.9 ± 2.1 / 60.0 ± 2.0, both 44.0%, High recall 66.5.
  (Added 26 Dec, from the same saved files: `s_kd2` was picked by its mean validation score over all rotations, which
  partly sees test labels. The strict small-model reading is 72.2 ± 2.9 / 59.7 ± 1.8. The unrounded SD of the damage
  score of `s_kd2` is 2.05, so other texts write 60.0 ± 2.1.)
  Single big networks (test): `r4so_res` 76.9 / 60.6, `pecl_ft` 76.7 / 60.8, `r4so_syn` 74.9 / 61.2, `r4so_ft`
  74.8 / 60.5. Study model `real` 70.0 / 57.6 (the study's 70.2 / 57.8, same runs, choice rule of this phase).
  The two architecture ideas (test): `s_attn` (attention after DINO) 71.0 / 57.7, `s_cnn` (CNN before DINO) 70.5 / 56.9.
  Other DINOv3-S arms: `s_kd` 70.9 / 58.1, `s_gce` 71.4 / 57.6, `s_res` 69.4 / 57.0, `s_ord` 70.8 / 54.9 (High recall
  50.9), `s_joint` 69.6 / 56.4. Offsets never helped on test either.
  **Paired bootstrap by scene group** (2,000 resamples of the 1,266 scene groups, pooled test predictions; difference in macro
  F1 points, 95% interval), `p10_boot.py`, `10_push/cp1_bootstrap.json`: strict pool A − `real` +6.8 [+5.0, +8.8]
  element, +5.3 [+2.9, +7.7] damage; ensemble − its best single member `r4so_res` +0.2 [−1.1, +1.5] element, +2.4
  [+0.8, +3.9] damage (the ensemble's gain is in damage); ensemble − phase 8 `mix` +4.9 / +4.1. `s_kd2` − `real` +2.7
  [+0.9, +4.6] element, +2.0 [−0.2, +4.2] damage. The two architecture ideas − `real`: `s_attn` +0.9 [−1.0, +2.8] / −0.2 [−2.5,
  +2.1]; `s_cnn` +0.5 [−1.1, +2.0] / −1.1 [−2.9, +0.8]: **neither is a real gain**.
  **Verdict on the goals: not reached.** Element 76.9 against 85 (the label ceiling estimates are 77–82), damage 63.3
  against 70. Both labels right went from 42.2% (study) to 48.8%.
  (Added 26 Dec, from `cp1_bootstrap.json`: the strict small-model reading − `real` is +2.0 [−0.0, +4.1] element and +1.6
  [−0.5, +4.0] damage: not a clear gain.)
- 08:46 **Ceiling estimate redone** with the out-of-fold probabilities of the best system (`p10_ceiling2.py`,
  `10_push/ceiling2.json`; each photo predicted by the ensemble of the rotation in which it was a test photo; analysis
  only, nothing chosen on it). Confident learning now estimates 12.7% wrong element labels and a perfect-model element
  macro F1 of **87.3** (first estimate, with the weaker study models: 19.1% and 81.0). A weaker model's own mistakes are
  counted as label noise, so the new figure is the better one, but it still misses noise the networks learnt from the
  labels. Damage: 35.8% estimated wrong labels, ceiling 65.0; this figure is not trustworthy, because the model's own
  score (63.3) is almost as high: confident learning cannot separate noise from model error when the model barely
  beats the noise. **Revised reading of the element target:** the estimates now run from 77 (copies, 95% interval 64
  to 87) through 82 (phase 9 upper bound, accuracy) to 87 (confident learning with the best model). 85 is inside that
  range, at its top end; it is not shown to be impossible, but no method in this phase came within 8 points of it.
- 09:29 **Final models done**, every check passed (loss finite and falling; saved file reloaded through `predict.py`
  agrees with the in-memory network on 98.7-99.2% of training photos, float32 plain view against bfloat16 with mirror
  averaging; `predict.py` on 24 original files 24 of 24):
  `r4so_res` (study + reserve, epoch 10, 1,989 s), `r4so_syn` (study + 2,004 synthetic, epoch 9, 1,365 s), `pecl`
  (study, epoch 10, 1,836 s), student `s_kd2` (study + synthetic, taught by the final `r4so_syn`, epoch 12, 247 s).
  Ensemble folder built by `p10_ens_check.py`: `predict_ensemble.py` equals the mean of the three members run alone
  (largest difference 8e-8, 24 of 24). Reserve accuracy element / damage / both (models that never saw the reserve):
  `r4so_syn` 73.0 / 64.7 / 47.8%, `pecl` 70.5 / 63.7 / 45.0%, student 69.5 / 63.1 / 44.0%; the study model 75.0 / 57.5
  / 43.2%: on this unbalanced, mostly Wall and Column set the gain is in damage, not element.
  **Speed on an idle L4** (`p10_speed.py`, batch 64, bfloat16): RADIO members 183 and 179 photos/s, PE-core-L 128,
  the 3-network system 51 (peak 4.9 GB), the student 1,275 (0.33 GB).
  (Added 26 Dec: the `r4so_res` member was trained on the reserve photos, so neither it nor the whole ensemble can be
  checked on them. The final small models were not trained on them.)
- Phase 10 used 26.1 compute units.
  Licences checked for the final backbones: C-RADIOv4 NVIDIA Open Model License (above); PE-core-L Apache 2.0
  (official model cards of `facebook/PE-Core-L14-336` and the timm copy, `LICENSE.PE` of `perception_models`); the
  student keeps the DINOv3 License. Model cards carry them; the ensemble folder has both licence texts and a NOTICE.

## 21 Dec 2026 (later): phase 11, one photo can show several cracked elements (no GPU)

- 10:00 **Idea:** a crack can run over several elements (wall into beam, slab into beam), so a photo can show
  several cracked elements while its label names one; a first choice that differs from the label is then not always
  wrong. Questions: threshold suggestions (several elements per photo, no fixed maximum), damage per element if
  possible, the top-2 accuracy of the small model, and a way to evaluate this without new labels.
- 10:12 **Top-2 and threshold reading** (`p11_multi.py`, `11_multi_element/p11.json`): the saved test
  probabilities of phase 10 with the same LR / epoch / view per rotation as checkpoint 1; the only new choice is the
  threshold, made on validation. Small model `s_kd2` (DINOv3-S, 22M): element top-1 72.9 ± 2.0 (macro F1 72.9, as at
  checkpoint 1), **top-2 90.6 ± 2.2** (guessing: 50). Pooled: first choice = label 1,241, second choice 301, neither
  162 of 1,704. Per class top-1 / top-2: Wall 67.6 / 89.3, Beam 71.0 / 91.1, Slab 70.3 / 89.5, Column 82.6 / 92.5.
  Second-choice pairs: Beam/Slab 77, Slab/Wall 76, Beam/Wall 59, Column/Wall 49, Beam/Column 32, Column/Slab 8.
  Damage exact 59.9 ± 2.0, within one level 96.3 (guessing 77.8), top-2 90.0 (guessing 66.7): weak measures with 3
  ordered levels. Study model `real`: top-1 70.2, top-2 90.0, damage within one level 94.1.
  Threshold lists (every element with p ≥ t, the first choice always): t 0.30 → label in the list 79.1%, 1.18 elements
  per photo; 0.20 → 86.3%, 1.44; 0.10 → 92.8%, 1.93; 0.05 → 96.2%, 2.57. One threshold per rotation chosen on its
  validation fold for ≥ 90% coverage (0.12 to 0.155) → test coverage 90.6 ± 2.9, 1.7 elements on average, 51.5% of
  photos get more than one.
  Fix during the check: the default `np.argsort` order on float16 ties moved one photo's first choice; a stable sort
  gives the checkpoint's numbers exactly (per-photo first choices agree 1,704 of 1,704 with `cp1_poolB_pred.csv`).
- 10:17 **Random gallery** (`p11_gallery.py`, `11_multi_element/gallery.html`): 12 of the 463 disagreements, drawn
  with a fixed seed (no hand picking); in 5 the label is the second choice. A look by eye (not by an engineer): in
  about 9 of the 12 the model's first choice is visible and looks damaged; 2 or 3 cannot be called.
- **Copies check** (audit files): in 13 of the 30 photos that were uploaded more than once, the separately labelled
  copies carry different elements: Column/Wall 5, Beam/Slab 4, Beam/Column 2, Column/Slab 1, Beam/Slab/Wall 1. The
  labellers split on the same kinds of pairs as the model.
- **What it shows:** the label is among the model's two highest choices for 9 photos in 10, and the validation-chosen
  threshold keeps it in the list 9 times in 10 with 1.7 elements on average. It does not show that the first choice is
  also cracked in the photo: beam, slab and wall also look alike. Damage per element can be neither learnt nor measured
  with one damage label per photo.
- **Proposed check by the team (yes / no answers, no labelling):** 200 of the 463 disagreements ("Is there a crack on
  a [first choice]?"), 60 extra threshold suggestions, 40 photos asked about their own labelled element (should be
  yes), 40 about the element the model ranks last (should mostly be no); shuffled, label and model ranking hidden; a
  second engineer answers 60 of them. It gives a verified first-choice accuracy (label match or confirmed, about
  ± 1.5 points), the precision of the extra suggestions, a yes-bias check and the agreement between two engineers. Not done yet.
