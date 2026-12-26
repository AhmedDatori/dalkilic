# Phase 10: the push for 85 / 70 (21 Dec 2026)

**The project's target:** on the five-fold test over the 1,704 real study photos, element macro F1 ≥ 85 (stretch 90) and
damage macro F1 ≥ 70, with no new photos and no label changes. Starting point (study model, DINOv3-S): 70.2 ± 1.8 and
57.8 ± 2.7. Both labels right: 42.2%.

## Result in one paragraph

**The target was not reached.** The best honest system scores **element 76.9 ± 2.0 and damage 63.3 ± 2.3**, with
both labels right on **48.8%** of photos. That is the strict reading: in each round, the system was chosen on that
round's own validation fold: an average of three large fine-tuned networks in four rounds and of two in the fifth. The final
system averages three: C-RADIOv4-SO400M trained with the reserve photos, C-RADIOv4-SO400M trained with synthetic images, and
PE-core-L. Against the study model that is
**+6.8 element [+5.0, +8.8]** and **+5.3 damage [+2.9, +7.7]** (paired bootstrap over the 1,266 scene groups, 95%
range). The gain comes from the larger backbones. Ensembling adds damage (+2.4 over the best single network) but no
element. For the robots, the best small model (DINOv3-S 22M, distilled from RADIO) scores 72.9 / 60.0, which is
+2.7 element over the study model. That small model was picked by its mean validation score over all rounds, which partly
sees test labels; the strict small-model reading is 72.2 / 59.7, i.e. +2.0 element [−0.0, +4.1] over the study model, which is
not a clear gain. Neither of the team's two architecture ideas changes the score measurably.
The labels themselves limit what is possible: the element-ceiling estimates run from 77 to 87, so 85 sits at the top
end of what these labels allow.

## The test reading (checkpoint 1 of 3, the only one used)

Read once. Before reading, the arms to be read were written in the log. Test numbers are mean ± SD over the
five test folds; F1 is macro F1.

| reading | system | element F1 | damage F1 | both right | High recall |
|---|---|---|---|---|---|
| **strict (the claim)** | per round, best validation system among the large networks, their ensembles and offsets | **76.9 ± 2.0** | **63.3 ± 2.3** | **48.8 ± 2.4%** | 66.6 ± 10.0% |
| main (partly sees test labels, see below) | `r4so_res + r4so_syn + pecl_ft` | 77.2 ± 1.1 | 63.2 ± 2.5 | 48.5 ± 2.1% | 67.9 ± 4.0% |
| strict, small models only (≤ 30M) | per round, best validation DINOv3-S arm | 72.2 ± 2.9 | 59.7 ± 1.8 | 43.3 ± 2.7% | 64.5 ± 3.3% |
| main, small models only (partly sees test labels) | `s_kd2` (distilled) | 72.9 ± 2.1 | 60.0 ± 2.1 | 44.0 ± 2.0% | 66.5 ± 3.5% |
| study model (same runs, this phase's choice rule) | `real` | 70.0 ± 2.1 | 57.6 ± 2.8 | 41.9% | 68.5% |

Gap main − strict: +0.3 element, −0.1 damage.
Strict picks per round: the 3-network ensemble (rounds 0 and 1, round 1 with offsets),
`r4so_ft + r4so_syn + pecl_ft` (rounds 2 and 3, round 3 with offsets), and `r4so_res + pecl_ft` with offsets
(round 4).

F1 per class, strict reading:

| class | F1 |
|---|---|
| Wall | 73.3 |
| Beam | 75.2 |
| Slab | 77.0 |
| Column | 82.0 |
| Low | 67.3 |
| Medium | 52.1 |
| High | 70.4 |

Medium damage is still the weak class.

## Every arm tried

Numbers are element / damage macro F1. "Val" is the mean validation score over five rounds; "test" is checkpoint 1.
Each arm's LR, epoch and view were chosen per round on validation.

**Large networks, fine-tuned** (224 px, layer-wise LR decay 0.8, drop-path 0.1, LR 2e-5; parameters; L4 photos/s
measured on a shared GPU):

| arm | what | params | val | test |
|---|---|---|---|---|
| `r4so_ft` | C-RADIOv4-SO400M, study recipe, 15 epochs | 413M | 76.4 / 63.5 | 74.8 / 60.5 |
| `r4so_res` | + reserve photos allowed in that round, class-balanced sampling, 10 epochs | 413M | 77.1 / 63.3 | 76.9 / 60.6 |
| `r4so_syn` | + 100 synthetic images per class from the training folds, 10 epochs | 413M | 77.6 / 62.0 | 74.9 / 61.2 |
| `pecl_ft` | PE-core-L/14, 10 epochs | 316M | 77.6 / 62.0 | 76.7 / 60.8 |
| ensemble | `r4so_res + r4so_syn + pecl_ft` | 1.14B | 78.0 / 64.1 | 77.2 / 63.2 |
| ensemble | `r4so_ft + r4so_syn + pecl_ft` | 1.14B | 78.0 / 63.8 | 77.0 / 62.9 |
| ensemble | the three RADIO arms | 1.24B | 77.6 / 63.4 | 77.3 / 62.6 |
| ensemble | `r4so_res + pecl_ft` | 729M | 77.6 / 62.7 | 77.5 / 63.3 |

The other 2- and 3-network ensembles, and every system with class offsets: `10_push/cp1_poolA.json`. Offsets never
helped. On an honest, cross-fitted validation score they cost about 1.4 points; on test they were neutral to negative.

**Small networks** (DINOv3-S 22M, the study's recipe unless noted):

| arm | what | val | test |
|---|---|---|---|
| `real` | study model (phase 7 runs) | 71.5 / 58.0 | 70.0 / 57.6 |
| `mix` | phase 8, real + synthetic | 73.4 / 59.8 | 72.4 / 58.8 |
| `s_kd2` | distilled from `r4so_syn` (+ its synthetic images) | 73.1 / 62.0 | **72.9 / 60.0** |
| `s_kd` | distilled from `r4so_res` (+ reserve, balanced) | 73.0 / 60.3 | 70.9 / 58.1 |
| `s_gce` | generalised cross-entropy, a loss for noisy labels | 71.5 / 60.0 | 71.4 / 57.6 |
| `s_res` | + reserve, balanced | 71.4 / 58.3 | 69.4 / 57.0 |
| `s_ord` | soft ordinal damage labels | 70.6 / 58.4 | 70.8 / 54.9 |
| `s_joint` | one joint 12-class head | 71.7 / 57.3 | 69.6 / 56.4 |
| `s_attn` | **team's idea 1:** attention pooling over all tokens after DINO | 72.5 / 56.7 | 71.0 / 57.7 |
| `s_cnn` | **team's idea 2:** CNN branch before DINO's patch embedding | 69.6 / 59.7 | 70.5 / 56.9 |

**Frozen probes** (validation only, never read on test): 22 large backbones. The best were C-RADIOv4-SO400M
72.4 / 60.0, C-RADIOv4-H 71.9 / 60.4 and PE-core-L 71.5 / 57.7. RADIO at 448 px gave 73.0 / 59.8, only +0.8 element
for four times the compute. The full table is in the log; all 160 rows are in `10_push/probes/`.

## The team's two architecture questions

Tested on test, each compared with the study model, with paired bootstrap ranges over scene groups:

- **"Attention after DINO"** (`s_attn`): element +0.9 [−1.0, +2.8], damage −0.2 [−2.5, +2.1]. **No real difference.**
- **"CNN before DINO"** (`s_cnn`): element +0.5 [−1.1, +2.0], damage −1.1 [−2.9, +0.8]. **No real difference.**

What did help: a larger pretrained backbone (+6.6 to +6.9 element), ensembling two families (+2.4 damage), and, for
the small model, distillation from the large one (+2.7 element in the main reading, +2.0 [−0.0, +4.1] in the strict one).

## How high could any model go on these labels?

| estimate | element | damage |
|---|---|---|
| photos labelled twice (54 pairs agree 61% / 70%) | 77 (95%: 64–87) | 83 (67–92) |
| confident learning, study models | 81 | 62 (unreliable) |
| confident learning, this phase's best system | **87** | 65 (unreliable) |
| phase 9 upper bound (accuracy) | 82 | 73 |

Details: `ceiling.json`, `ceiling2.json`. The element goal of 85 sits at the top end of these estimates: it is not
shown to be impossible, but nothing in this phase came within 8 points of it. The damage estimates disagree too much
to call.

## Final models (trained on all 1,704 study photos, settings chosen on validation)

| model | Drive | params | L4 photos/s (idle, batch 64, bf16) | expected (strict / main test reading) |
|---|---|---|---|---|
| **3-network system** `r4so_res + r4so_syn + pecl` | `models/clean_cv_v1_ensemble3_final/` | 1.14B | 51 (peak 4.9 GB) | 76.9 / 63.3 (main 77.2 / 63.2) |
| small model for the robots, DINOv3-S distilled from the final RADIO + synthetic member | `models/clean_cv_v1_dinov3_vits_distilled_final/` | 21.6M | 1,275 | 72.9 / 60.0 (main; strict over small models 72.2 / 59.7) |

Each folder has the weights (`model.safetensors`, float32), `config.json`, `predict.py` (and `predict_ensemble.py`),
`MODEL_CARD.md` (licences included), checks and `SHA256SUMS`.

Checks after training:

- every loss was finite and fell;
- the saved files, reloaded through `predict.py`, agree with the in-memory networks on 98.7–99.2% of training photos
  (float32 plain view against bfloat16 with mirror averaging);
- `predict.py` on 24 original files: 24 of 24 for every model;
- `predict_ensemble.py` equals the members' mean to within 8e-8.

Reserve-photo accuracy (unbalanced, mostly Wall and Column; only models that never saw the reserve), element /
damage / both:

| model | element | damage | both |
|---|---|---|---|
| `r4so_syn` | 73.0% | 64.7% | 47.8% |
| `pecl` | 70.5% | 63.7% | 45.0% |
| small model | 69.5% | 63.1% | 44.0% |
| study model | 75.0% | 57.5% | 43.2% |

On these photos the gain is in damage. The small model's element accuracy is lower than the study model's (69.5% against
75.0%). 223 of the 604 reserve photos share a scene group with study photos. The third member of the large system,
`r4so_res`, was trained on the reserve photos, so neither it nor the whole system can be checked on them.

Licences:

- C-RADIOv4 members: NVIDIA Open Model License (commercial use allowed; pass on the licence and the NOTICE file);
- PE-core-L member: Apache 2.0;
- small model: DINOv3 License (not research-only; military and weapons uses banned).

## Cost

- One L4 machine for 9 h 34 min: **26.1 compute units**.

## Honesty notes

- **The claim is the strict reading only.** The main reading picks one system by the mean validation score over all
  rounds, and round r−1's validation fold is round r's test fold. So the main reading partly sees test labels. It is
  reported, but labelled so.
- **Design choices informed by folds that are test folds of other rounds** (disclosed, not repaired):
  - the 10-epoch length of the later RADIO arms, set after seeing the `r4so_ft` curves of all five rounds;
  - PE-core-L's LR 2e-5, carried over from the RADIO evidence.

  Both effects are small, because epoch and LR are still chosen per round on validation.
- **A repaired slip:** dropping LR 6e-5 had been decided on round 0's validation fold, which is round 1's test fold.
  Round 1 was rerun at 6e-5 for all three RADIO arms, so it now chooses its LR on its own validation fold.
- **Independent leak review** (a separate AI agent with the code and the rules): no data leak. Ids match an independent
  recomputation in all 42 run files. Replacing the test arrays with random numbers leaves every choice byte-identical.
- **Optimistic validation scores:** ensembles, offsets and the distilled students were chosen and scored on the same
  validation fold. This is why test is 1–2 points under validation for the ensembles.
- **Runs that share a GPU are not bit-repeatable.** Probabilities differ by up to 0.026 and F1 by up to 0.4 per epoch.
  Alone on the GPU, the code reproduces phase 7 exactly.

## Files here (`10_push/`; some only in the project's Drive folder)

| file | what |
|---|---|
| `runs/` | all run files (per-epoch probabilities, validation and test) |
| `probes/` | the 160 frozen-probe rows |
| `checkpoints.jsonl`, `cp1_poolA.json`, `cp1_poolB.json` | the checkpoint reading, with every system's own test numbers |
| `cp1_pool*_pred.csv` | per-photo test predictions |
| `cp1_bootstrap.json` | paired comparisons |
| `ceiling.json`, `ceiling2.json` | ceiling estimates |
| `chart.html`, `chart.png` | the chart (interactive page and a picture of it) |
| `final_logs/` | training logs of the final models and the idle-GPU speed test |
| `aux/` | teacher soft labels of the two distilled arms (`soft_res`, `soft_syn`) and the reproduction run of phase 7 |
| `summary.md` | this file |

Code: `vision/p10_*.py`.
