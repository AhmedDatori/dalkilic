# Dalkılıç: Earthquake Emergency Response Robots

**Capstone project (AIN4991/4992), Bahçeşehir University.** After an earthquake, three robots enter a damaged
building first, map it and photograph its walls, beams, slabs and columns. A crack model on the base station names the
cracked **structural element** and grades the visible **damage level**; engineers review the evidence and decide.
The robots are simulated. This repository holds the code and notebooks of the **final vision round** (18–21 Dec 2026),
which rebuilt the crack model on a cleaned set of real photos, and the code of the robot system.

* **Try the model in your browser:** <https://dalkilic-72-61-186-244.sslip.io> (the robot-sized model, on your own
  photo).
* **Everything else (paper, slides, models, data tables, full results):** [Google Drive folder](https://drive.google.com/drive/folders/1CV7aIsEPIaDFk_fnosudnagn1BVN9ZDX),
  listed in [docs/DRIVE_INDEX.md](docs/DRIVE_INDEX.md).
* **The paper:** a draft research paper on the vision model and a literature review are in `01_Reports/` of the Drive
  folder.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedDatori/dalkilic/blob/main/notebooks/00_try_the_model.ipynb)
&nbsp;Run the robot-sized model yourself (notebook 00, works on a CPU).

![Five-fold test scores of the final vision round](docs/figures/results_overview.png)

## Results

Five-fold test on the 1,704 study photos (each photo predicted by a model that never saw it nor its scene), macro F1
in points, mean ± SD over the five test folds. The figure above and notebook 05 recompute these numbers from the saved
per-photo answers.

| model | parameters | element F1 | damage F1 | both right | 604 reserve photos, accuracy element / damage | photos per second (L4) |
|---|---|---|---|---|---|---|
| study model: DINOv3 ViT-S, real photos | 21.6 M | 70.0 ± 2.1 | 57.6 ± 2.8 | 41.9% | 75.0% / 57.5% | |
| **robot-sized model:** DINOv3 ViT-S taught by C-RADIOv4 (`s_kd2`) | 21.6 M | **72.9 ± 2.1** ¹ | **60.0 ± 2.1** ¹ | 44.0% | 69.5% / 63.1% | 1,275 |
| small models, strict reading ¹ | ≤ 30 M | 72.2 ± 2.9 | 59.7 ± 1.8 | 43.3% | | |
| **best system:** ensemble of 2–3 large networks, strict reading (the final system has 3) | 1,141 M | **76.9 ± 2.0** | **63.3 ± 2.3** | 48.8% | (one member trained on the reserve) | 51 |
| the project's target | | 85 | 70 | | | |

¹ `s_kd2` was picked by its mean validation score over all five rotations. One rotation's validation fold is another
rotation's test fold, so this choice partly sees test labels. In the **strict reading** the small model is chosen
separately in each rotation, on that rotation's own validation fold: 72.2 ± 2.9 / 59.7 ± 1.8.

* **The targets were not reached.** The labels set a ceiling: the round's estimates for the element put it between 77
  and 87.
* **Robot-sized model against the study model:** +2.7 element F1 [+0.9, +4.5] and +2.0 damage [−0.2, +4.2] (paired
  bootstrap by scene group). In the strict reading the element gain is +2.0 [−0.0, +4.1], so it is not certain.
* **Its two highest choices** contain the labelled element for **90.6%** of the photos; the list chosen on validation
  keeps the label 9 times in 10 with 1.7 elements per photo (notebook 06).
* **Synthetic images** (AI-generated) alone match real photos on the element but not on the damage level. Mixed with
  real photos, they raise element F1 by +2.2 [+0.1, +4.4] in cross-validation (notebook 04).
* **On the 604 reserve photos the element result reverses.** Real + synthetic is 6.6 points *lower* in element accuracy
  than real photos alone [−9.7, −3.6] (75.0% to 68.4%) and 5.3 points higher in damage accuracy [+1.2, +9.7]. The
  robot-sized model, also trained with synthetic images, shows the same pattern: element 69.5% against 75.0% for the
  study model, damage 63.1% against 57.5%.
* **What the reserve is.** It was never used to choose a learning rate, an epoch, a backbone or a system, or to train the
  small final models. It was looked at once as supporting evidence, when 224 px was kept over 448 px, a decision that
  cross-validation (no measurable difference) and speed already supported. One member of the final large system was
  trained on it, and so were two trial variants of the small model (`s_res`, `s_kd`). 223 of its 604 photos share a
  scene group with study photos, and its classes are unequal, so it is a sanity check and not the headline.

## How it works

1. **Clean photo set** (phases 1–2). 2,373 real crack photos audited for copies, near-copies, rotated copies,
   non-photographs and AI-generated images: 65 set aside. 142 photos per class (4 elements × 3 damage levels) form the
   1,704-photo study set; the other 604 are the reserve. Similar photos and photos of the same building are kept in
   one of 1,266 scene groups, and the five folds split by group.
2. **Five-fold group cross-validation.** In rotation *r* the test fold is *r*, the validation fold *r* + 1, and the
   model trains on the other three. Learning rate and epoch are chosen per rotation on its validation fold; so is the
   system in the strict readings. The rules are fixed before the test is read. A difference is called clear only if
   its 95% bootstrap interval (resampling scene groups) excludes zero; in phases 6–8 four of the five folds also had
   to agree.
3. **Small backbones** (phases 3–6). Eleven networks under 30 M parameters, frozen and fine-tuned; DINOv3 ViT-S was
   chosen as the study model; 448 px did not beat 224 px.
4. **Synthetic images** (phases 7–8). 4,008 AI-generated images, made by OpenAI's image model through Codex. Each was
   generated from four study photos of the same class and fold, so they never leak across folds. How they were made and
   checked: [vision/notes/synthetic_method.md](vision/notes/synthetic_method.md).
5. **The push for 85 / 70** (phases 9–10). 22 large backbones screened with linear probes, the best fine-tuned,
   ensembles chosen per rotation on validation, and a large C-RADIOv4 model distilled into the robot-sized DINOv3
   ViT-S.
6. **Several elements per photo** (phase 11). The robot-sized model's answer read as a short list of elements.

**The damage levels** (working definitions of the round, also given to the image generator):

| level | what is visible |
|---|---|
| Low | Hairline cracks, usually under 1 mm, with no concrete loss. Includes shrinkage and plaster cracks. |
| Medium | Open cracks around 1–5 mm, local spalling, rust stains or a little exposed reinforcement. |
| High | Cracks over 5 mm, displacement, diagonal or X-shaped shear cracks, crushing or buckled reinforcement. |

Widths are judged by eye; the photos carry no scale. The labels do not all follow this table exactly: see
[docs/DATASET_LABEL_SPEC.md](docs/DATASET_LABEL_SPEC.md).

Every number the notebooks recompute is checked against the round's own log; each notebook ends with the list of its
checks.

## Notebooks

The notebooks are the main way in. Each recomputes its tables and charts from `results/` and compares them with the
log; training cells are shown but switched off (`RUN_TRAINING = False`) and say which GPU they need.

| notebook | what it shows | checks |
|---|---|---|
| [00_try_the_model](notebooks/00_try_the_model.ipynb) | load the robot-sized model and run it on your own photo (and on three reserve photos it never saw, if you have them) | — |
| [01_data_audit_and_folds](notebooks/01_data_audit_and_folds.ipynb) | phases 1–2: the photo audit, exclusions, the balanced study set and the group folds | 57 (1 differs) |
| [02_real_only_backbone_study](notebooks/02_real_only_backbone_study.ipynb) | phases 3–6: eleven small backbones, frozen and fine-tuned, the study model, 448 against 224 px | 125 (2 differ) |
| [03_synthetic_images](notebooks/03_synthetic_images.ipynb) | how the 4,008 synthetic images were made, their references and provenance | 20 |
| [04_synthetic_in_training](notebooks/04_synthetic_in_training.ipynb) | phases 7–8: three training sets (real, synthetic, both) on three tests | 602 (11 differ) |
| [05_push_for_85_70](notebooks/05_push_for_85_70.ipynb) | phases 9–10: the diagnosis, 22 large backbones, ensembles, distillation, the final models | 289 (4 differ) |
| [06_several_elements_per_photo](notebooks/06_several_elements_per_photo.ipynb) | phase 11: top-2 and threshold lists, a random look at the disagreements | 47 |

Where a recomputed number differs from the log, the notebook says so and why (most are a value the log rounded twice,
for example 68.945 written as 69.0); nothing was tuned to make them agree.

## How to run

* **On Colab:** open a notebook with its badge and run all cells. The setup cell gets the code from this repository.
  Notebooks 01–06 need nothing else.
* **Notebook 00** needs the model. If Google Drive is not mounted, it downloads
  [`best_small_model_dinov3s_distilled.zip`](https://github.com/AhmedDatori/dalkilic/releases/download/v1.0/best_small_model_dinov3s_distilled.zip)
  from the GitHub release [v1.0](https://github.com/AhmedDatori/dalkilic/releases/tag/v1.0). The same folder is on
  Drive in `05_Models/final_round/`. To use a copy you already have, set `DALKILIC_MODEL_DIR` to it.
* **Locally:**

  ```bash
  pip install -r requirements.txt
  jupyter lab notebooks/
  ```

* **The real photos are not included,** here or on Drive: many belong to sources that forbid re-sharing or do not state
  their terms. `results/labels/labels.csv` gives the source link of every photo except the 183 collected by the team,
  whose origin was not recorded. Without the photos the notebooks still run and skip the photo cells. Graders can ask the team for access; then set `DALKILIC_PHOTO_DIR` to
  the photo folder and `DALKILIC_SHOW_PHOTOS=1`.
* **Training** needs a GPU (the round used Colab L4 machines) and the real photos. The commands are in the notebooks,
  the scripts are described in [vision/README.md](vision/README.md).
* **The robot dashboard** runs on a normal computer in a small demo mode, without a GPU: see
  [system/README.md](system/README.md).

## Repository map

```
notebooks/   00–06, executed, outputs saved (the main entry point)
vision/      the scripts of the final vision round, one phase per file prefix (p1_ … p11_), the synthetic-image job,
             the notebook helpers and the round's log (vision/notes/progress_log.md)
results/     small copies of the saved results the notebooks read (no photos, no weights)
system/      the robot system: base station, dashboard (source), simulated test bed
demo/        the one-page website that runs the robot-sized model in the browser (its two big files are on Drive)
docs/        the robots and the AI brain in short (robots.md), the longer system description (SYSTEM_README.md),
             the label specification, the Drive index
```

Synthetic images, model weights and the complete result files are not in this repository. They are in the project's
[Google Drive folder](https://drive.google.com/drive/folders/1CV7aIsEPIaDFk_fnosudnagn1BVN9ZDX): see [docs/DRIVE_INDEX.md](docs/DRIVE_INDEX.md).

## Team

| member | department |
|---|---|
| Ali Alkhadi | Civil Engineering |
| Ahmed Can | AI Engineering |
| Sultan Ilyas | Civil Engineering |
| Hamza Khamach | AI Engineering |
| Muhammed Emir Septioğlu | Civil Engineering |

**Advisors:** Prof. Ahmet Sayar (AI Engineering) and Prof. Gökhan Gelişen (Civil Engineering).

## Licences

**Models** (as checked during the round; the final model folders carry their licence texts):

* DINOv3-based models (the study model, the robot-sized model and the other DINOv3 ViT-S finals): **DINOv3 License**
  (Meta).
* C-RADIOv4 members of the 3-network system: **NVIDIA Open Model License**. Whoever passes them on must pass on the
  licence and the notice "Licensed by NVIDIA Corporation under the NVIDIA Open Model License".
* PE-core-L member: **Apache 2.0**.

**Our own code:** No open-source licence has been chosen yet; all rights reserved by the team.

**Photos:** they come from mixed sources (post-earthquake surveys, laboratory tests, inspection reports, photos
collected by the team), each under its own terms. They were used here only to train and grade the models and are not
redistributed.

## Limits

* One reviewer per label for most photos, photos from mixed sources, and only one element and one damage level per
  photo, although a photo can show several cracked elements.
* The damage level describes what is visible in one photo; it is not a safety verdict for a building.
* The model has no "no crack" answer: the robots' crack gate decides first.
* The robot-sized model has not yet been put into the base station: the recorded demo missions use the earlier DINOv2
  models. In the measured test-bench mission the grading of found cracks was weak: 40% right on the element, 34% on the
  damage level (see [docs/robots.md](docs/robots.md)).
* Everything is simulated; there was no field test. The robots' positions come from the simulator.
