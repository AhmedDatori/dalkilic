# vision/: code of the final vision round (18–21 Dec 2026)

These are the scripts of the final vision round, a new study of the crack model: from the photo audit to the final
models, including a robot-sized one.
Each file starts with one comment line naming its phase. The notebooks in `../notebooks/` are the easier way in: they
re-run the analysis scripts on the saved results in `../results/` and show every number next to the log.

Most scripts take their input and output paths as command-line arguments (see the docstring at the top of each file).
The training and feature scripts need a GPU (the round used Google Colab L4 machines) and the photos. The real photos
are not in this repository or in the public Drive folder, because many belong to sources that forbid re-sharing or do
not state a licence. `../results/labels/labels.csv` gives the source link of each photo, where one is recorded, and
`../results/01_audit/provenance_by_source.csv` the licence of each source as far as we could read it. Graders can ask the
team for access. The models and results are in the Drive folder (https://drive.google.com/drive/folders/1CV7aIsEPIaDFk_fnosudnagn1BVN9ZDX, see `../docs/DRIVE_INDEX.md`).

`vm_setup.py` is the team's own Colab setup script. It copies the photos from the team's private Drive and needs the team's own
Drive login, so it will not run for anyone else. The same holds for the `--sync` option of `p3_finetune.py`.

**Two points to keep in mind when reading the results.** The robots in the recorded missions run an earlier DINOv2 model, not
the final model of this round. The gain from synthetic images (+2.2 element F1 [+0.1, +4.4]) holds in cross-validation only: on the
604 reserve photos the element accuracy of the mixed model is 6.6 points lower [−9.7, −3.6], and its damage accuracy 5.3 points higher
[+1.2, +9.7].

## Files by phase

| phase (date) | what it did | files | notebook |
|---|---|---|---|
| 1 (18 Dec) | audit of the 2,373 real photos: copies, near-copies, rotated copies, not-photographs, AI-image detector | `p1_audit.py`, `p1_gpu.py`, `p1_pairs.py`, `p1_rot.py`, `pair_sheet.py`, `sheet.py`, `p1_synth_fp.py`, `p1_make_positives.py`, `p1_detector.py`, `p1_detector_eval.py`, `p1_detector_decide.py`, `p1_decide.py`, `vm_setup.py` | 01 |
| 2 | balanced study set (142 photos per class) and five group folds | `p2_embed.py`, `p2_split.py` | 01 |
| 3 | 11 small backbones: frozen (kNN, logistic regression) and fine-tuned | `p3_features.py`, `p3_frozen.py`, `p3_finetune.py`, `common.py`, `metrics.py`, `timing_split.py` | 02 |
| 4 | validation-only choices, test reading, group bootstrap | `p4_analyze.py`, `p4_pairwise.py`, `p4_overlap.py`, `p4_report.py` | 02 |
| 5 (19 Dec) | final DINOv3 ViT-S on all 1,704 study photos | `p5_final_train.py` | 02 |
| 6 | 448 px against 224 px | `p6_compare.py`, `p6_chart.py`, `p6_speed.py` | 02 |
| synthetic images (19–20 Dec) | 4,008 generated images, each made from 4 study photos of the same class and fold | `synth/` | 03 |
| 7 (20 Dec) | training on synthetic images only | `p7_prepare.py`, `p7_synth_cv.py`, `p7_analyze.py`, `p7_chart.py`, `p7_final_train.py`, `p7_reserve_compare.py` | 04 |
| 8 | real + synthetic against each alone, on three tests | `p8_analyze.py`, `p8_chart.py` (training with `p7_synth_cv.py`, `p7_final_train.py`) | 04 |
| 9 | why the real-photo score stays near 70 / 58 (no training) | `p9_diagnose.py` | 05 |
| 10 (21 Dec) | push for the project's target of 85 / 70: 22 large backbones, ensembles, distilled students, final models | `p10_features.py`, `p10_probe.py`, `p10_train.py`, `p10_soft.py`, `p10_repro_check.py`, `p10_select.py`, `p10_boot.py`, `p10_ceiling.py`, `p10_ceiling2.py`, `p10_chart.py`, `p10_final.py`, `p10_ens_check.py`, `p10_speed.py`, `predict.py`, `predict_ensemble.py` | 05 |
| 11 (21 Dec) | several cracked elements in one photo: top-2 and threshold lists | `p11_multi.py`, `p11_gallery.py` | 06 |

`predict.py` is the standalone predictor that ships in every final model folder; notebook 00 uses the same code path.

## Other folders and files

* `nb_helpers.py`: new code written for the notebooks (reading the saved results, scoring, checks against the log,
  charts). The phase scripts do not use it.
* `synth/`: the synthetic-image job. `prepare.py` (reference copies), `build_tasks.py` (the 4,008 tasks), `make_packet.py`
  (the prompt and the brief for the image workers), `worker_helper.py` (small helper used by the workers), `status.py` (the gates that
  accepted or rejected each image), `build_outputs.py` (the final folder, manifest and contact sheets), `common.py`
  (shared paths and class texts). `README_drive.md` is the text that describes the dataset folder. The job expects its working folder under
  `data/synth_v1/` (not in the repository). The scripts that started the image workers and collected their session logs were
  internal tooling and are not included, so these scripts show how the images were specified and checked; they do
  not generate images by themselves.
* `notes/progress_log.md`: the round's scientific log, written during the work (rules fixed before looking, results,
  decisions). The notebooks check their numbers against it.
* `notes/synthetic_method.md`: how the synthetic images were made and checked, with the counts.

## Changes from the original files

The code that produced the results is unchanged. For publication only these things were edited:

* one comment line at the top of each file naming its phase, and comments and chart labels that named people;
* `p1_detector_decide.py` also writes the licence of each photo source (three added columns; the decisions are the same);
* `synth/`: internal bookkeeping (worker and machine records) was taken out of `common.py`, `status.py`, `build_outputs.py` and
  the brief in `make_packet.py`;
* during the work this folder was called `clean_cv/`; some docstrings and saved configuration files still use that name.

No open-source licence has been chosen yet; all rights reserved by the team.
