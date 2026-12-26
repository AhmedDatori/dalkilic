# results/: the saved results the notebooks read

Small copies of the result files of the final vision round. The notebooks recompute every table and chart from
these files and check the numbers against the round's log (`../vision/notes/progress_log.md`). No photos and no
model weights are here.

**Where they come from.** Folders `01_audit` to `11_multi_element` are copied from the project's result folder on
Google Drive (`07_Results/` in the shared folder, https://drive.google.com/drive/folders/1CV7aIsEPIaDFk_fnosudnagn1BVN9ZDX). Only the small files
were copied: the summary tables and JSON files, the per-photo predictions (large CSV files gzipped; pandas reads them
as they are), the per-run JSON files, and the per-epoch probability files (`.npz`) of the runs that the notebooks read
again. Everything else, including the `.npz` files of the other runs, stays in `07_Results/` on Drive.

| folder | phase | what is inside | notebook |
|---|---|---|---|
| `labels/` | | labels of the 2,373 real photos (`labels.csv`) and the dataset manifest, from the real-photo dataset folder | 01 |
| `01_audit/` | 1 | audit report, copies and near-copies, exclusions, detector scores and decisions, provenance and licence of every photo source | 01 |
| `02_splits/` | 2 | `split.csv`: study / reserve / excluded role, scene group and fold of every photo | 01–06 |
| `03_frozen/` | 3 | frozen kNN and logistic-regression results of the 11 small backbones | 02 |
| `04_finetune/` | 3 | the 220 fine-tuning runs (one JSON per model × heads × learning rate × rotation) | 02 |
| `05_results/` | 4 | validation-only choices, results table, per-photo predictions, bootstraps, error overlap | 02 |
| `06_res448/` | 5–6 | 448 px against 224 px: runs, comparison, speed, reserve check of the two final models | 02 |
| `synthetic/` | | synthetic-image manifest (4,008 images, gzipped) and the job's checks and independent audit, from the synthetic dataset folder | 03 |
| `07_synth_only/` | 7 | synthetic-only runs, results, per-photo predictions, reserve comparison; `.npz` of the real-only arm | 04, 05, 06 |
| `08_real_plus_synth/` | 8 | real + synthetic runs, results, per-photo predictions, reserve comparisons | 04 |
| `09_diagnosis/` | 9 | diagnosis of the real-photo ceiling | 05 |
| `10_push/` | 10 | linear probes, fine-tuning runs (`.npz` of the arms read again), checkpoint 1 readings of pools A and B with per-photo predictions, bootstrap, ceiling estimates, speed | 05, 06 |
| `11_multi_element/` | 11 | top-2 and threshold reading (`p11.json`) and the random gallery table | 06 |
| `final_models/` | 5–10 | the small JSON files of the six final model folders (configuration, training log, checks, reserve check, speed), from `05_Models/final_round/` on Drive | 05 |

The six final model folders with their weights are on Drive in `05_Models/final_round/`; notebook 00 loads the small
model from there.
