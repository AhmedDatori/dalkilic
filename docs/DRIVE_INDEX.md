# Index of the Google Drive folder

The project's public Google Drive folder is **Dalkilic Capstone Submission**: [open it here](https://drive.google.com/drive/folders/1CV7aIsEPIaDFk_fnosudnagn1BVN9ZDX). It holds
what does not fit in this repository: the paper and the presentation, the synthetic images, the model weights, the
complete result files and the demo website.

| folder | what is inside |
|---|---|
| `01_Reports/` | the research paper on the vision model (draft PDF), the literature review (draft PDF) and the paper's LaTeX source |
| `02_Presentation/` | the final presentation (PDF and PowerPoint) and a short video of a simulated mission |
| `03_Source_Code/` | this repository as one zip file |
| `04_Notebooks/` | the seven executed notebooks, the same files as `notebooks/` here |
| `05_Models/` | the weights of the final round's six models and of the earlier rounds |
| `06_Data/` | labels, folds and exclusions of the real photos; the 4,008 synthetic images |
| `07_Results/` | the result files of the final vision round, one folder per phase |
| `08_Demo/` | the one-page demo website as a zip file |

```
Dalkilic Capstone Submission/
    README.md
    01_Reports/
        Dalkilic_Vision_Paper_draft.pdf
        Dalkilic_Literature_Review_draft.pdf
        Vision_Paper_LaTeX_source.zip
    02_Presentation/
        Dalkilic_Joint_Defense_30_Revised.pdf
        Dalkilic_Joint_Defense_30_Revised.pptx
        Dalkilic_Mission_Excerpt.mp4
    03_Source_Code/
        dalkilic_source.zip
    04_Notebooks/
        00_try_the_model.ipynb … 06_several_elements_per_photo.ipynb
    05_Models/
        final_round/                                      about 4.7 GB
            best_small_model_dinov3s_distilled/           the robot-sized model (also in the GitHub release v1.0)
            best_system_3net_ensemble/                    the best system: three large networks
            phaseA_real_only_dinov3s/                     the study model, real photos only
            phaseB_synthetic_only_dinov3s/
            phaseC_real_plus_synthetic_dinov3s/
            extra_448px_dinov3s/
        earlier_rounds/                                   about 0.7 GB
            round1_E3_dinov2s_leaderboard/
            round2_web_only_dinov2s/
            round3_real_plus_synthetic_dinov2s/
            round4_robot_closeups_dinov2s/                the model of the Unreal missions and the film
            round6_v3_dinov2L/                            the model of the 2D test bench
    06_Data/
        labels_and_splits/                                labels.csv (with source links), split.csv, exclusions …
        synthetic_images/                                 the images, their labels and their provenance table
    07_Results/
        01_audit/ … 11_multi_element/                     tables, run files, predictions, summaries
    08_Demo/
        Dalkilic_Vision_Demo_site.zip
```

The website in `08_Demo/` is also online: <https://dalkilic-72-61-186-244.sslip.io>.

## What is not in the folder, and why

* **The real photos.** Many of the 2,373 photos belong to sources that forbid re-sharing or do not state their terms.
  `06_Data/labels_and_splits/labels.csv` (the same table as `results/labels/labels.csv` here) gives the source link of
  every photo except the 183 collected by the team, whose origin was not recorded. Graders can ask the team for access.
* **Pages that show the real photos:** the contact sheets, pair sheets and set-aside pictures of the audit
  (`07_Results/01_audit/`), the photo gallery of phase 11, and the synthetic-image sheets that show the reference
  photos. The tables behind them are included. The notebooks have no photos in them for the same reason.
* **The full-size originals of the synthetic images;** the folder has the reduced versions that make up the
  dataset.
* **Round 5 models** (photos from the labelling website, 28 Nov): the weights were not uploaded to Drive.
* **The dashboard's example media** (DeepCrack and Wikimedia Commons). Their sources are listed in
  `system/dashboard/public/data/CREDITS.md`.

## Good to know

* **The synthetic images are AI-generated,** by OpenAI's image model through Codex. Each was made from four real
  reference photos; the provenance table names them.
* **Round 2 models:** it is not recorded which of the three copies (seeds) gave the 80.9% element accuracy on public
  images that was reported for that round.
* **Scores of the earlier rounds** were measured on other photos and labels, so they cannot be compared with the
  final round's.
* The **probability files of some runs** that the notebooks do not read (for example the mixed and synthetic-only runs
  of phases 7–8) are in `07_Results/` only, not in `results/`. The **7B, reserve and concatenation probes** of phase
  10 are mentioned in the log, but their files were not saved.
* **Licences of the models:** DINOv3 License for the DINOv3-based models, NVIDIA Open Model License for the C-RADIOv4
  members of the ensemble, Apache 2.0 for the PE-core-L member. The licence texts are in the model folders.
