# Why the score on real photos stays near 70 / 58 (diagnosis, 20 Dec 2026)

**Question (20 Dec):** the results on the real-photo test are far from the project's target of more than 85 (up to 90)
element F1 and more than 70 damage F1. What can be changed, also in the architecture (a CNN before DINO, an
attention layer after it)?

No training and no GPU: everything below is computed by `vision/p9_diagnose.py` from files that already existed
(the study's per-photo test predictions of 11 networks, the label table, the results of phase 8 and of the 448 px
test). Numbers are in `diagnosis.json`; the picture is `tried_chart.html`.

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

**Reading.** The limit is in the photos and their labels, not in the network. A different architecture is unlikely
to move the score by more than a few points; the lever with the largest room is the labels (several votes per photo
and written rules), followed by more labelled real photos.
