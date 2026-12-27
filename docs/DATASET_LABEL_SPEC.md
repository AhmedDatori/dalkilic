# Labels of the crack photos

This page has two parts: the labels that the **final vision round** (18–21 Dec 2026) used, and the **target
specification** written in October 2026, which is wider. The models, notebooks and results in this repository use only
the first part.

## What the final round used

Every photo has exactly two labels:

| attribute | classes |
|---|---|
| Structural element | Wall, Beam, Slab, Column |
| Visible damage level | Low, Medium, High |

This gives 12 classes (4 × 3). Crack type and material were not used, and there is no *Unknown* and no *no crack*
class: only photos with a known element and a known damage level are in the dataset. `results/labels/labels.csv` holds
the labels of the 2,373 real photos.

Working definitions of the damage level (the text the round used, from `vision/synth/common.py`):

| level | definition |
|---|---|
| **Low** | Hairline cracks, usually under 1 mm, with no concrete loss. Includes shrinkage and plaster cracks. |
| **Medium** | Open cracks around 1–5 mm, local spalling, rust stains or a little exposed reinforcement. |
| **High** | Cracks over 5 mm, displacement, diagonal or X-shaped shear cracks, crushing or buckled reinforcement. |

What a reader should know about these labels:

* **Some labels were given with an AI suggestion in view.** For 855 photos labelled on the project's website on
  16–18 December 2026, the page showed an element and a damage level suggested by an AI model. The reviewer confirmed
  or changed them. Its influence on the labels was not measured.
* **Widths are judged by eye.** The photos carry no scale, and the model receives none.
* **Two rules are mixed.** 2,190 photos were labelled with the bands above. The other 183 photos, the team's first
  collection (108 of them in the study set), were labelled earlier with narrower bands: Low below 0.3 mm, Medium
  0.3–2 mm, High above 2 mm (final report, Section 3.4.2). A 0.5 mm crack is Medium under the earlier rule and Low under the
  later one. These labels were not redone for the final round.
* **One person stands behind most labels.** Where the same photo had been labelled twice, the two labels agreed on the
  element in 61% and on the damage level in 70% of 54 pairs (notebook 05).
* **One element per photo.** A photo can show several cracked elements, but only one is labelled. Notebook 06 looks at
  this.
* **A level is not a safety verdict.** It is a preliminary visual assessment of what one photo shows.

## Target specification (October 2026)

Specified by the project's civil engineering members. The team's record says it was approved by Prof. Gökhan Gelişen.
The base station and the dashboard (`system/`) use this four-attribute form for their findings.

| attribute | labels | stored values |
|---|---|---|
| Crack type | Diagonal Crack (Shear); Flexural Crack (Moment); Other / Unknown | `diagonal_shear`; `flexural_moment`; `other_unknown` |
| Structural element | Column; Beam; Slab; Wall; Unknown | `column`; `beam`; `slab`; `wall`; `unknown` |
| Material type | Concrete; Masonry; Steel; Unknown | `concrete`; `masonry`; `steel`; `unknown` |
| Damage / risk level | Low; Medium; High; Unknown | `low`; `medium`; `high`; `unknown` |

The schema lives in `system/dashboard/src/sim/taxonomy.json`; `system/basestation/taxonomy.py` checks every finding
against it.

Annotation rules:

* Label only visible damage and crack characteristics.
* When an attribute is unclear, use its Unknown option; do not guess.
* Judge the attributes independently. An unknown element does not make the damage level unknown.
* Unknown damage is not Low and must not be turned into Low.
* Model confidence, the annotator's certainty and the damage level are three different things.
* Do not infer a structural mechanism from the crack angle alone.
* Suggestions made by a model need a human review before they become reference labels.

Data rules: keep the original files and their source; remove copies across all sources before making splits; keep
photos of the same scene together when splitting. The audit and the scene-group folds of the final round follow these
rules (notebook 01).

What the specification left open:

1. **One target per photo or several regions.** The final round labels the whole photo with one element.
2. **Photos without cracks.** No class exists for them. In the robot system a separate crack gate decides first.
3. **Boxes or masks.** None were annotated, so the photos cannot be used to train a detector.
4. **Examples at the borders between levels.** The bands above exist, but there is no agreed set of border examples.
   This is one likely reason why Medium is the weakest class.
