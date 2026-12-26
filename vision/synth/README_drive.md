# Synthetic crack photos, version 1 (made 19–20 December 2026)

**AI-generated pictures, not photographs of real damage.** Training pictures for the Dalkılıç crack classifier: 12 classes (Wall,
Beam, Slab, Column x Low, Medium, High damage), 334 per class, 4,008 in all. Each was made by OpenAI's image model, through the
built-in image tool of Codex, from 4 real reference photos of the same class and the same fold.

**Use them for training only, and only in a run whose test fold and validation fold both differ from the picture's
`fold_of_references`.** A picture built from test-fold photos would leak the test photos into training.

- `images/<element>/<level>/<id>.webp`: training copies, same format as the real set (WebP quality 80, long side at most 1,280 px).
- The full-size PNG files as generated are kept by the team and are not in the public folder.
- `synthetic_manifest.xlsx` and `synthetic_manifest.csv`: one row per picture with its class, label id, fold, the 4 references (id, source,
  group), the framing reference, the full prompt, the generator, the size, the worker's own reading, pass/fail and the
  perceptual-hash distance to the nearest reference.
- `checks.json`: near-copy and duplicate flags, failed tasks. `tasks.csv`: every planned task and its references.

How they were made, the checks and the counts: `vision/notes/synthetic_method.md` in the repository
(https://github.com/AhmedDatori/dalkilic).

**Known limits.** When the framing reference is a whole-building view, the generator often moves closer, so the synthetic set has fewer
distant building views than the real set. The damage looks milder than in real photos of the same label. The `worker_seen_*` columns are what
the AI worker wrote it saw; some were filled in carelessly, so a reading that differs from the class is only flagged. No structural engineer
has checked the pictures one by one.

**Two procedures** (column `procedure`). *normal*: the worker opened the 4 reference photos in its image viewer, then generated with them.
*lean*: the worker passed the 4 file paths to the image tool without opening them, and opened only the saved picture; "copy of a
reference" is then checked only by the perceptual hash.
