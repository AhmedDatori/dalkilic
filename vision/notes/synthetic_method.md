# How the synthetic crack photos were made (19–20 Dec 2026)

**These 4,008 pictures are AI-generated. They are not photographs of real damage.** They were made to give the crack model
more training pictures. What they are worth is measured in phases 7 and 8 (`progress_log.md`, notebook 04).

**In short.** 334 pictures for each of the 12 classes (Wall, Beam, Slab, Column x Low, Medium, High damage). Each one was
generated from four real study photos of the same class and the same fold.

## Generator

OpenAI's image model, used through the built-in image tool of Codex. The model that drove the tool is recorded as
`gpt-6.3-astra` for every picture. Reasoning effort was high for 3,984 pictures and medium for 24.

## References

- Each task names **four reference photos** out of the 1,704 study photos (never reserve or excluded photos), all of the
  picture's own class and fold and from four different scene groups. No set of four is repeated. Every study photo was used 4 to 13 times.
- The fold of the references is stored in `fold_of_references`. **A synthetic picture may be used for training only, and
  only in a run whose test and validation folds are both different from that fold.** Otherwise it would leak a test scene into training.
- The references come from mixed sources. 1,204 of the 4,008 pictures have at least one reference from the IDEA set
  (CC BY-NC-ND 4.0) and 105 have at least one from InspectAPedia. `../../results/01_audit/provenance_by_source.csv` lists the licences we
  could read.
- The tasks come from `../synth/build_tasks.py` (seed 20261219), which also tests its own output
  (`../../results/synthetic/tasks_selftest.json`: all tests passed).

## Prompt

The prompt (`prompt_for` in `../synth/make_packet.py`) asks for one new, realistic inspection photo. It names the element
and the damage level in the words of the labelling rules:

- **Low:** hairline cracks, usually under 1 mm, no concrete loss;
- **Medium:** open cracks around 1–5 mm, local spalling, rust stains or a little exposed reinforcement;
- **High:** cracks over 5 mm, displacement, diagonal or X-shaped shear cracks, crushing or buckled reinforcement.

The references may only set the visual family (kind of building, setting, materials). The scene must be new: another surface,
viewpoint, light and crack path. No people, text, arrows, borders, collage or watermark. For most pictures one of the four references,
drawn at random, also sets the camera distance and framing; 182 prompts do not name one.

## Checks

A picture was accepted only if all of these held:

1. The file opens and its short side is at least 768 pixels.
2. The AI worker that made it marked the saved picture as a pass. Its instruction was to look at the picture and pass it only
   if it was a believable photo of the right element and level with none of the forbidden items. These readings are
   not always reliable (see the flags below), and for 8 accepted pictures the worker did not look; the manifest notes say so.
3. The worker's session log shows that the file came from an image call made with that task's own four reference files (compared by
   SHA-256) and a prompt of the right class. 57 pictures that had been saved under another task's name were moved to the task they were made for.
4. The file is not identical to the file of another task.

A picture that failed got a second try with a corrected prompt. A task that failed twice was replaced by a new task of
the same class and fold with new references. One early round of nine packets at medium effort was thrown away, because in five of
them the worker had copied one image to all 24 tasks.

Flags that did not reject a picture:

- **Copies of a reference:** the perceptual hash (64 bits) of every picture is at least 12 bits away from its nearest reference; a near-copy
  would be 10 or less. None was found.
- **Copies of each other:** 2 pairs of synthetic pictures are close (6 bits) and are listed in `checks.json`.
- **The worker's own reading:** in 390 pictures the element or level the worker wrote down differs from the class. Some workers filled this
  in carelessly, so it is a flag and not a verdict.

## Counts

| | pictures |
|---|---|
| accepted | 4,008 (334 per class) |
| accepted at the first try / second try | 3,975 / 33 |
| tasks that failed twice and were replaced | 16 (damage not clear enough: 9; picture too small: 4; no reason recorded: 3) |
| prompt equal to the planned prompt word for word | 3,702 (306 differ) |

A separate script then read all session logs again. It found the image call of all 4,008 pictures, each with the task's own four
references. For 2 pictures of packet p0015 it could not confirm the class from the prompt, because the prompts are worded differently
(`audit_output.txt`).

## Known limits

- The label of a picture is the class of its references. No structural engineer has checked the pictures one by one.
- **The damage looks too mild.** A model trained on real photos agrees with the element label of 95.1% of the pictures, but with the damage
  label of only 76.9%, and for Medium only 43 to 57% (`../../results/07_synth_only/results.json`).
- No stronger copy check with neural image features was made.

## Where the record is

`../../results/synthetic/synthetic_manifest.csv.gz` has one row per picture: references with their sources and scene groups, the prompt,
the checks and the notes. For publication the internal worker columns were dropped and folder paths were shortened in 46 rows (22 prompts, 24 notes);
nothing else was changed. The code is in `../synth/`.
