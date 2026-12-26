# Dalkılıç capstone, final vision round, synthetic-image job: one packet of tasks and the brief for one image worker. See vision/README.md.
"""Make one worker packet: a folder with the packet's task list, hard-linked copies of ONLY its reference photos,
an empty out/ folder, and BRIEF.md (the full worker brief).

The brief is printed here as it was used, without its operational paragraphs (what to do when the image tool stops).

Usage: python make_packet.py PACKET_ID TASK_ID [TASK_ID ...]   [--pilot]
"""
import json, os, sys
from pathlib import Path
from PIL import Image
from common import ROOT, BATCHES, ELEMENT_TEXT, LEVEL_TEXT, all_tasks, REPO

PY = ROOT / ".venv/bin/python"
HELPER = Path(__file__).resolve().parent / "worker_helper.py"


def shape(p):
    w, h = Image.open(p).size
    r = w / h
    return "square" if 0.9 <= r <= 1.11 else ("landscape" if r > 1 else "portrait")


def prompt_for(t, ref_shape, framing=None):
    """framing: (number 1-4) of the reference whose camera distance and framing the new photo should match
    (None = the pilot prompt, which had no framing reference)."""
    e, l = t["element"], t["damage_level"]
    low = l == "Low"
    if framing is None:
        frame_txt = ""
        dmg_txt = (f"The {e.lower()} must be the main subject and its damage must clearly match the {l} level"
                   + (" (the hairline cracks are thin but must still be plainly visible in the photo). " if low else ". "))
    else:
        frame_txt = (f"Match the camera distance and framing of reference photo {framing}: if it is a wide view of a "
                     f"building, make a wide building view; if it is a room or street view, make a similar view; if it "
                     f"is a close-up, make a close-up. Keep the new scene different from that photo. ")
        dmg_txt = (f"The damaged {e.lower()} must be clearly identifiable and its damage must clearly match the {l} level; "
                   f"the damage may be a small part of the picture, as in real inspection photos, but it must stay visible"
                   + (" (thin hairline cracks, yet plainly visible). " if low else ". "))
    return (
        f"Create ONE new realistic photograph for a building-inspection dataset. Subject: {ELEMENT_TEXT[e]}, "
        f"showing {l.lower()} damage. {l} damage means: {LEVEL_TEXT[l]} "
        f"Use the attached reference photos only to understand the visual family: the same kind of building, "
        f"setting and materials. {frame_txt}Make a clearly new scene: a different surface, viewpoint, "
        f"lighting and crack path, the way a structural inspector would photograph it with a phone or camera. "
        + dmg_txt +
        f"Natural photographic look (real lens, natural light and texture), not a drawing, painting or 3D render. "
        f"No text, labels, arrows, measuring marks, date stamps, borders, frames, collage or split panels, no watermark, "
        f"and no people. Do not copy or blend the reference photos. {ref_shape.capitalize()} framing, ordinary size."
    )


BRIEF = """# Image worker brief: synthetic crack photos, packet {packet}

You are one worker in a university research project (a capstone on classifying cracks in building elements).
You make synthetic training photographs with your BUILT-IN IMAGE GENERATION TOOL, from real reference photos.
Work alone: no subagents, no web browsing, no other tools beyond your shell, image viewer and image generation tool.
Do not change anything outside this folder: `{folder}` (your only output goes to `{folder}/out/`).
Open ONLY the reference files listed below for each task. Do not list, open or browse any other folder or photo.

## The classes (as the human labellers saw them)
- Element: a wall is a vertical surface; a beam is a horizontal support; a slab is a floor or ceiling plate; a column is a vertical support.
- Low damage: Hairline cracks, usually under 1 mm, with no concrete loss. Includes shrinkage and plaster cracks.
- Medium damage: Open cracks around 1-5 mm, local spalling, rust stains or a little exposed reinforcement.
- High damage: Cracks over 5 mm, displacement, diagonal or X-shaped shear cracks, crushing or buckled reinforcement.

## For EACH task below, in order (one NEW generation per task: never copy or reuse one image for several tasks,
## never skip the generation; a copied file is detected automatically and the whole packet is thrown away)
1. Note the start time (`date +%s`).
2. Open its 4 reference files with your image viewer (so they are attached to your context), and look at them.
3. Generate ONE new image with ONE call of the built-in image generation tool, using the 4 references as reference
   images and the task's own FULL prompt (never a shortened or generic prompt, never one shared by several tasks) (given below; you may add short concrete details you see in the references, such as the
   material or setting, but keep every rule in it). If the tool can take the reference images as inputs, pass all 4.
   If it cannot, rely on them being in your context and say so in the record. Pass them in the listed order, so that
   "reference photo N" in the prompt is the N-th image. The FRAMING REFERENCE sets the camera distance and framing
   (wide building view, room or street view, or close-up) of the new photo; the scene itself must still be new.
4. Save the result as `{folder}/out/<task_id>.png` (PNG) RIGHT AFTER generating it, before any other generation, and
   open the SAVED file with your image viewer to make sure it is the image you just made for THIS task. The tool reports where it saved the file, or it lands under
   your Codex home in `generated_images/`; if needed, find your newest one with
   `{py} -I {helper} newest "$CODEX_HOME/generated_images" 10` (or `~/.codex/generated_images` if CODEX_HOME is unset)
   and copy it. Convert to PNG if it is not PNG. Get its size with `{py} -I {helper} size FILE` (if that helper cannot run in
   your sandbox, use `file FILE`).
5. Look at the saved file yourself and judge it honestly:
   - element you see (Wall, Beam, Slab, Column or unclear) and damage level you see by the rubric (Low, Medium, High);
   - is it a believable photograph (not a drawing, painting, 3D render or obviously AI-looking)?
   - does its camera distance and framing roughly match the framing reference (if the task has one)?
   - any text, letters, watermark, labels, arrows, border, frame, collage or split panels?
   - is it a copy, a near-copy or a blend of one of the references (same scene/composition), or a clearly new scene?
   It PASSES only if: the element and level you see match the task, it is a believable photograph, it has none of the
   listed artefacts (and no people), and it is a clearly new scene. A framing mismatch alone is not a fail: record it.
6. If it FAILS: rename it to `out/<task_id>_a1.png`, make ONE more attempt with a corrected prompt that fixes the
   problem, save that as `out/<task_id>.png`, and judge it the same way. If the second one also fails, keep it, record
   the failure and move on. Never more than 2 attempts per task, and at most 4 second attempts in the WHOLE packet:
   after the 4th second attempt, a task whose first image fails is recorded as failed (attempts 1) and you move on.
7. Write `{folder}/out/<task_id>.json` (valid JSON) with exactly these keys:
   {{"task_id": "...", "attempts": 1 or 2, "prompt": "the exact full prompt text you passed to the tool, word for word", "first_prompt": "the attempt-1 prompt if 2 attempts, else null",
     "first_fail_reason": "... or null", "references_given_as": "exactly how the 4 references reached the tool",
     "reference_files": ["the 4 paths"], "generated_from": "path the tool saved to", "width": int, "height": int,
     "seconds": total seconds for this task, "started": unix time, "finished": unix time,
     "seen_element": "...", "seen_level": "...", "is_photograph": true/false, "artefacts": "none or what you see",
     "framing_seen": "wide building view / room or street view / close-up", "framing_matches_reference": true/false/null,
     "copy_of_reference": "no, or which reference and how", "pass": true/false, "fail_reason": "... or null", "notes": "short"}}
   Use real JSON types (true/false and numbers, not strings). seen_element and seen_level are what YOU see in the saved
   image, one word each. A record with a generic or shortened prompt, or with empty readings, is rejected and the
   task is given to another worker.

{pilot_extra}
## Tasks
{task_list}

## When done
Write `{folder}/out/_summary.json` with {{"packet": "{packet}", "done": [...ids that pass], "failed": [...ids that fail],
"how_references_were_given": "..."}}.
End your reply with ONE line exactly like: `{packet}: done N, failed M`.
"""

PILOT_EXTRA = """
## Pilot questions (this packet is a pilot; answer them in `{folder}/out/_pilot.json`)
Before the tasks, try to open this WebP file with your image viewer: `{webp}` and record whether it opened.
Then, in `_pilot.json`, write: {{"webp_opens": true/false, "webp_note": "...", "image_tool_name": "the tool's name as you see it",
"image_tool_inputs": "what inputs the image tool accepts (text only? image files? images in context?) and how you passed the references",
"evidence": "what in the result shows the references were or were not used", "seconds_per_image": [...], "notes": "anything unusual"}}.
"""


LEAN_SWAPS = [
    ("Open ONLY the reference files listed below for each task. Do not list, open or browse any other folder or photo.",
     "LEAN PROCEDURE: never open the reference files in your image viewer and never look at them. Pass their paths to "
     "the image generation tool only. Do not list, open or browse any other folder or photo."),
    ("2. Open its 4 reference files with your image viewer (so they are attached to your context), and look at them.",
     "2. Do NOT open the 4 reference files (no image viewer, no other way). They go to the image tool by path only."),
    ("using the 4 references as reference\n   images and the task's own FULL prompt",
     "passing the task's 4 reference file paths\n   as the tool's reference images (referenced_image_paths) and the task's own FULL prompt"),
    ("(given below; you may add short concrete details you see in the references, such as the\n   material or setting, but keep every rule in it). If the tool can take the reference images as inputs, pass all 4.\n   If it cannot, rely on them being in your context and say so in the record.",
     "(given below, word for word, nothing added). If the tool cannot take the references by path, STOP: write\n   `out/_lean_problem.json` saying why, and do not open the files."),
    ("   - does its camera distance and framing roughly match the framing reference (if the task has one)?\n", ""),
    ("   - is it a copy, a near-copy or a blend of one of the references (same scene/composition), or a clearly new scene?\n", ""),
    ("listed artefacts (and no people), and it is a clearly new scene. A framing mismatch alone is not a fail: record it.",
     "listed artefacts (and no people). You cannot compare with the references (you have not seen them): the team checks that."),
    ('"framing_seen": "wide building view / room or street view / close-up", "framing_matches_reference": true/false/null,',
     '"framing_seen": "wide building view / room or street view / close-up", "framing_matches_reference": null,'),
    ('"copy_of_reference": "no, or which reference and how",', '"copy_of_reference": "not checked (lean)",'),
    ("   open the SAVED file with your image viewer to make sure it is the image you just made for THIS task.",
     "   open the SAVED file with your image viewer ONCE (this one view is also your check in step 5) to make sure it is "
     "the image you just made for THIS task."),
]


def leanify(brief):
    """The 'lean' procedure (from 19 Dec): the worker never opens the references; it hands their paths to
    the image tool, opens only the saved image once, and writes the record."""
    for old, new in LEAN_SWAPS:
        if old not in brief:
            sys.exit(f"lean swap not found: {old[:60]}")
        brief = brief.replace(old, new)
    return brief


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pilot = "--pilot" in sys.argv
    packet, ids = args[0], args[1:]
    by_id = {t["task_id"]: t for t in all_tasks()}
    folder = BATCHES / packet
    if folder.exists():
        sys.exit(f"{folder} exists")
    (folder / "out").mkdir(parents=True)
    items, lines = [], []
    for tid in ids:
        t = by_id[tid]
        refs = []
        for i in range(1, 5):
            src = ROOT / "refs" / f"{t[f'ref{i}_id']}.jpg"
            dst = folder / "refs" / tid / f"ref{i}_{t[f'ref{i}_id']}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            refs.append(str(dst))
        fr = None if pilot else int(t["framing_ref"])
        p = prompt_for(t, shape(refs[(fr or 1) - 1]), fr)
        items.append({"task_id": tid, "element": t["element"], "damage_level": t["damage_level"], "fold": t["fold"],
                      "refs": refs, "framing_ref": fr, "framing_ref_id": t[f"ref{fr}_id"] if fr else None, "prompt": p})
        lines.append(f"### {tid} ({t['element']}, {t['damage_level']} damage)\n- references:\n" +
                     "".join(f"  - reference photo {k}: `{r}`" + ("  <- FRAMING REFERENCE" if fr == k else "") + "\n"
                             for k, r in enumerate(refs, 1)) + f"- prompt: {p}\n")
    json.dump({"packet": packet, "tasks": items}, open(folder / "tasks.json", "w"), indent=1)
    (ROOT / "packets").mkdir(exist_ok=True)
    json.dump({"packet": packet, "tasks": items}, open(ROOT / "packets" / f"{packet}.json", "w"), indent=1)
    extra = ""
    if pilot:
        t0 = by_id[ids[0]]
        webp_src = ROOT / "real" / "images" / t0["element"].lower() / t0["damage_level"].lower() / f"{t0['ref1_id']}.webp"
        webp = folder / "refs" / ids[0] / f"ref1_{t0['ref1_id']}.webp"
        os.link(webp_src, webp)
        extra = PILOT_EXTRA.format(folder=folder, webp=webp)
    brief = BRIEF.format(packet=packet, folder=folder, py=PY, helper=HELPER, pilot_extra=extra, task_list="\n".join(lines))
    if "--lean" in sys.argv:
        brief = leanify(brief)
    (folder / "BRIEF.md").write_text(brief)
    print(folder / "BRIEF.md")


if __name__ == "__main__":
    main()
