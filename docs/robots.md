# The robot system in short

After an earthquake, robots enter damaged buildings first. They map the building, photograph walls, columns, beams
and slabs, find cracks and grade the visible damage. Engineers review the evidence and decide. **The system never says
a building is safe**, and the damage level is not a safety verdict.

Everything is simulated: the robots ran in Unreal Engine 5 on a laptop, and later in a 2D test bench on one Google
Colab GPU (the code in `../system/`). No physical robot was built; the mechanical design is CAD only.

## The four parts

1. **Three robots (R1, R2, R3).** Wheel-legged (four wheeled legs). A LiDAR dome maps; the cameras in the head look at
   the structure.
2. **Base station** (a laptop near the site, `../system/basestation/`). It merges the LiDAR scans into one shared map,
   runs the local planner 10 times a second, runs the crack model on the camera's close-ups, and applies the safety
   rules. No image leaves the site.
3. **AI brain** (a language model). It only coordinates; see below.
4. **Dashboard** (in the browser, `../system/dashboard/`). Live map, robot cameras, findings with their evidence, the
   brain's decisions and a chat with the operator. An engineer confirms or corrects every finding.

## How a crack is found

1. A wide photo: a fast "crack gate" scores the frame for anything crack-like.
2. If the score passes the threshold, the camera zooms in (about 2 m from the crack) and the close-up goes to the
   classifier, which answers the structural **element** (wall, beam, slab, column) and the visible **damage level**
   (low, medium, high).

**The recorded missions use earlier DINOv2 classifiers, not the final model.** The Unreal missions and the film used
DINOv2 ViT-S/14 from round 4 of the project, trained with the robots' own close-ups; the 2D test bench used a DINOv2
ViT-L model (round 6). The final vision round (`../vision/`, `../notebooks/`) produced a new robot-sized model (DINOv3
ViT-S, 21.6 M parameters) that has not yet been put into the base station, so its scores do not describe the missions.

## Safety rules (in the base station)

* Battery below 20%: the robot drives home by itself.
* No message from a robot for 4 seconds: it is stopped and marked "connection lost".
* The brain cannot override these rules and can never release a robot stopped for safety.

## The AI brain

* **Two parts share the work.** The local planner drives: 10 times a second it picks each robot's path and avoids
  obstacles. The brain coordinates: about every 25 seconds, or at once after an operator message.
* **What it reads:** a text (JSON) summary only. The map is cut into 8 m squares; for each square the mapped area,
  open edges into unexplored space, metres of wall not yet photographed and the findings; plus each robot's state and
  battery, and up to 25 findings. No photo and no floor plan.
* **What it answers,** always the same five fields: `focus` (one square per robot to favour), `reinspect` (at most two
  findings to photograph again), `actions` (home / pause / resume, only if the operator asked), `reply` (an answer to
  the operator) and `headline` (one status line).
* **Checks before anything changes:** unknown robots, squares or finding ids are dropped, and actions without an
  operator request are dropped.
* **Effect:** a focus is a bonus for that square in the planner's scoring for 60 seconds; the planner still chooses
  the path.
* **If the model is too slow or offline,** backup rules choose the squares and the robots never wait. The limit is 30 s
  through OpenRouter and 120 s for a local model.
* **Model:** DeepSeek V4.1 Flash through OpenRouter in the current code; the mission recorded for the film used
  Qwen3-8B on a Colab GPU (about one decision a minute).
* **Known weakness:** the checks only remove things that do not exist; they do not catch a weak choice (for example
  two robots sent to the same square at the start). The 60-second limit and the planner keep such a choice from
  doing harm.

## Mission results

| run | what was measured |
|---|---|
| film mission (Unreal, 10 minutes, 3 robots) | 33 cracks found and graded, 9 with high damage; not compared with a ground truth here |
| final report (one three-robot Unreal mission) | 4,340 m² of free space mapped, 849 m travelled in all |
| 2D test bench, run `flat_run2` (2 Dec 2026) | measured against 146 hidden crack photos, see below |

### The measured mission, `flat_run2`

Three robots in a designed faculty building (36 × 20 m, 633 m² of free floor) with 146 real crack photos placed on its
walls, beams, ceiling and columns. The robots do not know where the photos are; the scorer does.

| question | result |
|---|---|
| How fast was it mapped? | 594 m² (94%) after 6.5 minutes of recording, 602 m² (95%) at the end (11.7 minutes) |
| How many cracks did a camera see? | 139 of 146 (95%) |
| How many of the seen cracks were located? | 89 of 139 (64%) within 1 m; 123 of 139 (88.5%) within 2 m, scored later while the same mission went on |
| How good were the 164 findings? | 89 (54%) matched a crack within 1 m, 7 were repeats of a crack already found, 55 lay 1–2 m from the nearest crack, 13 (8%) lay more than 2 m from any crack |
| Was the **element** right on the 89 located cracks? | **40.4%** (macro F1 0.28, four classes) |
| Was the **damage level** right on them? | **33.7%** (macro F1 0.29, three classes), no better than guessing |
| The same model on the original 146 photos, without robots | element 72.6%, damage 63.7% |
| The AI brain (Qwen3-8B on the same GPU) | 8 decisions, 0 fallbacks, 84 s each on average |

**How to read it.** The robots found most of the cracks they saw, but graded them badly. The same model does far better
on the original photos, so much of the loss comes from the camera images; a likely reason is that the close-ups include
a lot of plain wall around the crack. "8% false alarms" counts only findings more than 2 m from any crack. With the 1 m
radius, scored at the end of the recording, 67 of 156 findings did not match a crack of their own.

## Limits

* Simulation only: no physical robot and no field test.
* **The robots' positions come from the simulator.** The base station receives exact poses. There is no SLAM, so the
  maps and the crack positions carry no localisation error, and a real robot would do worse.
* The robots move on a floor plan without physics in the test bench, and the crack photos are flat panels on the walls.
* In the measured mission the damage level was no better than guessing, so a finding's label needs a human check.
* The robots still get stuck in tight spaces (for example between columns), and the live system runs slower than the
  film shows.
* Most acceptance tests planned in Capstone I (the repeatability matrix, the fault trials, the timing measurements)
  were not completed.

Sources: the saved files of run `flat_run2` (`analysis.json`, `score.txt`, `photo_baseline.json`, `timeline.jsonl`), the
project's final report and the base station code. The scoring scripts are `../system/testbed/score.py` and
`../system/testbed/analyze_run.py`.
