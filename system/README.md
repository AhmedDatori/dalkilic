# system/: the robot system (base station, dashboard, test bed)

The code of the robot system shown in the final demo: three simulated inspection robots map a building and look for
cracks, a base station plans their work and runs the crack model, and a rescue team follows everything on a dashboard.
See [../docs/robots.md](../docs/robots.md) for a short description of the robots and their measured results, and
[../docs/SYSTEM_README.md](../docs/SYSTEM_README.md) for the longer description.

The crack models used here are the project's **earlier DINOv2 models**. The final round's model is not yet in the base
station.

| folder | what it is | start here |
|---|---|---|
| `basestation/` | the base station: mapping and exploration, the inspection steps, the crack models (`vision/`), the AI mission coordinator ("brain", `brain.py`, `llm.py`), the safety rules, and the server the dashboard talks to | `server.py`, `tests/` |
| `dashboard/` | the rescue team's dashboard (React + TypeScript, Vite) | [dashboard/README.md](dashboard/README.md) |
| `testbed/` | the simulated world: a designed faculty building drawn by a ray-cast renderer with real crack photos placed in it as ground truth, the robot simulator, the scoring of a mission, and the Colab scripts that start the whole system on one GPU | [testbed/README.md](testbed/README.md), `testbed/colab/flat_bringup.sh` |
| `unreal/EQSim/Scripts/` | two small modules of the earlier Unreal version that the simulators still need: ground sampling (`terrain_sensor.py`) and contact limits (`contact_safety.py`) | |

## Run the small demo

A normal computer with Python 3 and Node is enough. Three robots explore a simulated street with five buildings and
the map grows on the dashboard. There are no camera images, no crack model and no AI brain in this mode.

```bash
pip install -r basestation/requirements.txt
cd basestation && EQ_DEMO=1 python server.py        # terminal 1, from this folder
cd dashboard && npm install && npm run dev          # terminal 2, from this folder
```

Open http://127.0.0.1:5173 and press **Start mission**.

The full system (camera images, crack model, brain) needs a GPU and files that are not public: see *Not included*.

## Keys

The base station reads its settings from environment variables only: `OPENROUTER_API_KEY` when it uses OpenRouter, or
`EQ_LLM_BASE` / `EQ_LLM_MODEL` for the local open model of the test bed (Qwen3-8B on vLLM). No key is in this
repository.

## Not included

* **Dashboard media** (`dashboard/public/data/`, about 73 MB of crack images and videos from DeepCrack and Wikimedia
  Commons). Its two credit files are kept and list every source and licence:
  [CREDITS.md](dashboard/public/data/CREDITS.md) and [video_alt/CREDITS.md](dashboard/public/data/video_alt/CREDITS.md).
* **Scene files, textures, the crack photos on the walls, the earlier models and the recorded missions.** The Colab
  scripts in `testbed/colab/` read them from the project's working Drive folder, "Crack Robot Test Bench", which is
  not public. The scripts show how the demo was run; they do not run for an outside reader.
* The 3D assets and most scripts of the earlier Unreal / Blender version, and the dashboard's `node_modules/` and
  builds.

## Tests

From this folder, after `pip install -r basestation/requirements.txt`:

```bash
python -m unittest basestation/tests/test_taxonomy.py basestation/tests/test_inspection.py \
                   basestation/tests/test_operations.py basestation/tests/test_openrouter.py
npm --prefix dashboard install && npm --prefix dashboard test
```

31 Python tests and 11 dashboard tests; all passed on 26 Dec 2026. In the other four Python files, some tests need
scripts of the Unreal / Blender version that are not included, so `test_exploration.py` (7 of 8 tests pass) and
`test_navigation_policy.py` (16 of 19) run only in part, and `test_contact_safety.py` and `test_scene_export.py` do not
run.
