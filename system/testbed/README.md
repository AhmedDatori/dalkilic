# Real-to-sim test bench (Google Colab)

> **What an outside reader can run.** The scripts here read the scene files, textures, crack photos and earlier models
> from the project's working Drive folder ("Crack Robot Test Bench"), which is not public, so
> they do not start without that folder. The small demo in [../README.md](../README.md) runs without them. The results of
> the measured mission are in [../../docs/robots.md](../../docs/robots.md).

There are two kinds of building:

* **the designed faculty building** (`make_building.py`, `flat_render.py`): the one shown to the professors on 3 Dec 2026 and
  used for the measured mission `flat_run2`. Start: `colab/flat_bringup.sh`, or the notebook `colab/Run_Demo_2D.ipynb`;
* **real buildings rebuilt from photos or video** (3D Gaussian Splatting): an earlier trial, described below.

## Real building reconstructions

The whole robot system without Unreal: the robots drive through a **real building reconstruction** (3D Gaussian
Splatting of a public capture), their cameras see images rendered from it, and **real held-out crack photographs**
are mounted on its walls as ground truth. Everything runs on one Colab GPU; the dashboard is published with a
Cloudflare quick tunnel.

```
Colab GPU VM
  vLLM :8000            Qwen3-8B (open weights, Apache-2.0): the mission coordinator ("brain")
  basestation :8765     planner, mapping, PTZ inspection, crack models, coordinator, dashboard (:5173)
  testbed/world.py      stands in for Unreal on the simulator link :7777 (same messages as eq_bridge.py)
  cloudflared           https://<random>.trycloudflare.com -> :5173
```

| Part | What it does | File |
| --- | --- | --- |
| Scene | Capture (COLMAP poses + mesh) -> metric, gravity-aligned world; floor plan (floor / obstacles / walls, 0.1 m) | `build_scene.py` |
| Splat | gsplat reference trainer on Colab, exported into the scene folder | `colab/train_splat_default.sh`, `export_splat.py` |
| Crack panels | Team test (55) + student test (172) photos on flat walls / ceiling by element; >= 1.6 m apart | `place_panels.py` |
| Renderer | gsplat render + panels composited with a depth test and wall lighting; metric depth | `render.py` |
| World | Kinematic robots on the floor plan, 120-ray LiDAR, terrain graph, live / scan (with 16x9 depth) / zoom frames | `world.py` |
| Vision | Scene gate (crack nomination) + CrackNet v3 with retrieval memory on close-ups | `basestation/vision/v3.py` |
| Brain | Local open-weights model; every decision stored with input, reasoning, output, token probabilities, validation | `basestation/llm.py`, `brain.py`, dashboard `/?view=inspector` |
| Scoring | Findings vs hidden panels: recall, false alarms, element / risk accuracy and macro F1, per photo source | `score.py` |
| Component test | Paired renders (with / without panels) for the gate fit and the two-stage evaluation | `render_views.py` (the evaluation script `tools/eval_ptz.py` is not in this repository) |

## Run it (demo day)

With access to the working Drive folder: open `colab/Run_Test_Bench.ipynb` in Colab, pick an A100 (or L4) runtime, run the cells, choose
`apartment` or `factory`. `colab/bringup.sh` does the rest (installs, Qwen3-8B, station, world, tunnel) and prints
the public link. Keep the tab open: Colab stops idle runtimes and the link changes with each runtime.

## Scenes and credits

* **Apartment** (intact) - Meta Reality Labs Research, *Eyeful Tower* dataset, MIT licence
  (https://github.com/facebookresearch/EyefulTower). COLMAP export + Metashape mesh; metric (ceiling 3.0 m).
  Splat: gsplat default strategy, 30k steps, 1.2 M Gaussians, PSNR 29.5 / SSIM 0.90.
* **Abandoned factory** (damaged) - Drozwik Drones, *Abandoned Goodyear Factory (Urban Exploring) - Bowmanville,
  Ontario, Canada (01-03)*, Wikimedia Commons, CC BY 3.0. 839 frames at 2 fps -> COLMAP (all 839 registered) ->
  splat (1.7 M Gaussians, PSNR 21.9); metric scale from Depth Anything V2 (metric indoor) against rendered depth;
  floor plan from the splat (`build_scene_splat.py`), panels placed from rendered views (`place_panels_view.py`).

## Pipeline for a new building

1. Poses: `colab/sfm.py` (video frames) or a dataset's COLMAP export.
2. Splat: `colab/train_splat_default.sh SCENE` (gsplat `default` strategy; the MCMC run diverged on these captures).
3. Scene: `build_scene.py` (with a mesh) or `build_scene_splat.py` (splat only) + `export_splat.py`.
4. Panels: `place_panels.py` / `place_panels_view.py`, then `validate_panels.py` (render check: on a visible surface).
5. Gate: `colab/fit_gate.sh SCENE NAME` (team training photos + crack-free views; held-out panels scored once).

## Honest limits

* Robots move kinematically on a floor plan (no physics). LiDAR is a 2D ray cast on the floor plan.
* The crack photos are flat panels on the reconstruction, lit to match the wall; they are real photographs of real
  damage, but they are not geometry of the building.
* Splat quality falls off where the capture cameras did not go.
