# Dalkılıç — exploration of an unknown environment

> **Read this first.** This document was written for the laptop version of the system, which ran in Unreal Engine.
> Most scripts and folders it names for that version (`start_all.sh`, `start_dashboard.sh`, `environment/`, `launcher/`,
> `tools/`, `models/` and most of `unreal/`) are **not in this repository**. Paths such as `basestation/` and `dashboard/`
> are under `../system/`. What can be run from here:
>
> * the small sensor demo on a normal computer (section [Start](#start) below);
> * the full 2D test bench on a Colab GPU, `../system/testbed/colab/flat_bringup.sh`, for people who have the project's
>   working Drive folder with the scene files, crack photos and earlier models.
>
> For a short and current description, with the measured results, read [robots.md](robots.md). The crack models described
> here are the earlier DINOv2 ones, not the final round's model.

The active application has been redesigned around observed geometry. The robots
and team start without a building list, room inventory, floor totals, floor plans,
damage catalogue, stair routes, or total mapped-area denominator.

## Version 2 (November 2026): District V2, WebRTC video, local crack model

`./start_all.sh` now starts District V2 when its map is built (`EQ_WORLD=v1` keeps the first world).

| Part | What changed | Where |
| --- | --- | --- |
| Environment | Seeded generator of earthquake-damaged RC districts with catalogued crack decals; one command builds a new one | `environment/v2/README.md`, `tools/build_district.sh` |
| Live video | Unreal Pixel Streaming (WebRTC) straight from the GPU to the browser, about 50-60 fps at 1280x720; the base station relays only signalling. The old capture stream remains as "Capture" quality | `basestation/signalling.py`, `dashboard/src/explorer/stream.ts`, `launcher/launch_linux.py` |
| Vision | The team's own crack networks run locally (GPU, about 50-150 ms per frame). No image is sent to an API. Grad-CAM attention is stored with every observation | `basestation/perception.py`, `basestation/vision/`, `models/crack/README.md` |
| Checks | Leaderboard reproduction on real photos, paired-render evaluation in the simulator, mission smoke test, stream probe | `tools/eval_crack_model.py`, `tools/eval_district.py`, `tools/mission_smoke.py`, `tools/webrtc_probe.py` |

Settings: `EQ_DISTRICT`, `EQ_WORLD`, `EQ_STREAM=webrtc|mjpeg`, `EQ_STREAM_CODEC=VP8|H264`, `EQ_STREAM_RES`,
`EQ_INSPECT_INTERVAL`, `EQ_VISION_GATE`, `EQ_VISION_DEVICE`. Stop a running simulator with `tools/sim_stop.sh`.

Known limits: VP8 is encoded on the CPU because a second NVENC session fails on this driver (H264 serves only
the first viewer of an Unreal session). The streamed window keeps a 32 px editor toolbar that the dashboard crops.
The OpenRouter key is now used only by the optional exploration coordinator, never for images.

## Version 2.1 (November 2026): inspection while driving, AI coordinator with a real job

| Part | What changed | Where |
| --- | --- | --- |
| Camera | Each robot has a mast-top pan-tilt-zoom head (1.1 m). About once per second it takes a wide 768x432 frame towards the LiDAR walls no camera has inspected yet, with a 16x9 depth grid. The crack gate nominates regions; the depth grid gives their 3D surface point; the head zooms on it (640x640, framed 1.1-3 m like an inspection photo). The close-up confirms and classifies. Robots never stop for photos. | `basestation/inspection.py`, `eq_bridge.ptz()` |
| Coverage | Camera-inspected surface (0.4 m voxels, wall / ceiling / floor) is tracked; the planner prefers frontiers near uninspected walls; the map shows inspected walls | `inspection.Coverage`, `exploration.unseen_walls` |
| Findings | Placed at the surface point, with the wide frame as context, camera distance and number of views; repeat views of one crack are fused | `server.add_visual`, `server.fuse` |
| Coordinator | DeepSeek V4.1 Flash (OpenRouter) every 25 s sets priorities only: a focus sector per robot (soft planner bonus for 60 s), findings to re-inspect from another robot, operator-requested actions, a status line, chat answers and an end-of-mission report. Every decision is validated and counted; a deterministic rule takes over without a key or on errors | `basestation/brain.py`, dashboard tab "Coordinator" |
| Crack model | Fine-tuned with the robots' own close-ups rendered in training districts (district_a, district_c); tested on district_b and on the frozen real photos | `models/crack/README.md`, `tools/render_ptz.sh`, `tools/eval_ptz.py` |
| Measurement | One command measures a whole mission against the private crack catalogue (precision, cracks found, labels, coordinator use, RAM/GPU) | `tools/mission_eval.py` |
| Resources | The dashboard System tab shows RAM, GPU memory and station memory every 5 s | `server.resources` |

## Start

Small sensor demo (simulated sensors on a street with five buildings; no Unreal, no GPU, no camera images and no AI
calls). It needs Python 3 and Node. From `../system/`:

```bash
pip install -r basestation/requirements.txt
cd basestation && EQ_DEMO=1 python server.py        # terminal 1: base station on port 8765
cd dashboard && npm install && npm run dev          # terminal 2: dashboard on port 5173
```

Open http://127.0.0.1:5173/. Choose **Start mission** to move the robots.
The local sensor scan at the start is permitted initial evidence, not a preloaded map.

Full Unreal mode used `start_all.sh`, with the engine path and the API key in an ignored `.env` file. It cannot be
started from this repository.

## Information boundary

- `basestation/exploration.py`: sparse traversable graph and occupancy layers,
  created exclusively from received local terrain edges, LiDAR scans and poses.
- `basestation/server.py`: robot state, frontier assignment, observed-graph routing,
  optional AI, camera capture and team review. It never loads `world.json`.
- `basestation/brain.py`: coordinator. It reads an observed summary (8 m sectors with frontiers, uninspected
  walls and findings) and returns validated priorities that only bias the local planner. No building/floor plan,
  image or crack catalogue is supplied.
- `basestation/demo_sensor.py`: **private simulator adapter**, the only operational
  Python component permitted to load scene geometry for the lightweight demo.
  Geometry is used to generate local scans, ground supports and collision checks;
  it is never serialized as a map or task list for the controller.
- `unreal/EQSim/Scripts/terrain_sensor.py`: local sampling algorithm shared by
  the offline adapter and Unreal collision-ray adapter. It has no scene catalogue.
- `unreal/EQSim/Scripts/eq_bridge.py`: actual simulator LiDAR/camera/local terrain
  sensing and path execution. Connection/heartbeat loss clears motion.
- `dashboard/src/explorer/`: client renders only the server's observed cells,
  robot poses and findings. The compiled browser bundle contains no world export.

A local terrain sensor is an explicit simulation abstraction: within a 2.8 m radius,
it samples ground supports and checks clearance along short edges. The controller
learns traversable height changes from those observations instead of receiving
exported stair paths. This is not a trained stair detector or proof of physical
stair-climbing ability. The Unreal adapter implements local collision rays; the controller receives no scene identities from it. Full Unreal integration
validation is recorded separately from the offline checks below.

## Map and exploration semantics

Walls and free space appear only after sensor observations. Robot poses still come
from simulator truth; this is not SLAM. The mapping grid is 0.2 m. Traversable graph
spacing is 0.4 m with cardinal and diagonal, collision-checked edges; routes use only observed connected edges with bounded height steps.
Blocked edges are removed for a 20-second cooldown before fresh local sensing may restore them; the failed goal is also excluded for 30 seconds. This allows recovery from transient obstacles without immediately retrying the same blocked edge.

Maps use observed elevation bands relative to the first measured robot height.
The default view projects **All heights**. Individual sensor height slices are named **Launch height · 0 m** and **+X m above launch**; they are not identified building floors. Robot markers remain visible at every height, with height labels. Overlapping markers separate with leader lines, and offscreen/stale robots retain indicators. No room
or building segmentation is claimed. A floor surface or wall behind an obstacle
cannot appear until it has been sensed. The current sparse angular LiDAR can leave
unobserved gaps; its idealized sensor model is a research assumption.

The display reports square metres of observed free cells, not a percentage of the
unknown world. This sums observed elevation bands and is not a unique 3D surface
area measurement. When no reachable frontier remains, the robot reports that fact;
it does not mark unseen buildings/floors complete or claim the entire world is mapped.
Unreachable spaces and limitations of the sensor/controller remain possible.

## Operations dashboard and video

The central workspace supports Split, Camera, and Map views. Select a robot in the
fleet or camera header, expand its camera fullscreen, or choose Fast (480×270),
Balanced (640×360), or Inspection HD (1280×720). The camera HUD reports measured delivery
rate and frame age; simulation FPS is reported separately from Unreal ticks.

Video uses a multipart JPEG stream independent of telemetry. Only cameras with an
active viewer are requested. Each robot has at most one outstanding live capture;
slow clients receive the latest frame rather than a growing frame queue. Closing
the camera/map-only view or hiding the browser releases the stream subscription.
The Unreal bridge queues asynchronous JPEG export with a synchronous PNG fallback
if that API is unavailable. Actual rate depends on GPU/render and sensor load.
Balanced targets up to 5 requests/s; this is not a guarantee of 5 delivered fps.
Unreal's editor render rate is capped at 30 FPS, with reduced shadows and viewport
screen percentage to leave resources for robot cameras and local sensors.

Telemetry is published at 4 Hz, while shared map snapshots are capped at 1 Hz.
The browser caches the occupancy raster between map updates and draws robot poses
on top. Observed area, odometry, scans, simulation FPS, findings, and AI counters
are real measurements. Battery/signal/total-room estimates are not fabricated.

Per-robot controls include pause, explicit resume, stop, return over an observed
route, travel speed limit (0.2–3.0 m/s), and a Go to map tool. Destinations must
connect to the observed traversal graph; stopped robots require explicit resume.
Analyze frame requests one image analysis; the System tab toggles automatic
analysis (30-second interval per exploring robot) and shows successes/failures and
coordinator fallbacks. Findings keep the approved four-attribute taxonomy and the
single-team Confirm/Dismiss review flow. Export mission saves the current observed
map, telemetry, findings, labels, and activity as JSON.

## Exploration policy, deployment limit, and simulated battery

The local planner ranks reachable terrain frontiers using unexplored surface,
unmapped occupancy around the view, observed nearby structure, opposing observed walls (an opening/enclosure cue),
travel cost, prior traversal, current heading, soft per-robot search sectors, and teammate goal reservations.
Launch orientation provides a soft search direction, with penalties for unlimited
lateral/backward wandering. These are observation-based heuristics, not trained
building recognition or a claim of globally optimal exploration. The optional
AI coordinator sees only an observed sector summary; its focus is a soft score bonus (16 points, fading over
12 m, 60 s) and it cannot interrupt an executing route or release a stopped robot.

The operator search radius defaults to 80 m from launch and is adjustable from
20 to 200 m in System. This is a deployment constraint, not the environment's
true boundary or known building extent. Autonomous goals/manual destinations
outside it are rejected, and a robot outside it returns over observed edges.
Expand it to survey a larger deployment area. No total-coverage claim follows
from exhausting reachable frontiers inside the radius.

Terrain sampling uses cached local collision rays on a 0.25-second round robin
(about one update per moving robot every 0.75 seconds), with a 2.8 m lookahead.
Straight, collinear graph edges are combined; corners and height transitions
remain. The default simulation speed limit is 2 m/s, adjustable up to 3 m/s.
The engine caps grades at 0.55 m/s; the planner also limits speed near structures to 1.2 m/s.
The follower tracks segment geometry and uses a 5 mm waypoint tolerance. Planning and motion use the same nine-point support footprint and a chassis/mast volume sweep. A fitted support plane needs distributed contacts surrounding the robot centre; a single high rubble hit cannot lift it.
Terrain edges and movement also share `motion_safety.supported_segment`: support
is sampled at intervals of at most 10 cm, and body volume sweeps follow the measured
surface height. An absent support, excessive step, blocked body, or mismatched
endpoint rejects the segment. Terrain edges must validate in both directions
before entering the undirected return graph. Execution places the robot at its
measured support height without interpolating through an obstacle. This remains
a contact-constrained kinematic simulator; articulated suspension, wheel traction and rigid-body dynamics are not simulated.

Stall detection measures accumulated movement rather than comparing each pose
increment to an 8 cm threshold. Repeated blocks within a metre trigger recorded
route recovery even when the coarse graph still advertises candidates. Retry
backoff grows to four seconds. A recovery trail is consumed only when telemetry
confirms progress; a blocked recovery clears its active flag and resumes pose
recording. This prevents failed commands from destroying the only return trail.
Block reasons are recorded in Activity and robot telemetry. When no reachable frontier remains locally, a robot can retrace up to 1.8 m of its recorded traversed path at 0.6 m/s and resample; this recovery cannot release pause/stop and remains subject to live collision checks. Initial collision overlaps block clearance
queries, and nearby collision-checked terrain anchors handle rounding next to walls. The shared graph can use a currently validated local anchor instead of snapping to an isolated nearest node. Repeated support measurements at the same XY within 12 cm reuse one node so floating-point differences at height-bin boundaries cannot split a flat floor. Occupied LiDAR endpoints win over free-ray votes within the same scan, preserving thin walls and doorway edges.

Battery percentages are explicitly simulated. Each robot starts with a 240 Wh
budget. Consumption is 24 W + 60 × speed² W, with an optional ascent term in the
model. A stationary robot at launch in standby charges at 120 W. A 20% reserve
triggers observed-route return; depletion stops motion. These are configurable
research assumptions in `basestation/battery.py`, not hardware measurements or
validated predictions of a physical robot's endurance.

## Evidence markers and damage heatmap

Click a map evidence marker to open its photo/approved labels. Overlapping
observations offer a photo list. Since version 2.1 a finding made during a mission is placed at the surface point
estimated from the camera's depth grid (`positionType: surface_point`). When no surface point is available, the marker
shows where the camera was (`recording_pose`). In the measured test-bench mission 64% of the seen cracks were located
within 1 m (see [robots.md](robots.md)).

Damage heatmap is optional and uses Low/Medium/High visual assessments near
the positions of the findings, within 2.5 m. It paints only observed free cells on the relevant
height slice, never crosses a known wall/unobserved gap, and uses the strongest
local contribution rather than accumulating Low findings into High. Unknown and
dismissed observations contribute no heat; uncolored means unassessed, not safe.
This is a qualitative evidence-proximity view, not a structural hazard field or
an engineering safety determination. Pending AI findings remain distinguishable
in the review queue.

## Team review

One team reviews each finding directly: **Confirm**, **Dismiss**, an optional note,
and editable labels. There is no separate engineer account or escalation workflow.
Capture metadata is collapsed by default; long safety explanations are not shown
in the review flow. Exports retain the distinction between visual observations
and structural safety conclusions.

Approved labels are defined once in `dashboard/src/sim/taxonomy.json` and validated
by `basestation/taxonomy.py`. Unknown remains an approved label when the observation
is unclear. Example photos have no approved annotations or model inference, so
initial fields display **Not labeled**. Examples are opened deliberately from the
menu; they are never fabricated mission findings. Example review is temporary
browser state and is not included in mission exports.

Live model findings use the four approved attributes. Team changes retain the
original model attributes in `modelAssessment`. Each finding stores whether its map position is an estimated
surface point or only the camera's recording pose.

## Validation

The tests that run from this repository are listed in `../system/README.md`. The others need the Unreal scripts. For the
dashboard, from `../system/`:

```bash
npm --prefix dashboard install
npm --prefix dashboard test
npm --prefix dashboard run build
```

Tests exercise blank initial state, absence of privileged scene imports, bounded
local observations, observed-route connectivity, blocked-edge rejection, dynamic
height layers, a closed-loop hidden ramp, stopped-state ownership and taxonomy.

An offline three-robot run expanded from 381 to about 2,988 m² of observed cells in
six simulated minutes. A separate scene-sensor staircase probe reached support
height 5.945 m by exploring locally sampled edges; the probe preferred higher
frontiers specifically to exercise the sensing path. These are functional checks,
not full-scene completion, accuracy or optimization benchmarks.


## Full environment launch (Unreal version, not in this repository)

The Unreal bridge resets the three robot actors at a shared launch site at the
start of a new simulator run, rather than resuming editor-saved actor positions.
The simulator's default launch coordinates are (-34, 0) with lateral robot spacing;
`EQ_START_X` and `EQ_START_Y` can override the site. This is initialization of the
simulation, not a building/floor plan supplied to the exploration controller.

## Rebuilt inspection environment (Unreal version, not in this repository)

The replacement map is `/Game/Maps/RealisticStreet`; the earlier `/Game/Maps/Street`
is retained. The rebuilt scene uses detailed credited vehicle models, scanned
plaster/concrete/masonry PBR surfaces, edge bevels, exposed reinforcement and
recessed crack normals. Sources and modifications are documented in
`environment/references/README.md` and the dashboard scene credits. The scene
is reference-led synthetic content, not a reconstruction of a surveyed building.

For this RTX 4050 laptop, source scans are retained at 4K and the exported
textures are capped at 2K. Opaque/masked meshes have at most 32 material sections
and use Nanite; translucent glass is separate. Exact triangle collision is
retained on solid meshes. Glass, foliage and crack overlays have no collision.

It was rebuilt with these commands, kept here as a record:

```bash
python environment/scripts/fetch_realism_assets.py
blender -b --python environment/scripts/build_realistic_world.py
blender -b environment/blend/earthquake_realistic.blend --python environment/scripts/refine_realistic_scene.py
EQ_EXPORT_DIR="$PWD/environment/export/realistic" blender -b environment/blend/earthquake_realistic.blend --python environment/scripts/export_unreal.py
python environment/scripts/budget_gltf_textures.py environment/export/realistic
python environment/scripts/add_crack_normals_gltf.py
python environment/scripts/prepare_gltf_meshes.py
# Back up/remove runtime/realistic-import-{state,finished}.json for a fresh import.
bash launcher/import_realistic_scene.sh
```

The importer checkpoints saved chunks and uses one editor process per chunk,
then composes the final map. This prevents previous chunks and new import buffers
from accumulating together. Recomposition replaces actors rather than duplicating
them. Normal launching was `bash start_all.sh`. `EQ_RENDER_QUALITY=balanced`
reduces render resolution/effects; the default `high` targets 30 engine fps.
Camera delivery fps is measured separately and depends on capture/readback cost.
Unreal renders offscreen by default so the dashboard camera is the working view.
Set `EQ_EDITOR_VISIBLE=1` when the editor window is needed for scene authoring.

Locomotion limits: 20 cm local steps, 35° support-plane slope, 1.2 m/s² acceleration,
1.5 m/s² braking, reduced speed on grades, checked turning clearance and 1.05 m
inter-robot spacing. An operator reset is accepted only on supported clear geometry.
These limits improve contact consistency; they do not establish physical wheel-leg
climbing capability. The engine audit `unreal/EQSim/Scripts/validate_scene_contacts.py`
probes vehicle/column collision and samples two minutes of actual robot poses.
Its private geometry catalogue is used only by the evaluator.

Collision precision is verified from built mesh data, rather than inferred from
settings: Nanite fallback target is explicitly Percent Triangles at 100%, applied
through `StaticMeshEditorSubsystem.set_nanite_settings(..., apply_changes=True)`.
The asset report checks fallback triangle counts against Nanite source counts.
`launcher/repair_realistic_collision.sh` resumes correction of older imported
assets one mesh per editor process. The current map also restores missing robot
material packages from the complete saved material sets.

Robot cameras explicitly enable Lumen GI/reflections and persistent render state.
Mesh distance fields are enabled for software Lumen, following Epic's documentation:
https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-global-illumination-and-reflections-in-unreal-engine
Camera-specific override rationale: https://issues.unrealengine.com/issue/UE-258312
The offscreen editor viewport stops continuous rendering, while its streaming
view follows the selected camera. JPEG encoding is dispatched asynchronously;
GPU readback remains a potential frame-time cost. Two shader compiler workers
on the configured 20-thread laptop bound startup memory; these settings can be
retuned on a higher-memory workstation.
