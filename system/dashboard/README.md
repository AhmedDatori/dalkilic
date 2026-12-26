# The dashboard

The rescue team's screen: a live map, the robots' cameras, the cracks they found and the decisions of the AI brain.
It is a React + TypeScript page (Vite) and a **client of the base station**: it draws only what the base station sends
and holds no map of its own.

## Run it

The base station must be running first (from `../basestation/`): `EQ_DEMO=1 python server.py` starts it in the small demo
mode, without cameras and without a GPU. Then, in this folder:

```bash
npm install
npm run dev
```

On Windows, `start-dashboard.bat` does the same. Open http://127.0.0.1:5173 and press **Start mission**. The brain
inspector is the same address with `/?view=inspector`; it shows decisions only when an AI model is connected.

`npm test` runs the 11 tests, `npm run build` writes the finished page to `dist/`. With `EQ_SERVE_DASHBOARD=1` the base
station serves that build itself on port 5173.

## What is on the screen

* **Map:** only observed space is drawn; what no sensor has seen stays empty. Drag to pan, scroll to zoom, choose a
  height, send a robot to a point, switch on the damage heatmap. Uncoloured means "not assessed", not "safe".
* **Robot camera:** live video of the selected robot, with speed and frame age. It needs a world that sends camera
  images, so it is empty in the small demo.
* **Findings:** each crack with its photo, the labels, the model's confidence and its place on the map. The team
  confirms, corrects or dismisses it and can add a note.
* **Coordinator:** the AI brain's current priorities, its recent decisions, a chat with it, and the mission report.
* **System:** search radius, computer resources, camera and model counters.
* **Robot controls:** pause, resume, stop, return to start and a speed limit. The simulated battery is marked as
  simulated.
* **Export mission** saves the observed map, findings, labels and activity as JSON.

## Code map

| file | what it does |
|---|---|
| `src/main.tsx` | starts the dashboard, or the brain inspector for `?view=inspector` |
| `src/explorer/App.tsx` | the dashboard: connection to the base station, map, camera, findings, coordinator and system tabs |
| `src/explorer/Inspector.tsx` | the brain inspector: model card, input, reasoning, answer, token probabilities |
| `src/explorer/client.ts` | types of the messages from the base station, colours and small helpers |
| `src/explorer/mapModel.ts` | map logic without drawing: markers, grouping of findings, damage heatmap |
| `src/explorer/stream.ts` | WebRTC video from the Unreal version |
| `src/sim/taxonomy.json`, `taxonomy.ts`, `types.ts` | the labels of a finding and its types, shared with the base station |
| `src/data/world.json` | the street with five buildings of the small demo. Only the simulator reads it (`../basestation/demo_sensor.py`); the dashboard does not |
| `tools/build_world_json.py` | how `world.json` was made from the Blender world, which is not included |
| `tests/` | tests of the map logic and the labels |

## Media

`public/data/` held example photos and videos from DeepCrack and Wikimedia Commons. The media files are not in this
repository, so the menu entry **Review example photo** only shows a message that it could not be loaded. The credit lists
are kept: [public/data/CREDITS.md](public/data/CREDITS.md) and
[public/data/video_alt/CREDITS.md](public/data/video_alt/CREDITS.md). The credits of the 3D scene are in
[public/scene-credits.html](public/scene-credits.html).
