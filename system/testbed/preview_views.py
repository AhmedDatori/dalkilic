"""Colab: preview images of a scene (camera views + floor plan with the crack panels), for checking a build by eye.

    python preview_views.py SCENE_DIR OUT_DIR
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene import Scene      # noqa: E402
from render import Renderer  # noqa: E402

scene_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
sc = Scene(scene_dir)
ren = Renderer(sc)
views = [((1.6, 10.0), 0, -4), ((8.5, 3.0), 135, 0), ((12.0, 10.0), 0, -4), ((22.0, 4.0), 160, 5), ((14.0, 15.5), 60, 5),
         ((5.2, 6.0), 90, 30), ((34.0, 10.0), 180, -4), ((31.0, 4.5), 0, 0)]
for k, ((x, y), yaw, pitch) in enumerate(views):
    rgb, depth, alpha, shown = ren.render(np.array([x, y, 1.1]), yaw, pitch, 78, 960, 540)
    Image.fromarray(rgb).save(out / f'view_{k}.jpg', quality=90)
    print(k, ren.ms, 'ms', len(shown), 'panels visible')
# zoom close-up of the first few panels, like the robot's PTZ
for k, p in enumerate(sc.anchors[:6]):
    c, n = np.array(p['center']), np.array(p['normal'])
    cam = c + n * 2.0
    cam[2] = 1.1 if abs(n[2]) < 0.5 else 1.1
    if abs(n[2]) > 0.5:
        cam = np.array([c[0] + 1.0, c[1], 1.1])
    d = c - cam
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    fov = math.degrees(2 * math.atan(1.4 / 2 / np.linalg.norm(d)))
    rgb, *_ = ren.render(cam, yaw, pitch, fov, 640, 640)
    Image.fromarray(rgb).save(out / f'zoom_{k}_{p["element"]}_{p["risk"]}.jpg', quality=90)
# floor plan with panels
g = sc.grid
s = 8
img = np.full((g.h, g.w, 3), 238, np.uint8)
img[g.low] = (176, 150, 120)
img[g.high] = (60, 64, 72)
im = Image.fromarray(np.repeat(np.repeat(img, s, 0), s, 1)[::-1].copy())
dr = ImageDraw.Draw(im)
colors = dict(wall=(220, 60, 60), column=(60, 120, 220), beam=(230, 150, 30), slab=(140, 70, 200))
for p in sc.anchors:
    x, y = p['center'][0], p['center'][1]
    px, py = (x - g.x0) / g.res * s, (g.h - (y - g.y0) / g.res) * s
    dr.ellipse([px - 6, py - 6, px + 6, py + 6], fill=colors.get(p['element'], (0, 0, 0)))
for x, y, _ in sc.meta['spawn']:
    px, py = (x - g.x0) / g.res * s, (g.h - (y - g.y0) / g.res) * s
    dr.rectangle([px - 7, py - 7, px + 7, py + 7], fill=(20, 160, 80))
im.save(out / 'plan.png')
print('panels', len(sc.anchors), json.dumps({e: sum(p['element'] == e for p in sc.anchors) for e in colors}))
