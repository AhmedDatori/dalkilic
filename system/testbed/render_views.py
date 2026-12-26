"""Colab: paired renders of the crack panels for tools/eval_ptz.py (gate fit on `fit` panels, component test on `test` panels).

    python render_views.py SCENE_DIR ANCHORS_JSON NAME [--per-panel 2] [--seed 0]

For every panel: close-ups (640x640, framed like the robot's zoom: 1.4 m field at 1.2-3 m) and wide frames
(768x432, 78 deg, 2-6 m, panel off-centre up to 25 deg), each rendered with and without the panels, from free floor at
the robot's camera height (1.1 m) with a clear line of sight. Writes runtime/v2/eval/NAME/{pos,neg}/ID.png + views.json,
the layout tools/eval_ptz.py reads (pixel difference of a pair = exact crack mask).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scene import Scene      # noqa: E402
from render import Renderer  # noqa: E402

ROOT = HERE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene')
    ap.add_argument('anchors')
    ap.add_argument('name')
    ap.add_argument('--per-panel', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--roam', type=int, default=0, help='extra crack-free robot views (random pose, wide 768x432)')
    ap.add_argument('--zoomneg', type=int, default=0, help='extra crack-free close-ups of random wall points (640x640)')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    scene = Scene(a.scene)
    scene.anchors = json.loads(Path(a.anchors).read_text())
    ren = Renderer(scene)
    out = ROOT / 'runtime/v2/eval' / a.name
    (out / 'pos').mkdir(parents=True, exist_ok=True)
    (out / 'neg').mkdir(parents=True, exist_ok=True)
    g = scene.grid
    views = []
    for p in scene.anchors:
        c, n = np.array(p['center']), np.array(p['normal'])
        horiz = n.copy()
        horiz[2] = 0
        ceiling = np.linalg.norm(horiz) < 0.5
        for kind, (lo, hi) in (('zoom', (1.2, 3.0)), ('wide', (2.0, 6.0))):
            made = 0
            for _ in range(60):
                if made >= a.per_panel:
                    break
                d = rng.uniform(lo, hi)
                if ceiling:
                    ang = rng.uniform(0, 2 * math.pi)
                    off = np.array([math.cos(ang), math.sin(ang), 0]) * min(d, 2.0)
                else:
                    ang = math.atan2(horiz[1], horiz[0]) + rng.uniform(-0.6, 0.6)
                    off = np.array([math.cos(ang), math.sin(ang), 0]) * d
                cam = np.array([c[0] + off[0], c[1] + off[1], 1.1])
                if g.blocked(cam[0], cam[1]) or not g.clear((cam[0], cam[1]), (cam[0] + 0.01, cam[1]), 0.22):
                    continue
                to = c - cam
                dist = float(np.linalg.norm(to))
                yaw = math.degrees(math.atan2(to[1], to[0]))
                pitch = math.degrees(math.atan2(to[2], math.hypot(to[0], to[1])))
                if kind == 'zoom':
                    fov, w, h = max(8.0, min(70.0, math.degrees(2 * math.atan(1.4 / 2 / dist)))), 640, 640
                else:
                    yaw += rng.uniform(-25, 25)
                    pitch = max(-30, min(70, pitch + rng.uniform(-8, 8)))
                    fov, w, h = 78.0, 768, 432
                rgb, depth, alpha, shown = ren.render(cam, yaw, pitch, fov, w, h, panels=True)
                if not any(s['id'] == p['id'] for s in shown):
                    continue                                   # hidden behind something from here
                neg, _, _, _ = ren.render(cam, yaw, pitch, fov, w, h, panels=False)
                if alpha.mean() < 0.85:
                    continue                                   # looking at holes in the reconstruction
                vid = f"{p['id']}_{kind}_{made}"
                Image.fromarray(rgb).save(out / 'pos' / f'{vid}.png')
                Image.fromarray(neg).save(out / 'neg' / f'{vid}.png')
                views.append(dict(id=vid, view=kind, crack=True, panel=p['id'], element=p['element'], risk=p['risk'],
                                  distance=round(dist, 2), source=p['source'], role=p['role']))
                made += 1
    # crack-free views: random robot poses (wide) and close-ups of random reconstructed surfaces, no panel in view
    free = np.argwhere(~g.solid)
    S = np.load(Path(a.scene) / 'surface_points.npy')
    k = 0
    while k < a.roam + a.zoomneg:
        j, i = free[rng.integers(len(free))]
        cam = np.array([g.x0 + (i + 0.5) * g.res, g.y0 + (j + 0.5) * g.res, 1.1])
        if not g.clear((cam[0], cam[1]), (cam[0] + 0.01, cam[1]), 0.22):
            continue
        if k < a.roam:
            kind, yaw, pitch, fov, w, h = 'roam', rng.uniform(-180, 180), rng.uniform(-10, 35), 78.0, 768, 432
        else:
            q = S[rng.integers(len(S)), :3]
            to = q - cam
            dist = float(np.linalg.norm(to))
            if not 1.0 < dist < 4.0:
                continue
            kind, yaw, pitch = 'zoom', math.degrees(math.atan2(to[1], to[0])), math.degrees(math.atan2(to[2], math.hypot(to[0], to[1])))
            fov, w, h = max(8.0, min(70.0, math.degrees(2 * math.atan(1.4 / 2 / dist)))), 640, 640
        rgb, depth, alpha, shown = ren.render(cam, yaw, pitch, fov, w, h, panels=True)
        if shown or alpha.mean() < 0.85:
            continue
        vid = f'neg_{kind}_{k}'
        Image.fromarray(rgb).save(out / 'pos' / f'{vid}.png')
        Image.fromarray(rgb).save(out / 'neg' / f'{vid}.png')
        views.append(dict(id=vid, view=kind, crack=False))
        k += 1
    (out / 'views.json').write_text(json.dumps(dict(scene=scene.meta['name'], views=views), indent=1))
    print(f'{len(views)} paired views ({sum(v["view"] == "zoom" for v in views)} zoom) for {len(scene.anchors)} panels -> {out}')


if __name__ == '__main__':
    main()
