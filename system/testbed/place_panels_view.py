"""Colab: mount crack photographs on surfaces the robots' cameras can actually see (works for any reconstruction).

    python place_panels_view.py SCENE_DIR PACK_DIR --set test|fit [--count 227] [--seed 0] [--name FILE]

From random robot poses on reachable floor (camera 1.1 m), the splat is rendered with depth; a random pixel's
surface patch (about 0.8 x 0.8 m around it, from the depth map) is plane-fitted. Accepted: flat (residual < 4 cm),
2-8 m away, and either vertical (walls, column faces; centre 0.6-2.0 m high, beams 2.0-3.5 m) or a ceiling (slabs).
Panels are 1.0 m on the long side (0.6 m on narrow column faces), >= 1.6 m apart, 1.5 cm in front of the surface.
Writes SCENE_DIR/anchors.json (test) or anchors_fit.json (fit), same format as place_panels.py.
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene import Scene, intrinsics  # noqa: E402
from render import Renderer          # noqa: E402

ELEMENTS, RISKS = ['wall', 'beam', 'slab', 'column'], ['low', 'medium', 'high']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene'); ap.add_argument('pack')
    ap.add_argument('--set', choices=['test', 'fit'], default='test')
    ap.add_argument('--count', type=int, default=227)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name')
    ap.add_argument('--tries', type=int, default=60, help='candidate patches per photo')
    ap.add_argument('--flat', type=float, default=0.04, help='max plane residual (m); rough damaged walls need more')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    scene_dir = Path(a.scene); pack = Path(a.pack)
    sc = Scene(scene_dir); sc.anchors = []
    ren = Renderer(sc)
    g = sc.grid
    free = ~g.solid
    lab, _ = ndimage.label(free)
    sx, sy = sc.meta['spawn'][0][:2]
    si, sj = g.ij(sx, sy)
    reach = np.argwhere(lab == lab[sj, si])
    W, H, FOV = 320, 180, 78.0
    K = intrinsics(FOV, W, H)

    def candidate(kind):
        j, i = reach[rng.integers(len(reach))]
        cam = np.array([g.x0 + (i + 0.5) * g.res, g.y0 + (j + 0.5) * g.res, 1.1])
        yaw = rng.uniform(-180, 180)
        pitch = rng.uniform(50, 80) if kind == 'slab' else rng.uniform(-5, 25)
        Rwc, _ = sc.viewmat(cam, yaw, pitch)
        _, depth, alpha, _ = ren.render(cam, yaw, pitch, FOV, W, H, panels=False)
        u, v = int(rng.uniform(0.2, 0.8) * W), int(rng.uniform(0.2, 0.8) * H)
        z = float(depth[v, u])
        if not (math.isfinite(z) and 2.0 < z < 8.0 and alpha[v, u] > 0.95):
            return None
        r = max(3, int(K[0, 0] * 0.4 / z))
        ys, xs = np.mgrid[max(0, v - r):min(H, v + r + 1), max(0, u - r):min(W, u + r + 1)]
        zz = depth[ys, xs]
        ok = np.isfinite(zz) & (alpha[ys, xs] > 0.9)
        if ok.mean() < 0.9:
            return None
        rays = np.stack([(xs[ok] + 0.5 - K[0, 2]) / K[0, 0], (ys[ok] + 0.5 - K[1, 2]) / K[1, 1], np.ones(ok.sum())], -1)
        Pc = rays * zz[ok][:, None]
        Pw = cam + Pc @ Rwc                        # camera -> world (rows of Rwc are the camera axes)
        c = Pw.mean(0)
        _, s, vt = np.linalg.svd(Pw - c, full_matrices=False)
        n = vt[2]
        if np.dot(n, cam - c) < 0:
            n = -n
        resid = float(np.std((Pw - c) @ n))
        if resid > a.flat:
            return None
        if kind == 'slab':
            if n[2] > -0.85 or c[2] < 2.2:
                return None
        else:
            if abs(n[2]) > 0.25:
                return None
            n = n.copy(); n[2] = 0; n /= np.linalg.norm(n)
            lo, hi = (2.0, 3.5) if kind == 'beam' else (0.6, 2.0)
            if not lo <= c[2] <= hi:
                return None
        width = float(np.ptp((Pw - c) @ (np.cross([0, 0, 1.0], n) if kind != 'slab' else np.array([1.0, 0, 0]))))
        return c + n * 0.015, n, width

    t = pd.read_csv(pack / 'table.csv', keep_default_na=False)
    photos = t[t.role.isin(['real_test', 'student_test'])] if a.set == 'test' else t[(t.src == 'real') & (t.role == 'train')]
    photos = photos.sample(frac=1.0, random_state=a.seed).iloc[:a.count]
    (scene_dir / 'photos').mkdir(exist_ok=True)
    panels, used = [], []
    for k, row in enumerate(photos.itertuples()):
        element = ELEMENTS[int(row.el)]
        spot = None
        for _ in range(a.tries):
            spot = candidate(element)
            if spot is not None and all(np.linalg.norm(spot[0] - q) > 1.6 for q in used):
                break
            spot = None
        if spot is None:
            continue
        c, n, width = spot
        used.append(c)
        src = pack / row.rel
        dst = f'photos/{a.set}_v{a.seed}_{k:03d}{src.suffix}'
        shutil.copy(src, scene_dir / dst)
        w, h = Image.open(src).size
        long = 0.6 if element == 'column' else 1.0
        pw, ph = (long, long * h / w) if w >= h else (long * w / h, long)
        if element == 'slab':
            right, upv = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        else:
            right = np.cross(np.array([0, 0, 1.0]), n); right /= np.linalg.norm(right); upv = np.array([0, 0, 1.0])
        corners = [c - right * pw / 2 + upv * ph / 2, c + right * pw / 2 + upv * ph / 2, c + right * pw / 2 - upv * ph / 2, c - right * pw / 2 - upv * ph / 2]
        panels.append(dict(id=f'{a.set}-v{a.seed}-{k:03d}', photo=dst, source=row.rel, role=row.role, element=element, risk=RISKS[int(row.rk)],
                           center=[round(float(x), 4) for x in c], normal=[round(float(x), 4) for x in n],
                           corners=[[round(float(x), 4) for x in q] for q in corners], size=[round(pw, 3), round(ph, 3)]))
    name = a.name or ('anchors.json' if a.set == 'test' else 'anchors_fit.json')
    (scene_dir / name).write_text(json.dumps(panels, indent=1))
    print(f'{len(panels)} panels placed of {len(photos)} photos ({a.set}) -> {name}; by element',
          pd.Series([p['element'] for p in panels]).value_counts().to_dict())


if __name__ == '__main__':
    main()
