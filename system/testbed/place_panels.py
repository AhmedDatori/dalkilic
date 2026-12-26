"""Colab: mount crack photographs on the reconstructed building's walls and ceiling (the test bench ground truth).

    python place_panels.py SCENE_DIR PACK_DIR --set test|fit [--count 60] [--seed 0]

Photos: `test` = the frozen team test photos (55) + the student test photos (172); none was ever trained on.
        `fit`  = team training photos (for calibrating the crack gate on this scene; never used for scoring).
Placement by structural element: wall / column photos at 0.6-1.7 m on walls, beam photos high on walls (1.9-2.2 m),
slab photos on the ceiling. Candidate wall spots are LiDAR-visible wall cells next to free floor, checked flat on the
mesh (plane fit of the surface points within 0.45 m); panels are >= 1.6 m apart so each is a separate finding.
Each panel: 1.0 m on its long side, 1.5 cm in front of the surface. Writes SCENE_DIR/anchors.json + photos/.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

ELEMENTS, RISKS = ['wall', 'beam', 'slab', 'column'], ['low', 'medium', 'high']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene')
    ap.add_argument('pack')
    ap.add_argument('--set', choices=['test', 'fit'], default='test')
    ap.add_argument('--count', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', help='output file name inside SCENE_DIR (default anchors.json / anchors_fit.json)')
    ap.add_argument('--offset', type=int, default=0, help='start index into the shuffled photo list (to cover all photos over runs)')
    a = ap.parse_args()
    scene, pack = Path(a.scene), Path(a.pack)
    rng = np.random.default_rng(a.seed)
    g = np.load(scene / 'occupancy.npz')
    floor, low, high, x0, y0, res = g['floor'], g['low'], g['high'], float(g['x0']), float(g['y0']), float(g['res'])
    meta = json.loads((scene / 'scene.json').read_text())
    ceiling = meta.get('ceiling_m') or 2.6
    S = np.load(scene / 'surface_points.npy')
    P, N = S[:, :3].astype(np.float64), S[:, 3:].astype(np.float64)
    tree2 = cKDTree(P[:, :2])

    free = floor & ~ndimage.binary_dilation(low | high, iterations=2)
    lab, _ = ndimage.label(free)
    sx, sy = meta['spawn'][0][:2]
    reach = lab == lab[int((sy - y0) / res), int((sx - x0) / res)]
    near_free = ndimage.binary_dilation(reach, iterations=12)         # within 1.2 m of reachable floor (above furniture is fine)
    wall_cells = np.argwhere(high & near_free)
    rng.shuffle(wall_cells)

    def wall_spot(j, i, z):
        """A flat, vertical piece of wall around (x, y, z): the dominant horizontal surface normal of the nearby mesh
        points, the points that share it lie on one plane (residual < 3 cm), and reachable floor is in front of it."""
        x, y = x0 + (i + 0.5) * res, y0 + (j + 0.5) * res
        idx = tree2.query_ball_point([x, y], 0.4)
        if len(idx) < 30:
            stats['sparse'] += 1
            return None
        Q, NQ = P[idx], N[idx]
        keep = (np.abs(Q[:, 2] - z) < 0.5) & (np.abs(NQ[:, 2]) < 0.3)
        Q, NQ = Q[keep], NQ[keep]
        if len(Q) < 25:
            stats['sparse'] += 1
            return None
        ang = np.arctan2(NQ[:, 1], NQ[:, 0])
        hist, edges = np.histogram(ang, bins=36, range=(-np.pi, np.pi))
        a0 = (edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2
        same = np.abs(np.angle(np.exp(1j * (ang - a0)))) < np.radians(20)
        if same.sum() < 25 or same.mean() < 0.5:
            stats['mixed surfaces'] += 1
            return None
        n = np.array([math.cos(a0), math.sin(a0), 0.0])
        c = Q[same].mean(0)
        resid = (Q[same] - c) @ n
        if resid.std() > 0.03:
            stats['not flat'] += 1
            return None
        def faces(nv):
            for dd in np.arange(0.5, 2.6, 0.25):
                fi, fj = int((c[0] + nv[0] * dd - x0) / res), int((c[1] + nv[1] * dd - y0) / res)
                if 0 <= fj < reach.shape[0] and 0 <= fi < reach.shape[1] and reach[fj, fi]:
                    return True
            return False
        if not faces(n):
            stats['faces no floor'] += 1
            return None
        centre = np.array([c[0], c[1], z]) + n * (float(np.median(resid)) + 0.015)
        return centre, n

    def ceiling_spot():
        for _ in range(200):
            j, i = np.argwhere(reach)[rng.integers(reach.sum())]
            x, y = x0 + (i + 0.5) * res, y0 + (j + 0.5) * res
            idx = tree2.query_ball_point([x, y], 0.5)
            Q = P[idx]
            Q = Q[Q[:, 2] > ceiling - 0.4]
            if len(Q) < 40 or np.std(Q[:, 2]) > 0.05:
                continue
            return np.array([x, y, float(np.median(Q[:, 2])) - 0.015]), np.array([0, 0, -1.0])
        return None

    t = pd.read_csv(pack / 'table.csv', keep_default_na=False)
    if a.set == 'test':
        photos = t[t.role.isin(['real_test', 'student_test'])]
    else:
        photos = t[(t.src == 'real') & (t.role == 'train')]
    photos = photos.sample(frac=1.0, random_state=a.seed).iloc[a.offset:a.offset + a.count]
    (scene / 'photos').mkdir(exist_ok=True)
    from collections import Counter
    stats = Counter()
    panels, used = [], []
    for k, row in enumerate(photos.itertuples()):
        el, rk = int(row.el), int(row.rk)
        element = ELEMENTS[el]
        spot = None
        for _ in range(400 if element != 'slab' else 1):
            if element == 'slab':
                spot = ceiling_spot()
            else:
                if not len(wall_cells):
                    break
                j, i = wall_cells[rng.integers(len(wall_cells))]
                z = rng.uniform(1.9, min(2.3, ceiling - 0.4)) if element == 'beam' else rng.uniform(0.9, 1.8)
                spot = wall_spot(j, i, z)
            if spot is not None and all(np.linalg.norm(spot[0] - u) > 1.6 for u in used):
                break
            spot = None
        if spot is None:
            continue
        c, n = spot
        used.append(c)
        src = pack / row.rel
        dst = f'photos/{a.set}_{a.seed}_{k:03d}{src.suffix}'
        shutil.copy(src, scene / dst)
        w, h = Image.open(src).size
        long = 1.0
        pw, ph = (long, long * h / w) if w >= h else (long * w / h, long)
        if element == 'slab':
            right, upv = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        else:
            right = np.cross(np.array([0, 0, 1.0]), n)          # viewer looks along -n; right = forward x up = z x n
            right = right / np.linalg.norm(right)
            upv = np.array([0, 0, 1.0])
        corners = [c - right * pw / 2 + upv * ph / 2, c + right * pw / 2 + upv * ph / 2,
                   c + right * pw / 2 - upv * ph / 2, c - right * pw / 2 - upv * ph / 2]
        panels.append(dict(id=f'{a.set}-{a.seed}-{k:03d}', photo=dst, source=row.rel, role=row.role, element=element, risk=RISKS[rk],
                           center=[round(float(v), 4) for v in c], normal=[round(float(v), 4) for v in n],
                           corners=[[round(float(v), 4) for v in q] for q in corners], size=[round(pw, 3), round(ph, 3)]))
    (scene / (a.name or ('anchors.json' if a.set == 'test' else 'anchors_fit.json'))).write_text(json.dumps(panels, indent=1))
    by = pd.Series([p['element'] for p in panels]).value_counts().to_dict()
    print(f'{len(panels)} panels placed of {len(photos)} photos ({a.set}); by element {by}; wall cells {len(wall_cells)}; rejections {dict(stats)}')


if __name__ == '__main__':
    main()
