"""Make the 2D-mode test building: a designed floor plan instead of a 3D reconstruction.

    python make_building.py OUT_DIR

A one-storey faculty building (36 x 20 m, ceiling 3.2 m): an entrance hall with a column grid and downstand beams, a
3 m corridor, seven rooms (classrooms, a lab, offices) with doors and furniture. Everything is an axis-aligned box, so
the floor plan, the LiDAR and every camera image come from the same exact geometry (flat_render.py).

Writes OUT_DIR/building.json (boxes with materials), occupancy.npz (0.1 m floor plan), scene.json (spawn poses).
The crack photos are placed afterwards on the surfaces the cameras can see (place_panels_view.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

W, D, H = 36.0, 20.0, 3.2          # footprint x, y and ceiling height (m)
EXT, INT = 0.3, 0.2                # wall thicknesses
DOOR_H = 2.1
boxes = []


def box(x0, x1, y0, y1, z0, z1, mat, kind):
    boxes.append(dict(lo=[round(min(x0, x1), 3), round(min(y0, y1), 3), round(z0, 3)],
                      hi=[round(max(x0, x1), 3), round(max(y0, y1), 3), round(z1, 3)], mat=mat, kind=kind))


def wall(a, b, fixed, along='x', t=INT, doors=(), mat='plaster', kind='wall'):
    """Wall from a to b along x (at y = fixed) or along y (at x = fixed), with doors given as (centre, width)."""
    cuts = sorted((c - w / 2, c + w / 2) for c, w in doors)
    pos, spans = a, []
    for c0, c1 in cuts:
        spans.append((pos, c0))
        pos = c1
    spans.append((pos, b))
    for s0, s1 in spans:
        if s1 - s0 > 0.01:
            if along == 'x':
                box(s0, s1, fixed - t / 2, fixed + t / 2, 0, H, mat, kind)
            else:
                box(fixed - t / 2, fixed + t / 2, s0, s1, 0, H, mat, kind)
    for c0, c1 in cuts:                                   # lintel over each door
        if along == 'x':
            box(c0, c1, fixed - t / 2, fixed + t / 2, DOOR_H, H, mat, 'lintel')
        else:
            box(fixed - t / 2, fixed + t / 2, c0, c1, DOOR_H, H, mat, 'lintel')


def column(x, y, s=0.5):
    box(x - s / 2, x + s / 2, y - s / 2, y + s / 2, 0, H, 'concrete', 'column')


def desk(x, y, w=1.4, d=0.7, rot=False):
    if rot:
        w, d = d, w
    box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, 0, 0.75, 'wood', 'furniture')


def build():
    # exterior
    wall(0, W, EXT / 2, 'x', EXT, mat='plaster_ext')
    wall(0, W, D - EXT / 2, 'x', EXT, mat='plaster_ext')
    wall(0, D, EXT / 2, 'y', EXT, doors=[(10.0, 2.4)], mat='plaster_ext')          # main entrance (closed glass doors below)
    box(0.05, 0.25, 8.8, 11.2, 0, 2.6, 'glass', 'door')
    wall(0, D, W - EXT / 2, 'y', EXT, mat='plaster_ext')
    # entrance hall x 0..10: column grid + downstand beams
    for x in (3.5, 7.0):
        for y in (4.0, 8.0, 12.0, 16.0):
            column(x, y)
    for y in (4.0, 8.0, 12.0, 16.0):
        box(EXT, 10.0, y - 0.18, y + 0.18, 2.55, H, 'concrete', 'beam')
    for x in (3.5, 7.0):
        box(x - 0.18, x + 0.18, EXT, D - EXT, 2.55, H, 'concrete', 'beam')
    box(1.2, 3.0, 13.2, 14.0, 0, 1.05, 'wood', 'furniture')                        # reception counter
    box(5.0, 6.4, 17.6, 18.2, 0, 0.45, 'wood', 'furniture')                        # benches
    box(5.0, 6.4, 1.8, 2.4, 0, 0.45, 'wood', 'furniture')
    # hall / wing walls at x = 10 (corridor opening y 8.5..11.5)
    wall(EXT, 8.5, 10.0, 'y', INT, doors=[(4.5, 1.6)])
    wall(11.5, D - EXT, 10.0, 'y', INT, doors=[(15.5, 1.6)])
    # corridor y 8.5..11.5, x 10..36
    south_rooms = [(10.0, 18.5), (18.5, 27.0), (27.0, W)]
    north_rooms = [(10.0, 16.0), (16.0, 24.0), (24.0, 30.0), (30.0, W)]
    wall(10.0, W, 8.5, 'x', INT, doors=[((a + b) / 2, 1.6) for a, b in south_rooms])
    wall(10.0, W, 11.5, 'x', INT, doors=[((a + b) / 2, 1.6) for a, b in north_rooms])
    for x, _ in south_rooms[1:]:
        wall(EXT, 8.5, x, 'y')
    for x, _ in north_rooms[1:]:
        wall(11.5, D - EXT, x, 'y')
    for x in (18.5, 27.0):                                                          # columns in the corridor walls
        column(x, 8.5, 0.55)
        column(x, 11.5, 0.55)
    for x in (13.0, 21.0, 24.0, 30.0, 33.0):
        box(x - 0.15, x + 0.15, 8.5, 11.5, 2.75, H, 'concrete', 'beam')             # corridor cross beams
    # furniture: classrooms (desk rows), lab (benches), offices
    for x in (12.2, 14.4, 16.6):
        for y in (2.2, 4.2, 6.2):
            desk(x, y, 1.2, 0.6)
    for y in (2.4, 5.6):
        box(20.0, 25.5, y - 0.4, y + 0.4, 0, 0.9, 'wood', 'furniture')               # lab benches
    for x in (29.0, 31.4, 33.8):
        for y in (2.4, 5.6):
            desk(x, y, 1.2, 0.6)
    for x0, x1 in north_rooms:
        desk(x0 + 1.4, D - 1.4, 1.4, 0.7)
        desk(x1 - 1.4, 14.0, 0.7, 1.4)


def occupancy(out):
    res = 0.1
    nx, ny = int(round(W / res)), int(round(D / res))
    floor = np.ones((ny, nx), bool)
    low = np.zeros((ny, nx), bool)
    high = np.zeros((ny, nx), bool)
    xs = (np.arange(nx) + 0.5) * res
    ys = (np.arange(ny) + 0.5) * res
    for b in boxes:
        (x0, y0, z0), (x1, y1, z1) = b['lo'], b['hi']
        if z0 > 0.5:                                          # beams and lintels: above the robots
            continue
        m = (ys[:, None] >= y0) & (ys[:, None] <= y1) & (xs[None, :] >= x0) & (xs[None, :] <= x1)
        (high if z1 > 1.8 else low)[m] = True
    np.savez_compressed(out / 'occupancy.npz', floor=floor, low=low, high=high, x0=0.0, y0=0.0, res=res)
    return floor & ~low & ~high


def surface_points(out, n=40000, seed=0):
    """Random points on the visible surfaces (box faces, floor, ceiling): crack-free close-up targets for the gate fit."""
    rng = np.random.default_rng(seed)
    pts = []
    for b in boxes:
        lo, hi = np.array(b['lo']), np.array(b['hi'])
        for _ in range(max(4, int(np.prod(np.sort(hi - lo)[1:]) * 6))):
            p = rng.uniform(lo, hi)
            ax = rng.integers(3)
            p[ax] = lo[ax] if rng.random() < 0.5 else hi[ax]
            pts.append(p)
    pts = np.array(pts)
    k = min(len(pts), n // 2)
    pts = pts[rng.choice(len(pts), k, replace=False)]
    flat = rng.uniform([0, 0, 0], [W, D, 0], (n // 4, 3))
    ceil = flat.copy(); ceil[:, 2] = H
    flat[:, 0] = rng.uniform(0, W, len(flat)); ceil[:, 0] = rng.uniform(0, W, len(ceil))
    np.save(out / 'surface_points.npy', np.concatenate([pts, flat, ceil]).astype(np.float32))


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    build()
    free = occupancy(out)
    surface_points(out)
    (out / 'building.json').write_text(json.dumps(dict(size=[W, D, H], boxes=boxes), indent=0))
    meta = dict(name='Faculty building (designed 2D plan)', credit='Designed floor plan (this project)', licence='-',
                source='testbed/make_building.py', to_world=np.eye(4).tolist(), ceiling_m=H,
                spawn=[[1.6, 9.2, 0.0], [1.6, 10.8, 0.0], [2.6, 10.0, 0.0]])
    (out / 'scene.json').write_text(json.dumps(meta, indent=1))
    print(f'{len(boxes)} boxes; free floor {free.mean() * W * D:.0f} m2 of {W * D:.0f} m2')


if __name__ == '__main__':
    main()
