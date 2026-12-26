"""Colab: turn a capture (COLMAP poses + mesh) and its trained splat into a test bench scene folder.

    python build_scene.py CAPTURE_DIR OUT_DIR --name NAME --credit TEXT --licence TEXT --source URL [--ckpt PATH]

Steps (all measured from the data, written to OUT_DIR/build_report.json):
  1. up direction: mean camera up vector (COLMAP y points down), refined with the mesh's near-horizontal surfaces;
  2. floor and ceiling heights: area peaks of upward / downward facing mesh triangles along up;
  3. metric scale: floor-to-ceiling taken as 2.6 m unless the capture is already metric (2.2-3.4 units);
  4. horizontal rotation: dominant wall direction aligned with the x axis;
  5. floor plan (0.1 m cells) from points sampled on the mesh: floor (|z| < 0.08 m, facing up), low obstacles
     (0.12-1.2 m), walls (1.8-2.3 m); spawn poses in the largest free area;
  6. splat.pt copied from the gsplat checkpoint (COLMAP frame) with to_world.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy import ndimage


def read_images_bin(path):
    out = []
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack('<idddddddi', f.read(64))
            name = b''
            while (c := f.read(1)) != b'\x00':
                name += c
            n2 = struct.unpack('<Q', f.read(8))[0]
            f.read(24 * n2)
            R = trimesh.transformations.quaternion_matrix([qw, qx, qy, qz])[:3, :3]
            out.append((name.decode(), R, np.array([tx, ty, tz])))
    return out


def unit(v):
    return v / np.linalg.norm(v)


def peak(values, weights, lo, hi, bins=400):
    h, e = np.histogram(values, bins=bins, range=(lo, hi), weights=weights)
    h = ndimage.gaussian_filter1d(h.astype(float), 1.5)
    i = int(h.argmax())
    return float((e[i] + e[i + 1]) / 2), h, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('capture')
    ap.add_argument('out')
    ap.add_argument('--name', required=True)
    ap.add_argument('--credit', required=True)
    ap.add_argument('--licence', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--ckpt')
    ap.add_argument('--ceiling', type=float, default=2.6)
    ap.add_argument('--res', type=float, default=0.1)
    a = ap.parse_args()
    cap, out = Path(a.capture), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {}

    ims = read_images_bin(cap / 'colmap/sparse/0/images.bin')
    centers = np.array([-R.T @ t for _, R, t in ims])
    ups = np.array([-R.T @ np.array([0, 1.0, 0]) for _, R, _ in ims])
    up = unit(ups.mean(0))
    rep['cameras'] = len(ims)
    rep['camera_up_agreement'] = float(np.mean(ups @ up))

    mesh = trimesh.load(cap / 'mesh.obj', force='mesh', process=False)
    V, F = mesh.vertices.view(np.ndarray), mesh.faces.view(np.ndarray)
    rep['mesh'] = dict(vertices=len(V), faces=len(F))
    # is the mesh in the COLMAP frame? camera centres must sit inside its bounding box
    lo, hi = V.min(0), V.max(0)
    inside = np.all((centers > lo - 0.5) & (centers < hi + 0.5), axis=1).mean()
    rep['cameras_inside_mesh_bbox'] = float(inside)
    if inside < 0.9:
        raise SystemExit(f'mesh and COLMAP frames differ (only {inside:.0%} of cameras inside the mesh box): {json.dumps(rep)}')

    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(nrm, axis=1) / 2
    ok = area > 0
    nrm[ok] /= (2 * area[ok])[:, None]
    cen = tri.mean(1)
    # refine up with near-horizontal surfaces (floor facing up, ceiling facing down)
    for _ in range(2):
        d = nrm @ up
        horiz = np.abs(d) > np.cos(np.radians(20))
        up = unit(((nrm[horiz] * np.sign(d[horiz])[:, None]) * area[horiz, None]).sum(0))
    h_all = cen @ up
    cam_h = centers @ up
    floor_tris = (nrm @ up) > 0.95
    ceil_tris = (nrm @ up) < -0.95
    lo_h, hi_h = np.percentile(h_all, 0.5), np.percentile(h_all, 99.5)
    below = floor_tris & (h_all < np.median(cam_h))
    floor_h, _, _ = peak(h_all[below], area[below], lo_h, hi_h)
    above = ceil_tris & (h_all > np.median(cam_h))
    ceil_h, _, _ = peak(h_all[above], area[above], lo_h, hi_h) if above.any() else (None, None, None)
    height_units = (ceil_h - floor_h) if ceil_h is not None else None
    if height_units and 2.2 <= height_units <= 3.4:
        scale = 1.0
    elif height_units:
        scale = a.ceiling / height_units
    else:
        scale = 1.5 / float(np.median(cam_h - floor_h))
    rep.update(up=up.tolist(), floor_units=floor_h, ceiling_units=ceil_h, floor_to_ceiling_units=height_units, scale=scale,
               camera_height_m=float(np.median(cam_h - floor_h) * scale))

    # horizontal axes: dominant wall direction
    wall = np.abs(nrm @ up) < 0.1
    ref = unit(np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0]))
    ref2 = np.cross(up, ref)
    ang = np.arctan2(nrm[wall] @ ref2, nrm[wall] @ ref) % (np.pi / 2)
    hist, edges = np.histogram(ang, bins=180, range=(0, np.pi / 2), weights=area[wall])
    hist = ndimage.gaussian_filter1d(np.concatenate([hist, hist, hist]).astype(float), 2)[180:360]
    theta = float((edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2)
    ex = unit(math.cos(theta) * ref + math.sin(theta) * ref2)
    ey = np.cross(up, ex)
    Rw = np.stack([ex, ey, up])                                   # rows: world axes in the splat frame
    origin = centers.mean(0)
    origin = origin - (origin @ up - floor_h) * up                # on the floor below the cameras' centroid
    T = np.eye(4)
    T[:3, :3] = scale * Rw
    T[:3, 3] = -scale * Rw @ origin
    rep['wall_angle_deg'] = math.degrees(theta)

    # floor plan from points sampled on the mesh surface (area-weighted), in world metres
    pts, fidx = trimesh.sample.sample_surface(mesh, 8_000_000)
    P = (T[:3, :3] @ pts.T).T + T[:3, 3]
    up_n = nrm[fidx] @ up
    x0, y0 = P[:, 0].min() - 0.5, P[:, 1].min() - 0.5
    W, H = int((P[:, 0].max() + 0.5 - x0) / a.res) + 1, int((P[:, 1].max() + 0.5 - y0) / a.res) + 1
    ix, iy = ((P[:, 0] - x0) / a.res).astype(int), ((P[:, 1] - y0) / a.res).astype(int)

    def grid(mask, min_count):
        g = np.zeros((H, W), np.int32)
        np.add.at(g, (iy[mask], ix[mask]), 1)
        return g >= min_count
    floor = grid((np.abs(P[:, 2]) < 0.08) & (up_n > 0.9), 3)
    low = grid((P[:, 2] > 0.12) & (P[:, 2] < 1.2), 4)
    high = grid((P[:, 2] > 1.8) & (P[:, 2] < 2.3), 4)
    floor = ndimage.binary_closing(floor, iterations=2) | floor
    free = floor & ~ndimage.binary_dilation(low | high, iterations=2)
    lab, n = ndimage.label(free)
    sizes = ndimage.sum(free, lab, range(1, n + 1))
    big = lab == (int(np.argmax(sizes)) + 1)
    rep['free_area_m2'] = float(big.sum() * a.res ** 2)
    rep['grid'] = [H, W]
    # spawn: the most open cells of the largest free area (distance transform), at least 1.2 m apart
    dist = ndimage.distance_transform_edt(big)
    order = np.argsort(-dist.ravel())
    spawn = []
    for k in order:
        j, i = divmod(int(k), W)
        x, y = x0 + (i + 0.5) * a.res, y0 + (j + 0.5) * a.res
        if all(math.hypot(x - s[0], y - s[1]) > 1.2 for s in spawn):
            spawn.append([round(x, 2), round(y, 2), 0.0])
        if len(spawn) == 3:
            break
    np.savez_compressed(out / 'occupancy.npz', floor=floor, low=low, high=high, x0=x0, y0=y0, res=a.res)
    np.save(out / 'surface_points.npy', np.concatenate([P[::4], nrm[fidx][::4] @ Rw.T], 1).astype(np.float32))

    if a.ckpt:
        ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        torch.save({'splats': {k: v for k, v in ck['splats'].items()}}, out / 'splat.pt')
        rep['gaussians'] = int(ck['splats']['means'].shape[0])
    meta = dict(name=a.name, credit=a.credit, licence=a.licence, source=a.source, to_world=T.tolist(), spawn=spawn,
                ceiling_m=(ceil_h - floor_h) * scale if ceil_h is not None else None)
    (out / 'scene.json').write_text(json.dumps(meta, indent=1))
    (out / 'build_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    try:
        from PIL import Image
        img = np.zeros((H, W, 3), np.uint8)
        img[floor] = (200, 200, 200)
        img[free & big] = (255, 255, 255)
        img[low] = (230, 140, 60)
        img[high] = (40, 40, 40)
        for s in spawn:
            i, j = int((s[0] - x0) / a.res), int((s[1] - y0) / a.res)
            img[max(0, j - 2):j + 3, max(0, i - 2):i + 3] = (220, 30, 30)
        Image.fromarray(img[::-1]).resize((W * 4, H * 4), Image.NEAREST).save(out / 'floorplan.png')
    except Exception as e:  # noqa
        print('floorplan image failed', e)


if __name__ == '__main__':
    main()
