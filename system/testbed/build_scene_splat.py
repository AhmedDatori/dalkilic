"""Colab: build a test bench scene from a trained splat alone (captures without a mesh, e.g. drone video).

    python build_scene_splat.py CKPT DATA_DIR OUT_DIR --name NAME --credit TEXT --licence TEXT --source URL

The splat was trained with gsplat's world normalisation, so Gaussians and cameras share the normalised frame.
  up        mean camera up vector, refined with flat Gaussians facing up/down
  floor     lowest strong peak of up-facing flat Gaussians below the cameras
  scale     metric: Depth Anything V2 (metric, indoor) on training views vs the splat's rendered depth, median ratio
  plan      floor / obstacle (0.12-1.2 m) / wall (1.8-2.3 m) cells from opaque, small Gaussians (0.1 m grid)
Writes scene.json, occupancy.npz, surface_points.npy (points + normals for place_panels.py), splat.pt, build_report.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, '/content/gsplat/examples')


def unit(v):
    return v / np.linalg.norm(v)


def quat_to_R(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--name', required=True); ap.add_argument('--credit', required=True)
    ap.add_argument('--licence', required=True); ap.add_argument('--source', required=True)
    ap.add_argument('--res', type=float, default=0.1)
    ap.add_argument('--scale-views', type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = {}
    from datasets.colmap import Parser
    parser = Parser(a.data, factor=1, normalize=True, test_every=50)
    c2w = parser.camtoworlds                                   # normalised frame
    centers = c2w[:, :3, 3]
    up = unit((-c2w[:, :3, 1]).mean(0))
    rep['cameras'] = len(c2w); rep['camera_up_agreement'] = float(np.mean((-c2w[:, :3, 1]) @ up))
    s = torch.load(a.ckpt, map_location='cpu', weights_only=False)['splats']
    means = s['means'].numpy(); op = torch.sigmoid(s['opacities']).numpy(); sc = np.exp(s['scales'].numpy())
    q = s['quats'].numpy(); q = q / np.linalg.norm(q, axis=1, keepdims=True)
    R = quat_to_R(q)
    k = sc.argmin(1)
    nrm = R[np.arange(len(R)), :, k]                           # axis of the smallest scale = surface normal
    flat = (sc.min(1) < 0.25 * np.sort(sc, 1)[:, 1]) & (op > 0.5)
    for _ in range(2):
        d = nrm[flat] @ up
        hz = np.abs(d) > math.cos(math.radians(20))
        up = unit((nrm[flat][hz] * np.sign(d[hz])[:, None]).sum(0))
    h = means @ up
    cam_h = centers @ up
    upf = flat & (np.abs(nrm @ up) > 0.9) & (h < np.percentile(cam_h, 50))
    hist, e = np.histogram(h[upf], bins=300)
    hist = ndimage.gaussian_filter1d(hist.astype(float), 2)
    peaks = [i for i in range(1, len(hist) - 1) if hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] > 0.3 * hist.max()]
    floor_h = float((e[peaks[0]] + e[peaks[0] + 1]) / 2) if peaks else float(np.percentile(h[upf], 2))
    rep['floor_units'] = floor_h

    # metric scale: Depth Anything V2 (metric indoor) vs rendered splat depth on training views
    from gsplat import rasterization
    from transformers import pipeline
    from PIL import Image
    dev = 'cuda'
    G = dict(means=s['means'].to(dev), quats=torch.nn.functional.normalize(s['quats'].to(dev), dim=-1), scales=torch.exp(s['scales'].to(dev)),
             opacities=torch.sigmoid(s['opacities'].to(dev)), colors=torch.cat([s['sh0'], s['shN'].float()], 1).to(dev))
    est = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf', device=0)
    ratios = []
    idx = np.linspace(0, len(c2w) - 1, a.scale_views).astype(int)
    for i in idx:
        cid = parser.camera_ids[i]
        K = parser.Ks_dict[cid].copy(); W, H = parser.imsize_dict[cid]
        img = Image.open(parser.image_paths[i]).convert('RGB')
        sx = img.size[0] / W; K[:2] *= sx; W, H = img.size
        viewmat = torch.tensor(np.linalg.inv(c2w[i]), dtype=torch.float32, device=dev)[None]
        r, al, _ = rasterization(G['means'], G['quats'], G['scales'], G['opacities'], G['colors'], viewmat,
                                 torch.tensor(K, dtype=torch.float32, device=dev)[None], W, H, sh_degree=3, render_mode='ED')
        dsplat = r[0, ..., 0].cpu().numpy(); al = al[0, ..., 0].cpu().numpy()
        pdp = est(img)['predicted_depth']
        dm = pdp.squeeze().float().cpu().numpy() if hasattr(pdp, 'cpu') else np.asarray(pdp, dtype=np.float32)
        dm = np.asarray(Image.fromarray(dm.astype(np.float32)).resize((W, H), Image.BILINEAR))
        ok = (al > 0.95) & (dsplat > 1e-3) & (dm > 0.3) & (dm < 20)
        if ok.sum() > 1000:
            ratios.append(float(np.median(dm[ok] / dsplat[ok])))
    scale = float(np.median(ratios))
    rep['scale_ratios'] = [round(x, 3) for x in ratios]; rep['scale'] = scale
    rep['scale_spread'] = float(np.percentile(ratios, 75) / np.percentile(ratios, 25))
    rep['camera_height_m'] = float(np.median(cam_h - floor_h) * scale)

    # horizontal axes: dominant wall direction
    wall = flat & (np.abs(nrm @ up) < 0.1)
    ref = unit(np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])); ref2 = np.cross(up, ref)
    ang = np.arctan2(nrm[wall] @ ref2, nrm[wall] @ ref) % (np.pi / 2)
    hh, ee = np.histogram(ang, bins=180, range=(0, np.pi / 2))
    hh = ndimage.gaussian_filter1d(np.concatenate([hh, hh, hh]).astype(float), 2)[180:360]
    theta = float((ee[hh.argmax()] + ee[hh.argmax() + 1]) / 2)
    ex = unit(math.cos(theta) * ref + math.sin(theta) * ref2); ey = np.cross(up, ex)
    Rw = np.stack([ex, ey, up])
    origin = centers.mean(0); origin = origin - (origin @ up - floor_h) * up
    T = np.eye(4); T[:3, :3] = scale * Rw; T[:3, 3] = -scale * Rw @ origin

    keep = (op > 0.5) & (sc.max(1) * scale < 0.3)
    P = (T[:3, :3] @ means[keep].T).T + T[:3, 3]
    N = nrm[keep] @ Rw.T
    x0, y0 = np.percentile(P[:, 0], 0.5) - 0.5, np.percentile(P[:, 1], 0.5) - 0.5
    x1, y1 = np.percentile(P[:, 0], 99.5) + 0.5, np.percentile(P[:, 1], 99.5) + 0.5
    W_, H_ = int((x1 - x0) / a.res) + 1, int((y1 - y0) / a.res) + 1
    inb = (P[:, 0] >= x0) & (P[:, 0] < x1) & (P[:, 1] >= y0) & (P[:, 1] < y1)
    ix, iy = ((P[:, 0] - x0) / a.res).astype(int), ((P[:, 1] - y0) / a.res).astype(int)

    def grid(mask, n):
        g = np.zeros((H_, W_), np.int32); m = mask & inb
        np.add.at(g, (iy[m], ix[m]), 1)
        return g >= n
    # rubble-covered floors are rough: any reconstructed surface within 30 cm of the floor level counts as floor
    floor = grid(np.abs(P[:, 2]) < 0.3, 2)
    floor = ndimage.binary_fill_holes(ndimage.binary_closing(floor, iterations=4)) | floor
    low = grid((P[:, 2] > 0.35) & (P[:, 2] < 1.2), 6)            # dense only: debris piles, machines, railings
    high = grid((P[:, 2] > 1.8) & (P[:, 2] < 2.6), 6)
    free = floor & ~ndimage.binary_dilation(low | high, iterations=2)
    lab, n = ndimage.label(free)
    sizes = ndimage.sum(free, lab, range(1, n + 1))
    big = lab == (int(np.argmax(sizes)) + 1)
    rep['free_area_m2'] = float(big.sum() * a.res ** 2); rep['grid'] = [H_, W_]
    dist = ndimage.distance_transform_edt(big)
    spawn = []
    for kk in np.argsort(-dist.ravel()):
        j, i = divmod(int(kk), W_)
        x, y = x0 + (i + 0.5) * a.res, y0 + (j + 0.5) * a.res
        if all(math.hypot(x - s_[0], y - s_[1]) > 1.5 for s_ in spawn):
            spawn.append([round(x, 2), round(y, 2), 0.0])
        if len(spawn) == 3:
            break
    np.savez_compressed(out / 'occupancy.npz', floor=floor, low=low, high=high, x0=x0, y0=y0, res=a.res)
    np.save(out / 'surface_points.npy', np.concatenate([P, N], 1).astype(np.float32))
    torch.save({'splats': {k_: (v.half() if k_ == 'shN' else v) for k_, v in s.items()}}, out / 'splat.pt')
    ceil = None
    dn = (N[:, 2] < -0.9) & (P[:, 2] > 2.0)
    if dn.sum() > 100:
        ceil = float(np.percentile(P[dn, 2], 20))
    meta = dict(name=a.name, credit=a.credit, licence=a.licence, source=a.source, to_world=T.tolist(), spawn=spawn, ceiling_m=ceil)
    (out / 'scene.json').write_text(json.dumps(meta, indent=1))
    (out / 'build_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k_: v for k_, v in rep.items() if k_ != 'scale_ratios'}, indent=1))
    from PIL import Image as I
    img = np.zeros((H_, W_, 3), np.uint8); img[floor] = (200, 200, 200); img[free & big] = (255, 255, 255)
    img[low] = (230, 140, 60); img[high] = (40, 40, 40)
    for s_ in spawn:
        i, j = int((s_[0] - x0) / a.res), int((s_[1] - y0) / a.res); img[max(0, j - 2):j + 3, max(0, i - 2):i + 3] = (220, 30, 30)
    I.fromarray(img[::-1]).resize((W_ * 3, H_ * 3), I.NEAREST).save(out / 'floorplan.png')


if __name__ == '__main__':
    main()
