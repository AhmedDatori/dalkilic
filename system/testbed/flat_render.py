"""Camera images for the 2D-mode building (make_building.py): exact ray casting against its boxes, no reconstruction.

Same interface as render.SplatRenderer (render -> RGB, metric depth, opacity, panels shown; depth_rays), so the world
service, panel placement, panel validation and the gate fit run unchanged. Surfaces are textured with CC0 Poly Haven
scans (plaster, concrete, tiles, wood) and lit simply (ambient + one key light, contact shadows near walls and floor,
ceiling light panels); the crack photos are composited on top exactly as on the splat scenes.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from render import SplatRenderer
from scene import intrinsics

TEX_DIR = Path(os.environ.get('EQ_TEXTURES', Path(__file__).resolve().parent / 'textures'))
# material -> (texture file stem, metres per texture tile, tint)
MATERIALS = {
    'plaster':     ('painted_plaster_wall', 2.4, (1.00, 0.99, 0.96)),
    'plaster_ext': ('plastered_wall_03', 2.4, (0.97, 0.96, 0.93)),
    'concrete':    ('concrete_wall_007', 2.0, (1.0, 1.0, 1.0)),
    'wood':        ('plywood', 1.2, (1.0, 0.95, 0.88)),
    'glass':       (None, 1.0, (0.62, 0.72, 0.78)),
    'floor_tiles': ('large_grey_tiles', 2.4, (1.0, 1.0, 1.0)),
    'floor_room':  ('concrete_floor_01', 3.0, (1.0, 1.0, 1.0)),
    'ceiling':     (None, 1.0, (1.75, 1.75, 1.72)),
}
KEY = np.array([0.45, -0.30, 0.84]) / np.linalg.norm([0.45, -0.30, 0.84])


def _texture(stem, size=512):
    if stem is None:
        return None
    for name in (f'{stem}_diff_1k.jpg', f'{stem}_diff_2k.jpg', f'{stem}.jpg'):
        p = TEX_DIR / stem / name
        if p.exists():
            im = Image.open(p).convert('RGB').resize((size, size), Image.LANCZOS)
            a = np.asarray(im).astype(np.float32) / 255.0
            a = a / max(a.mean(), 1e-3) * 0.62                     # normalise brightness: tint sets the colour
            return np.clip(a, 0, 1.6)
    return None


class FlatRenderer(SplatRenderer):
    def __init__(self, scene, device=None):
        self.scene = scene
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        b = json.loads((scene.dir / 'building.json').read_text())
        self.size = b['size']
        self.boxes = b['boxes']
        self.lo = torch.tensor([x['lo'] for x in self.boxes], dtype=torch.float32, device=self.device)
        self.hi = torch.tensor([x['hi'] for x in self.boxes], dtype=torch.float32, device=self.device)
        names = list(MATERIALS)
        self.mat_index = torch.tensor([names.index(x['mat']) for x in self.boxes], device=self.device)
        self.mat_names = names
        self.tex = []
        for stem, scale, tint in MATERIALS.values():
            t = _texture(stem)
            arr = np.ones((4, 4, 3), np.float32) * 0.62 if t is None else t
            arr = arr * np.array(tint, np.float32)
            self.tex.append((torch.tensor(arr, device=self.device), scale))
        g = scene.grid                                             # distance to the nearest wall: contact shadow on the floor
        self.wall_dist = torch.tensor(ndimage.distance_transform_edt(~g.solid) * g.res, dtype=torch.float32, device=self.device)
        self.count = len(self.boxes)
        self.photos = {}
        self.ms = None
        self.rng = np.random.default_rng(0)

    def _floor_material(self, x, y):
        hall = (x < 10.0) | ((y > 8.5) & (y < 11.5))
        return torch.where(hall, self.mat_names.index('floor_tiles'), self.mat_names.index('floor_room'))

    def _sample(self, mat, u, v):
        out = torch.zeros(u.shape + (3,), device=self.device)
        for k, (tex, scale) in enumerate(self.tex):
            m = mat == k
            if not m.any():
                continue
            n = tex.shape[0]
            iu = ((u[m] / scale) % 1.0 * n).long().clamp(0, n - 1)
            iv = ((v[m] / scale) % 1.0 * n).long().clamp(0, n - 1)
            out[m] = tex[iv, iu]
        return out

    @torch.no_grad()
    def cast(self, origin, dirs):
        """origin (3,), dirs (P, 3) world rays (unnormalised, camera z = 1). Returns t, normal (P,3), material (P), point."""
        P = dirs.shape[0]
        o = torch.tensor(origin, dtype=torch.float32, device=self.device)
        best_t = torch.full((P,), float('inf'), device=self.device)
        best_b = torch.full((P,), -1, dtype=torch.long, device=self.device)
        best_ax = torch.zeros((P,), dtype=torch.long, device=self.device)
        inv = 1.0 / torch.where(dirs.abs() < 1e-9, torch.full_like(dirs, 1e-9), dirs)
        chunk = max(1, int(4e7 // max(1, len(self.boxes) * 3)))
        for s in range(0, P, chunk):
            iv = inv[s:s + chunk, None, :]
            t1 = (self.lo[None] - o) * iv
            t2 = (self.hi[None] - o) * iv
            tmin, tmax = torch.minimum(t1, t2), torch.maximum(t1, t2)
            tn, ax = tmin.max(-1)
            tf = tmax.min(-1).values
            hit = (tf >= tn) & (tn > 1e-4)
            tn = torch.where(hit, tn, torch.full_like(tn, float('inf')))
            tb, ib = tn.min(-1)
            best_t[s:s + chunk], best_b[s:s + chunk] = tb, ib
            best_ax[s:s + chunk] = ax.gather(1, ib[:, None])[:, 0]
        normal = torch.zeros((P, 3), device=self.device)
        rows = torch.arange(P, device=self.device)
        normal[rows, best_ax] = -torch.sign(dirs[rows, best_ax])
        mat = self.mat_index[best_b.clamp(min=0)]
        kind = best_b.clamp(min=0)
        H = float(self.size[2])
        tf_ = torch.where(dirs[:, 2] < -1e-6, (0.0 - o[2]) / dirs[:, 2], torch.full_like(best_t, float('inf')))
        tc_ = torch.where(dirs[:, 2] > 1e-6, (H - o[2]) / dirs[:, 2], torch.full_like(best_t, float('inf')))
        pt_f = o + dirs * tf_[:, None]
        is_f = (tf_ < best_t) & (tf_ <= tc_)
        is_c = (tc_ < best_t) & (tc_ < tf_)
        t = torch.where(is_f, tf_, torch.where(is_c, tc_, best_t))
        normal[is_f] = torch.tensor([0, 0, 1.0], device=self.device)
        normal[is_c] = torch.tensor([0, 0, -1.0], device=self.device)
        mat = torch.where(is_f, self._floor_material(pt_f[:, 0], pt_f[:, 1]), mat)
        mat = torch.where(is_c, torch.full_like(mat, self.mat_names.index('ceiling')), mat)
        point = o + dirs * torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None]
        return t, normal, mat, point, is_f, is_c, kind

    @torch.no_grad()
    def render(self, position, yaw_deg, pitch_deg, fov_deg, w, h, panels=True):
        t0 = time.perf_counter()
        position = np.asarray(position, dtype=np.float64)
        Rwc, _ = self.scene.viewmat(position, yaw_deg, pitch_deg)
        K = intrinsics(fov_deg, w, h)
        us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1).reshape(-1, 3)
        dirs = torch.tensor(cam @ Rwc, dtype=torch.float32, device=self.device)        # camera -> world
        t, n, mat, p, is_f, is_c, _ = self.cast(position, dirs)
        H = float(self.size[2])
        # texture coordinates: the two axes of the face plane
        ax = n.abs().argmax(-1)
        u = torch.where(ax == 0, p[:, 1], p[:, 0])
        v = torch.where(ax == 2, p[:, 1], p[:, 2])
        albedo = self._sample(mat, u, v)
        # lighting: ambient + key light + contact shadows
        key = torch.tensor(KEY, dtype=torch.float32, device=self.device)
        lam = (n @ key).clamp(min=0)
        shade = 0.58 + 0.30 * lam + 0.12 * n[:, 2].clamp(min=0)
        vert = ax != 2
        z = p[:, 2]
        shade = torch.where(vert, shade * (1 - 0.22 * torch.exp(-z / 0.18)) * (1 - 0.12 * torch.exp(-(H - z) / 0.15)), shade)
        g = self.scene.grid
        gi = ((p[:, 0] - g.x0) / g.res).long().clamp(0, g.w - 1)
        gj = ((p[:, 1] - g.y0) / g.res).long().clamp(0, g.h - 1)
        wd = self.wall_dist[gj, gi]
        shade = torch.where(is_f, shade * (1 - 0.28 * torch.exp(-wd / 0.25)), shade)
        col = albedo * shade[:, None]
        skirting = vert & (z < 0.10) & (mat == self.mat_names.index('plaster'))
        col[skirting] = torch.tensor([0.30, 0.30, 0.31], device=self.device)
        # ceiling light panels (0.6 x 1.2 m on a 3.6 m grid) and their glow
        lx, ly = p[:, 0] % 3.6, p[:, 1] % 3.6
        lamp = is_c & (lx > 1.5) & (lx < 2.1) & (ly > 1.2) & (ly < 2.4)
        col[lamp] = torch.tensor([1.0, 1.0, 0.97], device=self.device)
        # distance falloff (the robot carries a light; far surfaces get dimmer and greyer)
        dist = t * torch.linalg.norm(dirs, dim=-1)
        fog = torch.exp(-torch.where(torch.isfinite(dist), dist, torch.full_like(dist, 60.0)) / 38.0)[:, None]
        col = col * (0.55 + 0.45 * fog) + 0.10 * (1 - fog)
        img = (col.clamp(0, 1) ** (1 / 1.08) * 255).reshape(h, w, 3).byte().cpu().numpy()
        depth = t.reshape(h, w).cpu().numpy().astype(np.float32)
        alpha = np.where(np.isfinite(depth), 1.0, 0.0).astype(np.float32)
        glass = (mat == self.mat_names.index('glass')).reshape(h, w).cpu().numpy()
        alpha[glass] = 0.5                                          # glass doors: never a surface for a crack photo
        shown = []
        if panels and self.scene.anchors:
            img, depth, shown = self.composite(img, depth, position, Rwc, K)
        noise = self.rng.normal(0, 2.0, img.shape)                  # a little sensor noise
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        self.ms = round((time.perf_counter() - t0) * 1000, 1)
        return img, depth, alpha, shown

    def plan_image(self, scale=24):
        """Top-down plan (for docs and the briefing): walls dark, furniture brown, free floor light."""
        g = self.scene.grid
        img = np.full((g.h, g.w, 3), 236, np.uint8)
        img[g.low] = (176, 150, 120)
        img[g.high] = (60, 64, 72)
        img = np.repeat(np.repeat(img[::-1], scale // 4, 0), scale // 4, 1)
        return Image.fromarray(img)
