"""Camera images for the test bench: the building's Gaussian splat rendered with gsplat, plus crack photo panels.

Each panel is a real held-out crack photograph mounted on a wall (or ceiling) of the reconstruction: projected with the
same camera, hidden where the reconstruction is in front of it (depth test), lit to match the wall behind it.
Returns RGB (uint8), metric depth along the optical axis and the reconstruction's opacity.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from PIL import Image

from scene import Scene, axes, intrinsics


class SplatRenderer:
    def __init__(self, scene: Scene, device='cuda'):
        self.scene, self.device = scene, device
        ck = torch.load(scene.dir / 'splat.pt', map_location='cpu', weights_only=False)
        s = ck['splats'] if 'splats' in ck else ck
        g = lambda k: s[k].to(device, torch.float32)
        self.means, self.quats = g('means'), torch.nn.functional.normalize(g('quats'), dim=-1)
        self.scales, self.opacities = torch.exp(g('scales')), torch.sigmoid(g('opacities'))
        self.colors = torch.cat([g('sh0'), g('shN')], 1) if 'shN' in s else g('sh0')
        self.sh_degree = int(round(math.sqrt(self.colors.shape[1]))) - 1
        self.count = int(self.means.shape[0])
        self.photos = {}
        self.ms = None

    def _photo(self, path):
        if path not in self.photos:
            im = Image.open(self.scene.dir / path).convert('RGB')
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024), Image.LANCZOS)
            self.photos[path] = np.asarray(im)
            if len(self.photos) > 400:
                self.photos.pop(next(iter(self.photos)))
        return self.photos[path]

    @torch.no_grad()
    def render(self, position, yaw_deg, pitch_deg, fov_deg, w, h, panels=True):
        from gsplat import rasterization
        import time
        t0 = time.perf_counter()
        Rwc, V = self.scene.viewmat(position, yaw_deg, pitch_deg)
        K = intrinsics(fov_deg, w, h)
        img, alpha, _ = rasterization(self.means, self.quats, self.scales, self.opacities, self.colors,
                                      torch.tensor(V, dtype=torch.float32, device=self.device)[None],
                                      torch.tensor(K, dtype=torch.float32, device=self.device)[None], w, h,
                                      sh_degree=self.sh_degree, render_mode='RGB+ED', near_plane=0.02, far_plane=200.0)
        rgb_t = img[0, ..., :3] + (1 - alpha[0]) * 0.55                    # grey where the reconstruction is empty
        rgb = (rgb_t.clamp(0, 1) * 255).byte().cpu().numpy()
        depth = img[0, ..., 3].cpu().numpy() * self.scene.scale          # splat units -> metres (z along the optical axis)
        a = alpha[0, ..., 0].cpu().numpy()
        depth[a < 0.3] = np.inf
        shown = []
        if panels and self.scene.anchors:
            rgb, depth, shown = self.composite(rgb, depth, np.asarray(position, dtype=np.float64), Rwc, K)
        self.ms = round((time.perf_counter() - t0) * 1000, 1)
        return rgb, depth, a, shown

    def composite(self, rgb, depth, cam, Rwc, K):
        h, w = depth.shape
        rgb = rgb.copy()
        shown = []
        for p in self.scene.anchors:
            c = np.array(p['center'])
            n = np.array(p['normal'])
            to_cam = cam - c
            dist = float(np.linalg.norm(to_cam))
            if dist > 14 or np.dot(n, to_cam) <= 0.05 * dist:
                continue
            corners = np.array(p['corners'], dtype=np.float64)                 # 4 x 3, world: tl, tr, br, bl
            pc = (Rwc @ (corners - cam).T).T                                    # camera coords
            if (pc[:, 2] < 0.05).any():
                continue
            uv = (K @ (pc / pc[:, 2:3]).T).T[:, :2]
            x0, y0 = np.floor(uv.min(0)).astype(int)
            x1, y1 = np.ceil(uv.max(0)).astype(int)
            if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h or (x1 - x0) * (y1 - y0) < 16:
                continue
            photo = self._photo(p['photo'])
            ph, pw = photo.shape[:2]
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), np.float32(uv))
            bx0, by0, bx1, by1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            T = np.array([[1, 0, -bx0], [0, 1, -by0], [0, 0, 1]], dtype=np.float64) @ H
            bw, bh = bx1 - bx0, by1 - by0
            warped = cv2.warpPerspective(photo, T, (bw, bh), flags=cv2.INTER_AREA if (x1 - x0) < pw else cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT)
            cover = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), T, (bw, bh), flags=cv2.INTER_LINEAR) > 127
            if not cover.any():
                continue
            # depth of the panel plane at each pixel of the box: z = (n_c . p_c) / (n_c . ray)
            nc = Rwc @ n
            d0 = float(nc @ pc[0])
            us, vs = np.meshgrid(np.arange(bx0, bx1) + 0.5, np.arange(by0, by1) + 0.5)
            rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)
            den = rays @ nc
            zp = np.where(np.abs(den) > 1e-6, d0 / den, np.inf)
            region = depth[by0:by1, bx0:bx1]
            # panels sit on a validated surface, so only real objects well in front of it hide them: tolerate the
            # splat's fuzzy depth (floaters, low-texture ceilings) and close small holes in the visible mask
            visible = cover & (zp > 0) & (zp <= region + np.maximum(0.35, 0.08 * zp))
            visible = cv2.morphologyEx(visible.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool) & cover
            if visible.sum() < 16:
                continue
            # light the photo like the reconstructed wall it hangs on (gentle gain on luminance)
            wall = rgb[by0:by1, bx0:bx1][visible].astype(np.float32).mean()
            ph_l = warped[visible].astype(np.float32).mean()
            gain = float(np.clip((wall / max(ph_l, 1.0)) ** 0.5, 0.75, 1.25))
            patch = rgb[by0:by1, bx0:bx1]
            patch[visible] = np.clip(warped[visible].astype(np.float32) * gain, 0, 255).astype(np.uint8)
            region[visible] = zp[visible]
            shown.append(dict(id=p['id'], pixels=int(visible.sum()), box=[int(bx0), int(by0), int(bx1), int(by1)], distance=round(dist, 2)))
        return rgb, depth, shown

    def depth_rays(self, depth, cam, Rwc, K, cols=16, rows=9, max_range=12.0):
        """Coarse RGB-D grid like the Unreal bridge: [u, v, x, y, z, nz] for each grid ray that hits a surface."""
        h, w = depth.shape
        out = []
        for j in range(rows):
            for i in range(cols):
                u, v = (i + 0.5) / cols, (j + 0.5) / rows
                px, py = min(w - 2, max(1, int(u * w))), min(h - 2, max(1, int(v * h)))
                z = float(depth[py, px])
                if not math.isfinite(z) or z <= 0:
                    continue
                P = self._point(px, py, z, cam, Rwc, K)
                if np.linalg.norm(P - cam) > max_range:
                    continue
                nz = None
                zs = [depth[py, px + 2], depth[py, px - 2], depth[py + 2, px], depth[py - 2, px]]
                if all(math.isfinite(float(q)) for q in zs):
                    a = self._point(px + 2, py, float(zs[0]), cam, Rwc, K) - self._point(px - 2, py, float(zs[1]), cam, Rwc, K)
                    b = self._point(px, py + 2, float(zs[2]), cam, Rwc, K) - self._point(px, py - 2, float(zs[3]), cam, Rwc, K)
                    nrm = np.cross(a, b)
                    if np.linalg.norm(nrm) > 1e-9:
                        nrm /= np.linalg.norm(nrm)
                        if np.dot(nrm, cam - P) < 0:
                            nrm = -nrm
                        nz = round(float(nrm[2]), 2)
                out.append([round(u, 3), round(v, 3), round(float(P[0]), 3), round(float(P[1]), 3), round(float(P[2]), 3), nz])
        return out

    @staticmethod
    def _point(px, py, z, cam, Rwc, K):
        ray = np.array([(px + 0.5 - K[0, 2]) / K[0, 0], (py + 0.5 - K[1, 2]) / K[1, 1], 1.0])
        return cam + Rwc.T @ (ray * z)


def Renderer(scene: Scene, device='cuda'):
    """The scene's camera: the designed 2D-mode building (building.json) or a Gaussian splat reconstruction."""
    if (scene.dir / 'building.json').exists():
        from flat_render import FlatRenderer
        return FlatRenderer(scene)
    return SplatRenderer(scene, device)
