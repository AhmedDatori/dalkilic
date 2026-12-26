"""Test bench scene: a real building reconstruction (3D Gaussian Splatting) + its floor plan, in metric world coordinates.

Scene folder (built once on Colab by build_scene.py):
  scene.json      name, credit/licence, to_world (4x4 similarity: splat frame -> world metres, z up, floor at 0), spawn poses
  splat.pt        Gaussian parameters in the splat (COLMAP) frame: means, quats, scales (log), opacities (logit), sh0, shN
  occupancy.npz   2D grids over the floor (res m/cell): floor (bool, reconstructed floor), low (obstacle 0.15-1.2 m),
                  high (wall 1.8-2.3 m), x0, y0, res
  anchors.json    crack photo panels placed on walls/ceiling (ground truth; only the world service reads it)

World frame: metres, z up, floor z = 0. Camera convention for rendering: OpenCV (x right, y down, z forward).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def axes(yaw_deg, pitch_deg):
    """Forward, right, up unit vectors of a camera with this yaw (CCW from +x) and pitch (same as eq_bridge._axes)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([math.sin(y), -math.cos(y), 0.0])
    u = np.array([-math.sin(p) * math.cos(y), -math.sin(p) * math.sin(y), math.cos(p)])
    return f, r, u


def intrinsics(fov_deg, w, h):
    fx = (w / 2) / math.tan(math.radians(fov_deg) / 2)
    return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], dtype=np.float64)


class Grid:
    """Floor plan for motion, LiDAR and terrain: free = reconstructed floor without low obstacles."""

    def __init__(self, path):
        d = np.load(path)
        self.floor, self.low, self.high = d['floor'].astype(bool), d['low'].astype(bool), d['high'].astype(bool)
        self.x0, self.y0, self.res = float(d['x0']), float(d['y0']), float(d['res'])
        self.h, self.w = self.floor.shape
        self.solid = self.low | self.high | ~self.floor

    def ij(self, x, y):
        return int(math.floor((x - self.x0) / self.res)), int(math.floor((y - self.y0) / self.res))

    def blocked(self, x, y):
        i, j = self.ij(x, y)
        if i < 0 or j < 0 or i >= self.w or j >= self.h:
            return True
        return bool(self.solid[j, i])

    def height(self, x, y, z=0.0):
        """Ground height under (x, y): 0 on reconstructed free floor, None elsewhere."""
        return None if self.blocked(x, y) else 0.0

    def clear(self, a, b, half_width=0.25):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        n = max(2, int(length / (self.res * 0.7)) + 1)
        ux, uy = (dx / length, dy / length) if length > 1e-9 else (1.0, 0.0)
        for k in range(n + 1):
            t = k / n
            for lat in (-half_width, 0.0, half_width):
                if self.blocked(a[0] + dx * t - uy * lat, a[1] + dy * t + ux * lat):
                    return False
        return True

    def ray(self, x, y, angle, max_range):
        """2D LiDAR ray: distance to the first obstacle cell (low or high band, or edge of the reconstruction)."""
        step = self.res * 0.5
        c, s = math.cos(angle), math.sin(angle)
        d = step
        while d < max_range:
            i, j = self.ij(x + c * d, y + s * d)
            if i < 0 or j < 0 or i >= self.w or j >= self.h or self.low[j, i] or self.high[j, i] or not self.floor[j, i]:
                return round(d, 3)
            d += step
        return max_range


class Scene:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / 'scene.json').read_text())
        self.grid = Grid(self.dir / 'occupancy.npz')
        T = np.array(self.meta['to_world'], dtype=np.float64)          # x_world = T @ x_splat (similarity)
        self.scale = float(np.cbrt(abs(np.linalg.det(T[:3, :3]))))
        self.R = T[:3, :3] / self.scale                                # rotation splat -> world
        self.t = T[:3, 3]
        anchors = self.dir / 'anchors.json'
        self.anchors = json.loads(anchors.read_text()) if anchors.exists() else []

    def to_splat(self, p_world):
        return self.R.T @ (np.asarray(p_world, dtype=np.float64) - self.t) / self.scale

    def viewmat(self, position, yaw_deg, pitch_deg):
        """World->camera rotation (rows: right, down, forward) and the splat-frame view matrix for gsplat."""
        f, r, u = axes(yaw_deg, pitch_deg)
        Rwc = np.stack([r, -u, f])                                    # world -> camera
        Rsc = Rwc @ self.R                                            # splat -> camera (rotation part)
        p_s = self.to_splat(position)
        V = np.eye(4)
        V[:3, :3] = Rsc
        V[:3, 3] = -Rsc @ p_s
        return Rwc, V
