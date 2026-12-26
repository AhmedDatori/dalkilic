"""Camera inspection planning for the mast-top pan-tilt-zoom head.

Everything here is built from the robots' own observations: the LiDAR occupancy map (ObservedWorld) and the
coarse depth grid returned with each wide 'scan' frame (a simulated RGB-D sensor). No scene file, crack
catalogue or element list is read.

Loop per robot, while it keeps driving:
  1. choose the pan/tilt that shows the most *observed but not yet camera-inspected* surface (occlusion-checked
     on the occupancy grid), take a wide frame;
  2. the crack gate scans it; a nominated region is located in 3D with the depth grid;
  3. unless that surface point was already inspected, the head zooms on it, framed like an inspection photo;
  4. the close-up is verified and classified. Repeat views of one point are fused (mean class probabilities).
"""
import math
import time

CELL = 0.2                 # occupancy grid cell (exploration.CELL)
VOXEL = 0.4                # camera-coverage voxel
INSPECT_RANGE = 7.0        # surface closer than this in a wide frame counts as camera-inspected
PANS = (-100, -70, -40, -15, 15, 40, 70, 100)
WIDE_FOV = 78.0
SCAN_SIZE = (768, 432)
ZOOM_SIZE = (640, 640)
SAME_POINT = 1.0           # metres: a zoom target this close to an inspected point is not zoomed again
FUSE_RADIUS = 1.5          # metres: a confirmed crack this close to an existing finding is another view of it
ZOOM_MIN, ZOOM_MAX = 1.1, 2.4   # close-up frame width in metres (training close-ups: 1.1-3 m around the crack)


def _bucket(x, y):
    return (math.floor(x / VOXEL), math.floor(y / VOXEL))


class Coverage:
    def __init__(self):
        self.voxels = {}           # (ix, iy, iz) -> surface kind ('wall', 'ceiling', 'floor')
        self.wall_xy = set()       # 2D buckets with an inspected vertical surface
        self.points = []           # zoomed points: dict(p, t, outcome, finding)
        self.frames = 0

    # ------------------------------------------------------------------ coverage from depth grids
    def add_rays(self, origin, rays):
        added = 0
        for ray in rays or ():
            if not isinstance(ray, list) or len(ray) < 5:
                continue
            p = ray[2:5]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p):
                continue
            if math.dist(origin, p) > INSPECT_RANGE:
                continue
            nz = ray[5] if len(ray) > 5 and isinstance(ray[5], (int, float)) else 0.0
            kind = 'floor' if nz > 0.7 else 'ceiling' if nz < -0.7 else 'wall'
            key = (math.floor(p[0] / VOXEL), math.floor(p[1] / VOXEL), math.floor(p[2] / VOXEL))
            if key not in self.voxels:
                self.voxels[key] = kind
                added += 1
            if kind == 'wall':
                self.wall_xy.add(_bucket(p[0], p[1]))
        self.frames += 1
        return added

    def area(self):
        out = dict(wall=0.0, ceiling=0.0, floor=0.0)
        for kind in self.voxels.values():
            out[kind] += VOXEL * VOXEL
        return {k: round(v, 1) for k, v in out.items()}

    def wall_seen(self, x, y):
        bx, by = _bucket(x, y)
        return any((bx + dx, by + dy) in self.wall_xy for dx in (-1, 0, 1) for dy in (-1, 0, 1))

    # ------------------------------------------------------------------ where to look
    def visible_unseen(self, world, position, level, limit=INSPECT_RANGE):
        """Bearings of observed wall cells around the robot that the camera has not inspected and that are in
        line of sight on the occupancy grid."""
        grid = world.maps.get(level, {})
        x, y = position[0], position[1]
        cx, cy = math.floor(x / CELL), math.floor(y / CELL)
        reach = int(limit / CELL)
        out = []
        for dx in range(-reach, reach + 1):             # every cell: LiDAR walls are one cell thick
            for dy in range(-reach, reach + 1):
                cell = (cx + dx, cy + dy)
                if grid.get(cell, 0) <= 0:
                    continue
                px, py = (cell[0] + .5) * CELL, (cell[1] + .5) * CELL
                d = math.hypot(px - x, py - y)
                if d < 0.6 or d > limit or self.wall_seen(px, py):
                    continue
                if self._occluded(grid, x, y, px, py, d):
                    continue
                out.append((math.atan2(py - y, px - x), d))
        return out

    @staticmethod
    def _occluded(grid, x, y, px, py, d):
        steps = int(d / CELL) - 1
        target = (math.floor(px / CELL), math.floor(py / CELL))
        for k in range(1, steps):
            t = k / steps
            cell = (math.floor((x + (px - x) * t) / CELL), math.floor((y + (py - y) * t) / CELL))
            if cell != target and grid.get(cell, 0) > 2:
                return True
        return False

    def choose_view(self, world, robot, level, enclosed, cycle):
        """Pan (relative to heading) and tilt for the next wide frame."""
        unseen = self.visible_unseen(world, (robot.x, robot.y), level)
        best, best_score = None, 0.0
        for pan in PANS:
            centre = robot.th + math.radians(pan)
            score = 0.0
            for bearing, d in unseen:
                if abs(math.remainder(bearing - centre, math.tau)) <= math.radians(WIDE_FOV / 2 - 4):
                    score += 1.0 / (0.5 + d)                   # near surfaces are worth more: sharper evidence
            score *= 1.0 - 0.0025 * abs(pan)                   # small preference for the travel direction
            if score > best_score:
                best, best_score = pan, score
        if best is None:                                       # nothing new in view: sweep ahead, alternately left/right
            best = (0, 35, -35)[cycle % 3]
        # Indoors, every third frame looks up at the slab and beams (they are not in the LiDAR plane).
        pitch = 42.0 if enclosed and cycle % 3 == 2 else 10.0
        return float(best), pitch, round(best_score, 2), len(unseen)

    # ------------------------------------------------------------------ zoom targets
    def locate(self, region, size, rays, origin):
        """3D surface point for a region of a wide frame, from the depth grid (None if it hits nothing near).
        Aims at the region's best small tile ('peak'); the median depth inside it, so a plant or rubble in front of
        a cracked column does not pull the point forward and a far wall behind it does not push it back."""
        w, h = size
        x0, y0, x1, y1 = region.get('peak') or region['box']
        u0, v0, u1, v1 = x0 / w, y0 / h, x1 / w, y1 / h
        inside = [r for r in rays or () if u0 <= r[0] <= u1 and v0 <= r[1] <= v1]
        if not inside:
            cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
            near = sorted(rays or (), key=lambda r: (r[0] - cu) ** 2 + (r[1] - cv) ** 2)[:1]
            inside = [r for r in near if abs(r[0] - cu) < 0.09 and abs(r[1] - cv) < 0.16]
        if not inside:
            return None, None
        # Inspect walls, columns, beams and ceilings: rays that hit the floor in front of a column would place the
        # crack on the ground (and pavement texture is not a structural element). Floor-only tiles are not zoomed.
        upright = [r for r in inside if not (len(r) > 5 and isinstance(r[5], (int, float)) and r[5] > 0.7)]
        if not upright:
            return None, None
        inside = upright
        inside.sort(key=lambda r: math.dist(origin, r[2:5]))
        mid = inside[(len(inside) - 1) // 2]
        p = list(mid[2:5])
        d = math.dist(origin, p)
        if d > 12.0:
            return None, None
        angular = max(x1 - x0, y1 - y0) / w * 2 * math.tan(math.radians(WIDE_FOV) / 2)
        size_m = max(ZOOM_MIN, min(ZOOM_MAX, angular * d * 1.2))
        return [round(v, 3) for v in p], round(size_m, 2)

    def already(self, p, now, ttl_unreachable=40.0):
        for q in self.points:
            if math.dist(q['p'], p) < SAME_POINT:
                if q['outcome'] == 'unreachable' and now - q['t'] > ttl_unreachable:
                    continue
                return q
        return None

    def record(self, p, outcome, finding=None, now=None):
        self.points.append(dict(p=p, t=now if now is not None else time.monotonic(), outcome=outcome, finding=finding))
        if len(self.points) > 4000:
            self.points = self.points[-3000:]

    def public(self):
        cleared = sum(q['outcome'] == 'cleared' for q in self.points)
        found = sum(q['outcome'] == 'crack' for q in self.points)
        return dict(area=self.area(), frames=self.frames, zooms=cleared + found, cleared=cleared, confirmed=found,
                    voxel=VOXEL)

    def layer(self):
        """2D buckets with inspected walls, for the dashboard map."""
        return [[bx, by] for bx, by in self.wall_xy]
