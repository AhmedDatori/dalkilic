"""Test bench world service: stands in for Unreal on the base station's simulator link (TCP 127.0.0.1:7777).

It speaks exactly the messages of unreal/EQSim/Scripts/eq_bridge.py, so the base station, planner, mapping, inspection,
coordinator and dashboard run unchanged:
  -> hello, state (10 Hz poses), scan (120-ray 2D LiDAR, 5 Hz), terrain (local traversability graph), arrived, blocked,
     frame (live / scan with 16x9 depth grid / zoom close-up; JPEG written to runtime/frames_raw)
  <- heartbeat, path, speed, stop, view, frame
What differs is where the world comes from: a real building reconstruction (3D Gaussian Splatting of a public capture)
for every camera image and depth ray, and its floor plan for motion and LiDAR. Robots move kinematically (no physics).
The crack photo panels (held-out test photos) are ground truth known only to this process and to the scorer.

    python world.py SCENE_DIR [--robots 3]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'unreal/EQSim/Scripts'))
from scene import Scene, axes, intrinsics          # noqa: E402
from render import Renderer                        # noqa: E402
from terrain_sensor import sample_terrain          # noqa: E402

RUNTIME = ROOT / 'runtime'
FRAMES = RUNTIME / 'frames_raw'
LIDAR_RAYS, LIDAR_RANGE, LIDAR_HZ, POSE_HZ = 120, 12.0, 5.0, 10.0
CAM_FOV, CAM_PITCH, INSPECT_PITCH = 78.0, -4.0, 10.0
PTZ_UP = 1.1
HALF_WIDTH = 0.22          # robot half width for clearance (compact indoor platform)


class Robot:
    def __init__(self, rid, x, y, yaw):
        self.id, self.x, self.y, self.z, self.yaw = rid, x, y, 0.0, yaw
        self.v, self.path, self.speed, self.blocked = 0.0, [], 1.0, False
        self.next_lidar, self.terrain_at = 0.0, None
        self.odo = 0.0


class World:
    def __init__(self, scene_dir, n_robots=3, host='127.0.0.1', port=7777):
        self.scene = Scene(scene_dir)
        self.renderer = Renderer(self.scene)
        spawn = self.scene.meta['spawn']
        self.robots = {f'R{i + 1}': Robot(f'R{i + 1}', *spawn[i % len(spawn)]) for i in range(n_robots)}
        self.addr = (host, port)
        self.sock = None
        self.inbox = queue.Queue()
        self.frames = queue.Queue()
        self.last_heartbeat = 0.0
        self.t0 = time.monotonic()
        self.stats = dict(frames=0, renders=0, lidar=0, panelsShown=0, renderMs=None)
        self.seen_panels = {}
        FRAMES.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ link
    def connect(self):
        while True:
            try:
                self.sock = socket.create_connection(self.addr, timeout=5)
                self.sock.settimeout(None)
                break
            except OSError:
                print('waiting for the base station on', self.addr, flush=True)
                time.sleep(2)
        threading.Thread(target=self._reader, daemon=True).start()
        self.send({'t': 'hello', 'robots': sorted(self.robots), 'frames_dir': str(FRAMES), 'world': 'testbed',
                   'scene': self.scene.meta.get('name')})
        print('connected to the base station', flush=True)

    def _reader(self):
        buf = b''
        while True:
            try:
                data = self.sock.recv(1 << 16)
            except OSError:
                data = b''
            if not data:
                self.inbox.put({'t': '_closed'})
                return
            buf += data
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                try:
                    self.inbox.put(json.loads(line))
                except ValueError:
                    pass

    def send(self, msg):
        try:
            self.sock.sendall((json.dumps(msg) + '\n').encode())
        except OSError:
            pass

    # ------------------------------------------------------------------ commands
    def handle(self, m):
        r = self.robots.get(m.get('id'))
        t = m.get('t')
        if t == 'heartbeat':
            self.last_heartbeat = time.monotonic()
        elif t == 'path' and r and time.monotonic() - self.last_heartbeat < 3:
            r.path = [list(p) for p in m.get('pts', [])]
            r.speed = max(.2, min(3., float(m.get('speed', r.speed))))
            r.blocked = False
        elif t == 'speed' and r:
            r.speed = max(.2, min(3., float(m.get('speed', 1.0))))
        elif t == 'stop' and r:
            r.path = []
        elif t == 'frame' and r:
            self.frames.put((r.id, m))

    # ------------------------------------------------------------------ motion (kinematic, floor-plan collision)
    def move(self, r, dt):
        r.v = 0.0
        if not r.path:
            return
        tx, ty = r.path[0][0], r.path[0][1]
        d = math.hypot(tx - r.x, ty - r.y)
        heading = math.atan2(ty - r.y, tx - r.x) if d > 1e-3 else r.yaw
        turn = math.remainder(heading - r.yaw, math.tau)
        r.yaw += max(-2.5 * dt, min(2.5 * dt, turn))              # 2.5 rad/s turn rate
        if abs(turn) > 0.9:                                         # turn in place before driving off
            return
        step = min(d, min(r.speed, 1.2) * dt)
        nx, ny = r.x + (tx - r.x) * step / max(d, 1e-9), r.y + (ty - r.y) * step / max(d, 1e-9)
        others = [o for o in self.robots.values() if o is not r]
        if any(math.hypot(o.x - nx, o.y - ny) < 0.6 and math.hypot(o.x - r.x, o.y - r.y) >= math.hypot(o.x - nx, o.y - ny) for o in others):
            if not r.blocked:
                self.send({'t': 'blocked', 'id': r.id, 'reason': 'another robot nearby'})
                r.blocked = True
            return
        if not self.scene.grid.clear((r.x, r.y), (nx, ny), HALF_WIDTH):
            self.send({'t': 'blocked', 'id': r.id, 'x': r.x, 'y': r.y, 'reason': 'obstacle ahead'})
            r.path, r.blocked = [], True
            return
        r.blocked = False
        r.odo += step
        r.x, r.y, r.v = nx, ny, step / dt
        if d <= step + 0.05:
            r.path.pop(0)
            if not r.path:
                self.send({'t': 'arrived', 'id': r.id})

    # ------------------------------------------------------------------ sensors
    def lidar(self, r):
        g = self.scene.grid
        ranges = [g.ray(r.x, r.y, r.yaw + 2 * math.pi * k / LIDAR_RAYS, LIDAR_RANGE) for k in range(LIDAR_RAYS)]
        self.stats['lidar'] += 1
        self.send({'t': 'scan', 'id': r.id, 'x': r.x, 'y': r.y, 'z': r.z, 'yaw': r.yaw, 'ranges': ranges,
                   'angle0': 0.0, 'n': LIDAR_RAYS, 'max': LIDAR_RANGE, 'time': time.monotonic() - self.t0})

    def terrain(self, r):
        g = self.scene.grid
        packet = sample_terrain((r.x, r.y, r.z), lambda x, y, z: g.height(x, y, z), lambda a, b: g.clear(a, b, HALF_WIDTH))
        self.send(dict(t='terrain', id=r.id, **packet))
        r.terrain_at = (r.x, r.y, time.monotonic())

    # ------------------------------------------------------------------ cameras
    def frame(self, r, m):
        w, h = max(64, min(1920, int(m.get('w', 480)))), max(64, min(1920, int(m.get('h', 270))))
        purpose, seq = m.get('purpose', 'live'), m.get('seq', 0)
        origin = np.array([r.x, r.y, r.z + PTZ_UP])
        extra = {}
        if purpose == 'scan':
            yaw = math.degrees(r.yaw) + max(-170.0, min(170.0, float(m.get('pan', 0.0))))
            pitch = max(-30.0, min(70.0, float(m.get('pitch', 8.0))))
            fov = max(20.0, min(90.0, float(m.get('fov', 78.0))))
        elif purpose == 'zoom':
            target = m.get('target')
            if not (isinstance(target, list) and len(target) == 3):
                return
            dx, dy, dz = (target[k] - origin[k] for k in range(3))
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 0.4 or dist > 14.0:
                self.send({'t': 'frame', 'id': r.id, 'purpose': purpose, 'seq': seq, 'skipped': 'out of zoom range', 'tag': m.get('tag')})
                return
            yaw = math.degrees(math.atan2(dy, dx))
            pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
            size = max(0.6, min(4.0, float(m.get('size', 1.4))))
            fov = max(8.0, min(70.0, math.degrees(2 * math.atan(size / 2 / dist))))
            extra = {'target': [round(v, 3) for v in target], 'distance': round(dist, 2), 'size': round(size, 2)}
        else:
            yaw = math.degrees(r.yaw)
            pitch = INSPECT_PITCH if purpose == 'inspect' else CAM_PITCH
            fov = CAM_FOV
        rgb, depth, _alpha, shown = self.renderer.render(origin, yaw, pitch, fov, w, h)
        self.stats['renders'] += 1
        self.stats['renderMs'] = self.renderer.ms
        if purpose == 'zoom':           # line of sight: something in front of the target (the robot moved since the wide frame)
            c = float(depth[h // 2, w // 2])
            if math.isfinite(c) and c < extra['distance'] * math.cos(0) - 0.35:
                self.send({'t': 'frame', 'id': r.id, 'purpose': purpose, 'seq': seq, 'skipped': 'view blocked', 'tag': m.get('tag')})
                return
        if purpose in ('scan', 'zoom'):
            for s in shown:
                self.seen_panels.setdefault(s['id'], dict(scan=0, zoom=0))[purpose] += 1
        if purpose == 'scan' and m.get('depth', True):
            Rwc, _ = self.scene.viewmat(origin, yaw, pitch)
            extra['rays'] = self.renderer.depth_rays(depth, origin, Rwc, intrinsics(fov, w, h))
        name = f'{r.id}_{purpose}_{seq}'
        path = FRAMES / f'{name}.jpg'
        Image.fromarray(rgb).save(path, quality=92 if purpose == 'live' else 95)
        self.stats['frames'] += 1
        cam = [round(float(origin[0]), 3), round(float(origin[1]), 3), round(float(origin[2]), 3), round(yaw, 2), round(pitch, 2), round(fov, 2)]
        self.send({'t': 'frame', 'id': r.id, 'purpose': purpose, 'seq': seq, 'w': w, 'h': h, 'x': r.x, 'y': r.y, 'z': r.z, 'yaw': r.yaw,
                   'time': time.monotonic() - self.t0, 'path': str(path), 'cam': cam, 'tag': m.get('tag'), **extra})

    # ------------------------------------------------------------------ main loop
    def status(self):
        s = dict(active=True, scene=self.scene.meta.get('name'), credit=self.scene.meta.get('credit'),
                 licence=self.scene.meta.get('licence'), source=self.scene.meta.get('source'),
                 gaussians=None if hasattr(self.renderer, 'boxes') else self.renderer.count,
                 parts=len(self.renderer.boxes) if hasattr(self.renderer, 'boxes') else None, panels=len(self.scene.anchors), panelsSeen=len(self.seen_panels),
                 panelsZoomed=sum(1 for v in self.seen_panels.values() if v['zoom']), **self.stats,
                 robots={r.id: dict(distance=round(r.odo, 1)) for r in self.robots.values()}, t=round(time.monotonic() - self.t0, 1))
        (RUNTIME / 'testbed_panels.json').write_text(json.dumps(self.seen_panels))
        tmp = RUNTIME / 'testbed_status.json.tmp'
        tmp.write_text(json.dumps(s))
        tmp.replace(RUNTIME / 'testbed_status.json')

    def run(self):
        self.connect()
        last = time.monotonic()
        next_pose = next_status = 0.0
        while True:
            now = time.monotonic()
            dt = min(0.1, now - last)
            last = now
            while not self.inbox.empty():
                m = self.inbox.get()
                if m.get('t') == '_closed':
                    print('base station closed the link; reconnecting', flush=True)
                    self.connect()
                    break
                self.handle(m)
            for r in self.robots.values():
                self.move(r, dt)
                if now >= r.next_lidar:
                    r.next_lidar = now + 1.0 / LIDAR_HZ
                    self.lidar(r)
                if r.terrain_at is None or math.hypot(r.x - r.terrain_at[0], r.y - r.terrain_at[1]) > 0.35 or now - r.terrain_at[2] > 3:
                    self.terrain(r)
            if now >= next_pose:
                next_pose = now + 1.0 / POSE_HZ
                self.send({'t': 'state', 'time': now - self.t0, 'fps': 30, 'prof': {'capture': self.stats['renderMs'] or 0}, 'view': [1280, 720],
                           'robots': [{'id': r.id, 'x': round(r.x, 3), 'y': round(r.y, 3), 'z': round(r.z, 3), 'yaw': round(r.yaw, 4),
                                       'v': round(r.v, 3), 'path_left': len(r.path), 'blocked': r.blocked} for r in self.robots.values()]})
            if now >= next_status:
                next_status = now + 1.0
                self.status()
            budget = time.monotonic() + 0.025                       # render queued camera requests, keep motion at ~30 Hz
            while not self.frames.empty() and time.monotonic() < budget:
                rid, m = self.frames.get()
                try:
                    self.frame(self.robots[rid], m)
                except Exception as error:  # noqa - a failed render must not stop the robots
                    import traceback
                    traceback.print_exc()
                    self.send({'t': 'frame', 'id': rid, 'purpose': m.get('purpose', 'live'), 'seq': m.get('seq', 0),
                               'skipped': f'render failed: {str(error)[:80]}', 'tag': m.get('tag')})
            time.sleep(max(0.0, 1 / 30 - (time.monotonic() - now)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scene')
    ap.add_argument('--robots', type=int, default=3)
    a = ap.parse_args()
    World(a.scene, a.robots).run()
