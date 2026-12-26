"""Sensor-only exploration state. No scene files, building/floor catalogue or total-area denominator.

The simulator may know its geometry. This module accepts only local ray scans,
poses and collision-checked terrain edges. It never asks an oracle for a route.
"""
import heapq
import math
import time
from collections import defaultdict

CELL = 0.2
STEP = 0.4


def node_key(point):
    return tuple(round(float(v) / q) for v, q in zip(point, (STEP, STEP, 0.2)))


class ObservedWorld:
    def __init__(self):
        self.nodes = {}
        self.edges = defaultdict(set)
        self.visits = defaultdict(int)
        self.sensed = set()
        self.maps = {}  # elevation -> {(column,row): occupied/free evidence}
        self.origin_z = None
        self.revision = 0
        self.blocked = set()
        self.block_expiry = {}
        self.wall_bins = defaultdict(lambda: defaultdict(int))
        self.travel = defaultdict(int)
        self.home = None
        self.heading = 0.
        self.search_radius = 80.0  # operator deployment limit, never a scene boundary
        self.nav_revision = 0
        self._path_cache = {}
        self.local_anchors = []
        self.failed_goals = {}
        self.coverage = None        # inspection.Coverage, set by the station: camera-inspected surfaces
        self._unseen_cache = {}
        self._unseen_time = 0.

    def key(self, point):
        """Reuse same-XY support within 12 cm rather than split a noisy flat floor.

        This merges repeated local height measurements, never distant XY nodes
        or different floors. Quantization-boundary floating error is common on
        the imported 0.30 m floors.
        """
        base=node_key(point)
        nearby=[k for dz in (-1,0,1) if (k:=(base[0],base[1],base[2]+dz)) in self.nodes and abs(self.nodes[k][2]-point[2])<.12]
        return min(nearby,key=lambda k:abs(self.nodes[k][2]-point[2])) if nearby else base

    def elevation(self, z):
        if self.origin_z is None:
            self.origin_z = float(z)
        height = float(z) - self.origin_z
        return 0.0 if abs(height) < 0.65 else round(height * 2) / 2

    def integrate_scan(self, message):
        values = message.get('ranges', [])
        maximum = float(message.get('max', 12))
        if not values or len(values) > 1440 or not 0 < maximum <= 100:
            return
        x, y, z, yaw = (float(message[k]) for k in ('x', 'y', 'z', 'yaw'))
        if not all(math.isfinite(v) for v in (x, y, z, yaw)):
            return
        level = self.elevation(z)
        grid = self.maps.setdefault(level, {})
        free, occupied = set(), set()
        for i, distance in enumerate(values):
            if not isinstance(distance, (float, int)) or not math.isfinite(distance) or distance <= 0:
                continue
            distance = min(distance, maximum)
            angle = yaw + i * 2 * math.pi / len(values)
            ca, sa = math.cos(angle), math.sin(angle)
            for n in range(int(max(0, distance - CELL) / CELL) + 1):
                free.add((math.floor((x+n*CELL*ca)/CELL), math.floor((y+n*CELL*sa)/CELL)))
            if distance < maximum - .05:
                occupied.add((math.floor((x+distance*ca)/CELL), math.floor((y+distance*sa)/CELL)))
        # Each cell gets at most one free vote per scan. Endpoints win over
        # neighbouring rays, which previously erased thin walls at doorways.
        for cell in free | occupied:
            before = grid.get(cell, 0)
            after = min(12,before+5) if cell in occupied else max(-8,before-1)
            grid[cell] = after
            if (before>0) != (after>0):
                bucket=(math.floor(cell[0]*CELL),math.floor(cell[1]*CELL))
                self.wall_bins[level][bucket] += 1 if after>0 else -1
                if self.wall_bins[level][bucket]<=0:self.wall_bins[level].pop(bucket,None)
        self.revision += 1

    def integrate_terrain(self, message):
        """Edges originate at locally sensed terrain points, with bounded sensor radius.

        Reject nonlocal/invalid packets. Names, level labels and arbitrary world
        metadata are ignored. Edge collision checking belongs to the sensor adapter.
        """
        origin = message['origin']
        if len(origin) != 3 or not all(math.isfinite(v) for v in origin):
            return
        for a, b in message.get('edges', [])[:2048]:
            if any(len(p) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p) for p in (a, b)):
                continue
            if max(math.dist(origin, a), math.dist(origin, b)) > 3.1:
                continue
            horizontal = math.hypot(a[0]-b[0], a[1]-b[1])
            if not 0.05 < horizontal <= 0.65 or abs(a[2]-b[2]) > 0.42:
                continue
            ka, kb = self.key(a), self.key(b)
            edge=frozenset((ka,kb))
            if ka==kb:continue
            if edge in self.blocked:
                if time.monotonic()<self.block_expiry.get(edge,float('inf')):continue
                self.blocked.discard(edge);self.block_expiry.pop(edge,None)
            self.nodes[ka], self.nodes[kb] = tuple(a), tuple(b)
            self.edges[ka].add(kb)
            self.edges[kb].add(ka)
        anchor=message.get('anchor')
        if isinstance(anchor,list) and len(anchor)==3 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in anchor) and math.dist(origin,anchor)<=.65:
            self.local_anchors.append((tuple(origin),self.key(anchor),time.monotonic()))
            self.local_anchors=self.local_anchors[-60:]
        for p in message.get('sampled', [])[:256]:
            if len(p) == 3 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in p) and math.dist(origin,p) < 3.1:
                self.sensed.add(self.key(p))
        self.revision += 1
        self.nav_revision += 1
        self._path_cache.clear()

    def nearest(self, position, limit=1.2):
        if not self.nodes:
            return None
        key = min(self.nodes, key=lambda k: math.dist(self.nodes[k], position))
        return key if math.dist(self.nodes[key], position) <= limit else None

    def paths_from(self, position):
        start = self.nearest(position)
        # A current local sensor may validate an anchor beside a facade while
        # the geometrically closest rounded grid node is isolated/blocked.
        for origin,anchor,stamp in reversed(self.local_anchors):
            if time.monotonic()-stamp>4 or math.dist(origin,position)>.3:continue
            if not self.edges[anchor]:continue
            if frozenset((self.key(position),anchor)) in self.blocked:continue
            start=anchor;break
        if start is None:
            return {}, {}
        cache_key=(self.nav_revision,start)
        if cache_key in self._path_cache:return self._path_cache[cache_key]
        dist, prev = {start: 0}, {}
        todo = [(0, start)]
        while todo:
            cost, a = heapq.heappop(todo)
            if cost != dist[a]:
                continue
            for b in self.edges[a]:
                if self.within_mission(self.nodes[a]) and not self.within_mission(self.nodes[b]):continue
                delta = math.dist(self.nodes[a], self.nodes[b])
                delta += 2 * abs(self.nodes[a][2]-self.nodes[b][2])
                new = cost + delta
                if new < dist.get(b, float('inf')):
                    dist[b], prev[b] = new, a
                    heapq.heappush(todo, (new, b))
        if len(self._path_cache)>12:self._path_cache.clear()
        self._path_cache[cache_key]=(dist,prev)
        return dist, prev

    def path(self, position, target):
        dist, prev = self.paths_from(position)
        if target not in dist:
            return None
        keys = [target]
        while keys[-1] in prev:
            keys.append(prev[keys[-1]])
        return [list(self.nodes[k]) for k in reversed(keys)]

    def frontier_nodes(self):
        # A traversable point beyond the fully sampled local surface is an open
        # exploration edge. It is observed, never an unknown-space shortcut.
        return [k for k in self.nodes if k not in self.sensed and len(self.edges[k]) > 0]

    def within_mission(self, point):
        return self.home is None or math.hypot(point[0]-self.home[0],point[1]-self.home[1])<=self.search_radius

    def note_travel(self, position):
        self.travel[(math.floor(position[0]),math.floor(position[1]),self.elevation(position[2]))]+=1

    def wall_context(self, point, maximum=6.):
        level=self.elevation(point[2]);bx,by=math.floor(point[0]),math.floor(point[1])
        best=maximum;directions=set()
        for z,bins in self.wall_bins.items():
            if abs(z-level)>.6:continue
            for dx in range(-6,7):
                for dy in range(-6,7):
                    if (bx+dx,by+dy) in bins:
                        vx,vy=bx+dx+.5-point[0],by+dy+.5-point[1]
                        distance=math.hypot(vx,vy);best=min(best,distance)
                        if .65<distance<4.:
                            directions.add(('east' if vx>0 else 'west') if abs(vx)>abs(vy) else ('north' if vy>0 else 'south'))
        enclosure=int({'east','west'}<=directions)+int({'north','south'}<=directions)
        return best,enclosure

    def wall_distance(self, point, maximum=6.):return self.wall_context(point,maximum)[0]

    def view_gain(self, point):
        grid=self.maps.get(self.elevation(point[2]),{})
        unknown=total=0
        for dx in range(-4,5):
            for dy in range(-4,5):
                if dx*dx+dy*dy>16:continue
                key=(math.floor((point[0]+dx*.8)/CELL),math.floor((point[1]+dy*.8)/CELL))
                total+=1;unknown+=key not in grid
        return unknown/max(1,total)

    def unseen_walls(self, point, radius=3.2):
        """Observed wall cells near a point that no camera frame has inspected yet (0 without coverage data)."""
        if self.coverage is None:
            return 0
        now = time.monotonic()
        if now - self._unseen_time > 2.:
            self._unseen_cache.clear(); self._unseen_time = now
        level = self.elevation(point[2])
        key = (math.floor(point[0]), math.floor(point[1]), level)
        if key in self._unseen_cache:
            return self._unseen_cache[key]
        grid = self.maps.get(level, {})
        cx, cy = math.floor((key[0] + .5) / CELL), math.floor((key[1] + .5) / CELL)
        reach = int(radius / CELL)
        count = 0
        for dx in range(-reach, reach + 1):          # every cell: LiDAR walls are one cell thick
            for dy in range(-reach, reach + 1):
                if dx * dx + dy * dy > reach * reach:
                    continue
                cell = (cx + dx, cy + dy)
                if grid.get(cell, 0) > 0 and not self.coverage.wall_seen((cell[0] + .5) * CELL, (cell[1] + .5) * CELL):
                    count += 1
        self._unseen_cache[key] = count
        return count

    def candidates(self, position, reserved=(), limit=12, heading=0., sector=0, bias=None):
        dist, _ = self.paths_from(position)
        ranked=[]
        for key in self.frontier_nodes():
            if key not in dist:continue
            if self.failed_goals.get(key,0)>time.monotonic():continue
            p=self.nodes[key]
            if not self.within_mission(p) or any(math.dist(p,r)<3.0 for r in reserved):continue
            gain=sum((key[0]+dx,key[1]+dy,key[2]) not in self.sensed for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
            walls,enclosure=self.wall_context(p)
            structure=max(0.,1.-abs(walls-1.4)/4.6)
            bucket=(math.floor(p[0]),math.floor(p[1]),self.elevation(p[2]))
            revisit=min(8,self.travel.get(bucket,0))
            bearing=math.atan2(p[1]-position[1],p[0]-position[0])
            # Structure-adjacent unknown terrain beats empty-ground expansion.
            # No doorway coordinates, building identities, or geometry are supplied.
            lateral=backward=wrong_sector=0.
            if self.home:
                dx,dy=p[0]-self.home[0],p[1]-self.home[1]
                signed_lateral=-dx*math.sin(self.heading)+dy*math.cos(self.heading)
                lateral=abs(signed_lateral);wrong_sector=max(0.,-sector*signed_lateral)
                backward=max(0.,-dx*math.cos(self.heading)-dy*math.sin(self.heading))
            unseen=self.unseen_walls(p)
            score=3+gain+24*self.view_gain(p)+14*structure+9*enclosure+1.4*min(12,unseen)-.24*dist[key]-2*self.visits[key]-1.2*revisit+.9*math.cos(bearing-heading)-.35*lateral-1.2*backward-1.3*wrong_sector
            if bias:      # coordinator focus area: a soft pull, never a hard goal
                fx,fy,weight=bias
                score+=weight*max(0.,1.-math.hypot(p[0]-fx,p[1]-fy)/12.)
            ranked.append(dict(id=','.join(map(str,key)),key=key,point=p,cost=round(dist[key],2),score=score,unseen=unseen,
                               reason='Investigating observed opening' if enclosure else 'Camera has not inspected nearby walls' if unseen>=6 else 'Inspecting structure edge' if structure>.45 else 'Surveying new space'))
        ranked.sort(key=lambda c:(-c['score'],c['cost'],c['id']))
        chosen=[]
        for c in ranked:
            if all(math.dist(c['point'],other['point'])>1.6 for other in chosen):chosen.append(c)
            if len(chosen)>=limit:break
        return chosen

    def mark_blocked(self, position, path):
        if not path:
            return
        target=self.nearest(path[-1],limit=.7)
        if target is not None:self.failed_goals[target]=time.monotonic()+30
        a = self.nearest(position)
        b = self.nearest(path[0],limit=.5)
        if a is not None and b not in self.edges[a] and self.edges[a]:
            # The execution route may have compressed straight segments.
            # Invalidate the next local edge, not a nonexistent long shortcut.
            target=path[0];origin=self.nodes[a]
            dx,dy=target[0]-origin[0],target[1]-origin[1]
            b=max(self.edges[a],key=lambda k:(self.nodes[k][0]-origin[0])*dx+(self.nodes[k][1]-origin[1])*dy)
        if a is not None and b is not None and a != b:
            self.edges[a].discard(b); self.edges[b].discard(a)
            edge=frozenset((a,b));self.blocked.add(edge)
            self.block_expiry[edge]=time.monotonic()+20
            self.nav_revision+=1;self._path_cache.clear()

    def snapshot(self):
        layers=[]
        for z, grid in sorted(self.maps.items()):
            layers.append(dict(id=str(z),height=z,name='Launch height · 0 m' if z==0 else f'{z:+.1f} m above launch',
                               cells=[[c,r,1 if v>0 else 0] for (c,r),v in grid.items()]))
        area=sum(sum(v<=0 for v in g.values()) for g in self.maps.values())*CELL*CELL
        return dict(resolution=CELL,layers=layers,mappedArea=round(area,1),originZ=self.origin_z,
                    extentKnown=False,mission=dict(center=list(self.home) if self.home else None,radius=self.search_radius),frontiers=len(self.frontier_nodes()),revision=self.revision)


def compress_route(path):
    """Remove collinear waypoints only; every original checked edge stays on-route."""
    if len(path)<3:return path
    out=[path[0]]
    for a,b,c in zip(path,path[1:],path[2:]):
        ab=[b[i]-a[i] for i in range(3)];bc=[c[i]-b[i] for i in range(3)]
        cross=[ab[1]*bc[2]-ab[2]*bc[1],ab[2]*bc[0]-ab[0]*bc[2],ab[0]*bc[1]-ab[1]*bc[0]]
        if sum(v*v for v in cross)>1e-8 or sum(ab[i]*bc[i] for i in range(3))<=0:out.append(b)
    return out+[path[-1]]
