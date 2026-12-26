"""Local traversability sampler, shared by real-ray and offline sensor adapters.

height(x,y,z_ref) and clear(a,b) are bounded physical queries, not scene metadata.
No building/floor lookup, target hints, portal list or hidden route is accepted.
"""
import math
from collections import deque
from contact_safety import MAX_STEP

STEP = .4


def sample_terrain(origin, height, clear, radius=2.8):
    x,y,z=origin
    sx,sy=round(x/STEP)*STEP,round(y/STEP)*STEP
    # Rounding a pose near a facade can land the sample origin inside the wall.
    # Search neighbouring grid anchors instead of returning an empty local graph.
    anchors=sorted(((round(sx+dx*STEP,3),round(sy+dy*STEP,3)) for dx in (-1,0,1) for dy in (-1,0,1)),key=lambda p:math.hypot(p[0]-x,p[1]-y))
    start=None
    for ax,ay in anchors:
        az=height(ax,ay,z)
        if az is None:continue
        candidate=(ax,ay,round(az,3))
        if not clear(candidate,(ax+.02,ay,round(az,3))):continue
        distance=math.dist(origin,candidate)
        if distance>.65 or (distance>.01 and not clear(tuple(origin),candidate)):continue
        start=candidate;break
    if start is None:return dict(origin=list(origin),edges=[],sampled=[],anchor=None)
    queue=deque([start]); seen={start}; edges=[]; sampled=[]
    heights={}; clearances={}
    while queue and len(seen)<240:
        a=queue.popleft()
        horizontal=math.hypot(a[0]-x,a[1]-y)
        if horizontal>radius-.4:
            continue
        sampled.append(list(a))
        for dx,dy in ((STEP,0),(-STEP,0),(0,STEP),(0,-STEP),(STEP,STEP),(STEP,-STEP),(-STEP,STEP),(-STEP,-STEP)):
            bx,by=round(a[0]+dx,3),round(a[1]+dy,3)
            if math.hypot(bx-x,by-y)>radius or math.dist(a,origin)>3:
                continue
            cache=(bx,by,a[2])
            if cache not in heights:heights[cache]=height(bx,by,a[2])
            bz=heights[cache]
            if bz is None:
                # A 40 cm graph edge can cross two legal stair risers. Discover
                # its endpoint with bounded 10 cm support steps, not a vertical jump.
                bz=a[2]
                for part in range(1,7):
                    bz=height(a[0]+dx*part/6,a[1]+dy*part/6,bz)
                    if bz is None:break
                heights[cache]=bz
            if bz is None or abs(bz-a[2])>.42:
                continue
            b=(bx,by,round(bz,3))
            edge=frozenset((a,b))
            if edge not in clearances:clearances[edge]=clear(a,b)
            if math.dist(b,origin)>3 or not clearances[edge]:continue
            edges.append([list(a),list(b)])
            if b not in seen:
                seen.add(b);queue.append(b)
    return dict(origin=list(origin),edges=edges,sampled=sampled,anchor=list(start))
