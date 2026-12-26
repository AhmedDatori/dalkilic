"""Private offline simulator. Only this adapter loads hidden scene geometry.

The controller gets the same local scans/terrain packets as the Unreal bridge.
Damage photos are examples, never AI predictions or semantic map annotations.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unreal/EQSim/Scripts'))
from terrain_sensor import sample_terrain


def inside(x,y,poly):
    hit=False
    for a,b in zip(poly,poly[1:]+poly[:1]):
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
            hit=not hit
    return hit


class DemoSensor:
    def __init__(self,scene=None):
        if scene is None:
            scene=json.loads((Path(__file__).resolve().parents[1]/'dashboard/src/data/world.json').read_text())
        self._scene=scene
        self._solids={}
        self._ground={}
        # This cache is hidden physics geometry, never a controller map.
        for key,level in scene['levels'].items():
            self._solids[key]=level['solids']

    def spawn(self):
        x,y=self._scene['home']
        return [(x,y+i*1.6,0.0) for i in (-1,0,1)]

    def surface(self,x,y,z):
        in_building=any(inside(x,y,b['poly']) for b in self._scene['buildings'])
        values=[0.0] if z<.7 and not in_building else []
        for p in self._scene['plans'].values():
            b=next(b for b in self._scene['buildings'] if b['id']==p['building'])
            if inside(x,y,b['poly']):
                in_stair=inside(x,y,p['stair'])
                # Stair voids have no floor except on landings/flights.
                if not in_stair or y<p['stair_entry'][1]+.55:
                    values.append(p['z']+.3)
            path=p['stair_path']
            for a,c in zip(path,path[1:]):
                dx,dy=c[0]-a[0],c[1]-a[1];den=dx*dx+dy*dy
                if den<1e-9:continue
                t=max(0,min(1,((x-a[0])*dx+(y-a[1])*dy)/den))
                if math.hypot(x-a[0]-t*dx,y-a[1]-t*dy)<.40:
                    values.append(a[2]+t*(c[2]-a[2]))
        close=[v for v in values if abs(v-z)<=.42]
        return max(close) if close else None

    def solid(self,x,y,z):
        xmin,ymin,xmax,ymax=self._scene['bounds']
        if x<xmin or x>xmax or y<ymin or y>ymax:return True
        levels=['G']
        if z>2.8:
            levels=[]
            for k,p in self._scene['plans'].items():
                if p['floor'] and p['z']+.25<=z<p['z']+p['height']:
                    levels.append(k)
        for key in levels:
            for a,b,c,d in self._solids.get(key,[]):
                if a<=x<=c and b<=y<=d:return True
        # Debris is physical occlusion, not a controller keepout map.
        for zone in self._scene['zones']:
            if zone.get('poly') and zone.get('kind') in ('rubble','collapse') and inside(x,y,zone['poly']):
                return True
        return False

    def clear(self,a,b):
        dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy) or 1
        for i in range(5):
            t=i/4
            for lateral in (-.30,0,.30):
                x=a[0]+dx*t-dy/length*lateral;y=a[1]+dy*t+dx/length*lateral
                if self.solid(x,y,a[2]+(b[2]-a[2])*t+.55):return False
        return True

    def terrain(self,position):
        return sample_terrain(position,self.surface,self.clear)

    def scan(self,position,yaw):
        x,y,z=position;ranges=[]
        for k in range(120):
            a=yaw+k*math.tau/120
            distance=12.0
            for n in range(1,81):
                d=n*.15
                if self.solid(x+math.cos(a)*d,y+math.sin(a)*d,z+.55):
                    distance=d;break
            ranges.append(distance)
        return dict(x=x,y=y,z=z,yaw=yaw,ranges=ranges,max=12.0)
