"""Conservative contact support for the 0.95 x 0.74 m wheel-legged robot.

This is a collision/contact model for kinematic locomotion, not a rigid-body
suspension or a validated articulated wheel-leg dynamics model.
"""
import math
import statistics

MAX_STEP=.20
MAX_SLOPE_DEG=35.
FOOTPRINT=((0.,0.),(.33,.29),(.33,-.29),(-.33,.29),(-.33,-.29),(.35,0.),(-.35,0.),(0.,.32),(0.,-.32))
BODY_HALF=(.52,.40,.435)
BODY_CENTER=.645


def contact_plane(samples):
    """Require distributed support; a single high rubble ray cannot lift the robot."""
    if len(samples)<6:return None
    median=statistics.median(p[2]for p in samples)
    samples=[p for p in samples if abs(p[2]-median)<=MAX_STEP+.04]
    if len(samples)<6:return None
    # Contact hull must surround the centre with a small stability margin.
    points=sorted(set((p[0],p[1])for p in samples))
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower=[];upper=[]
    for p in points:
        while len(lower)>1 and cross(lower[-2],lower[-1],p)<=0:lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper)>1 and cross(upper[-2],upper[-1],p)<=0:upper.pop()
        upper.append(p)
    hull=lower[:-1]+upper[:-1]
    if len(hull)<3:return None
    for a,b in zip(hull,hull[1:]+hull[:1]):
        if cross(a,b,(0,0))<.025*math.dist(a,b):return None
    n=len(samples);mx=sum(p[0]for p in samples)/n;my=sum(p[1]for p in samples)/n;mz=sum(p[2]for p in samples)/n
    xx=sum((x-mx)**2 for x,y,z in samples);yy=sum((y-my)**2 for x,y,z in samples);xy=sum((x-mx)*(y-my)for x,y,z in samples)
    xz=sum((x-mx)*(z-mz)for x,y,z in samples);yz=sum((y-my)*(z-mz)for x,y,z in samples)
    det=xx*yy-xy*xy
    if det<1e-8:return None
    gx=(xz*yy-yz*xy)/det;gy=(yz*xx-xz*xy)/det;z=mz-gx*mx-gy*my
    if math.hypot(gx,gy)>math.tan(math.radians(MAX_SLOPE_DEG)):return None
    if max(abs(p[2]-(z+gx*p[0]+gy*p[1]))for p in samples)>.12:return None
    return z,gx,gy


def segment_distance_xy(point,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1];d=dx*dx+dy*dy
    t=max(0.,min(1.,((point[0]-a[0])*dx+(point[1]-a[1])*dy)/d))if d else 0.
    return math.hypot(point[0]-a[0]-t*dx,point[1]-a[1]-t*dy)
