"""Observation-only exploration server. Scene geometry exists only in sensor adapters."""
import asyncio
import json
import io
import math
import os
from pathlib import Path
import queue
import time
from uuid import uuid4

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from PIL import Image
import uvicorn
import llm
from brain import Brain
from perception import Perception
from inspection import Coverage, SCAN_SIZE, ZOOM_SIZE, FUSE_RADIUS
from PIL import ImageDraw
from exploration import ObservedWorld, node_key, compress_route
from battery import SimBattery
from taxonomy import SCHEMA_VERSION, observation_label
import signalling

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'runtime';FRAMES=RUNTIME/'frames';EVIDENCE=str(RUNTIME/'evidence')
for directory in (FRAMES,Path(EVIDENCE)):directory.mkdir(parents=True,exist_ok=True)


class RobotState:
    def __init__(self,rid,idx):
        self.id=rid;self.idx=idx;self.x=self.y=self.z=self.th=self.v=0.0
        self.state='standby';self.task='Ready';self.path=[];self.goal=None
        self.home=None;self.frame=0;self.pending_frame=False;self.next_live=0
        self.frame_requested=0;self.frame_times=[];self.speed=2.;self.inspect_pending=0
        self.battery=SimBattery();self.effective_speed=2.;self.move_anchor=None;self.travel_anchor=None;self.survey_heading=0.;self.block_count=0;self.trail=[];self.retreating=False;self.next_retreat=0
        self.block_streak=0;self.block_anchor=None;self.last_block_reason=None
        self.next_inspect=6+idx*2;self.findings=0;self.odo=0;self.last_seen=None
        self.wait_until=0;self.last_move=0;self.returning=False;self.last_command=None
        self.scan_pending=0;self.zoom_pending=None;self.scan_cycle=0;self.next_scan=3+idx*.35;self.look=None

    def public(self,t):
        return dict(id=self.id,x=round(self.x,2),y=round(self.y,2),z=round(self.z,2),
                    th=self.th,v=round(self.v,2),state=self.state,task=self.task,
                    frame=self.frame,findings=self.findings,distance=round(self.odo,1),
                    online=self.last_seen is not None and t-self.last_seen<4,
                    path=self.path[:200],recovery=dict(blockedCount=self.block_count,consecutiveBlocks=self.block_streak,lastReason=self.last_block_reason),speedLimit=self.speed,effectiveSpeed=self.effective_speed,battery=self.battery.public(),seen=self.last_seen is not None,
                    cameraFps=round((len(self.frame_times)-1)/(self.frame_times[-1]-self.frame_times[0]),1) if len(self.frame_times)>1 and t-self.frame_times[-1]<3 else 0,
                    frameAge=round(t-self.frame_times[-1],2) if self.frame_times else None)


class Station:
    def __init__(self):
        self.world=ObservedWorld();self.robots={f'R{i+1}':RobotState(f'R{i+1}',i) for i in range(3)}
        self.started=False;self.paused=False;self.ue_connected=False;self.ue=None
        self.t0=time.monotonic();self.session=uuid4().hex;self.findings=[];self.feed=[]
        self.summary=None;self.inbox=queue.Queue();self.stats=dict(scans=0,frames=0,vision_calls=0,vision_ok=0,vision_errors=0,simFps=0)
        self.frames={};self.viewers={};self.auto_inspect=True;self.inspect_interval=float(os.environ.get('EQ_INSPECT_INTERVAL','1.0'));self._map_cache=None;self._map_time=-100
        self.coverage=Coverage();self.world.coverage=self.coverage
        self.brain=Brain(self)
        self.perception=Perception(lambda rid,result:self.post_async('vision',dict(robot=rid,**result)))
        self.report=None;self._res=None;self._res_t=-100
        self.view='R1';self.demo=False;self.sensor=None;self._next_sensor=0;self._next_heartbeat=0;self._command_seq=0;self._demo_last_scan={}

    @property
    def t(self):return time.monotonic()-self.t0
    def post_async(self,kind,payload):self.inbox.put((kind,payload))
    def post(self,kind,text,robot=None,**kwargs):
        self.feed.insert(0,dict(id=uuid4().hex[:12],t=round(self.t,1),kind=kind,text=text,robot=robot))
        del self.feed[100:]
    def to_ue(self,msg):
        if self.demo:
            r=self.robots.get(msg.get('id'))
            if r and msg['t']=='path':r.path=[list(p) for p in msg['pts']]
            if r and msg['t']=='stop':r.path=[];r.v=0
        elif self.ue:
            self.ue.write((json.dumps(msg)+'\n').encode())
    def position(self,r):return (r.x,r.y,r.z)

    def update_pose(self,s):
        r=self.robots.get(s.get('id'))
        if not r:return
        p=[s.get(k) for k in ('x','y','z')]
        if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in p):return
        if r.home is None:
            r.home=tuple(p);r.survey_heading=float(s.get('yaw',0))
            if self.world.home is None:self.world.home=tuple(p);self.world.heading=r.survey_heading
        elif math.dist(self.position(r),p)<3:r.odo+=math.dist(self.position(r),p)
        if r.move_anchor is None or math.dist(r.move_anchor,p)>.08:
            r.last_move=self.t;r.move_anchor=tuple(p)
        r.x,r.y,r.z=p;r.th=float(s.get('yaw',0));r.v=float(s.get('v',0));r.last_seen=self.t
        remaining=s.get('path_left')
        if isinstance(remaining,int) and remaining>=0 and r.path:
            r.path=r.path[-remaining:] if remaining else []
        # Consume a return trail only as the measured pose reaches it. Sending a
        # recovery command is not evidence that it executed successfully.
        if r.retreating and r.trail:
            closest=min(range(max(0,len(r.trail)-8),len(r.trail)),key=lambda i:(math.dist(r.trail[i],p),-i))
            if math.dist(r.trail[closest],p)<.18:r.trail=r.trail[:closest+1]
        if r.block_anchor is not None and math.dist(r.block_anchor,p)>=1.:
            r.block_streak=0;r.block_anchor=None
        if not r.retreating and (not r.trail or math.dist(r.trail[-1],p)>.25):
            r.trail.append(list(p));r.trail=r.trail[-600:]
        if self.world.origin_z is None:self.world.origin_z=r.z
        if r.travel_anchor is None or math.dist(r.travel_anchor,p)>=.5:
            self.world.note_travel(p);r.travel_anchor=tuple(p)

    def on_ue(self,m):
        kind=m.get('t')
        if kind=='hello':
            self.ue_connected=True;self.post('mission','Robots connected. Waiting for observations.')
            self.to_ue(dict(t='view',id=self.view))
        elif kind=='state':
            self.stats['simFps']=m.get('fps',0);self.stats['viewport']=m.get('view')
            self.stats['renderMs']=m.get('prof',{}).get('capture',0)
            for s in m.get('robots',[]):self.update_pose(s)
        elif kind=='scan':
            self.world.integrate_scan(m);self.stats['scans']+=1
        elif kind=='terrain':self.world.integrate_terrain(m)
        elif kind=='arrived':
            r=self.robots.get(m.get('id'))
            if r:
                if r.goal:self.world.visits[self.world.key(r.goal)]+=1
                r.path=[];r.goal=None;r.retreating=False
                if r.returning:r.state='standby';r.task='At start';r.returning=False
                elif r.state=='goto':r.state='paused';r.task='At selected point'
                else:r.task='Choosing next exploration edge'
        elif kind=='blocked':
            r=self.robots.get(m.get('id'))
            if r:
                if m.get('reason')!='another robot nearby':self.world.mark_blocked(self.position(r),r.path)
                self.to_ue(dict(t='stop',id=r.id));r.path=[];r.goal=None;r.wait_until=self.t+.5
                r.retreating=False;r.block_count+=1
                if r.block_anchor is None or math.dist(r.block_anchor,self.position(r))>=1.:
                    r.block_anchor=self.position(r);r.block_streak=0
                r.block_streak+=1;r.last_block_reason=m.get('reason','route obstructed')
                reasons=self.stats.setdefault('blockReasons',{});reasons[r.last_block_reason]=reasons.get(r.last_block_reason,0)+1
                r.wait_until=self.t+min(4.,.5*2**min(3,r.block_streak-1))
                r.task='Path blocked · finding another way'
                self.post('navigation',f'Route blocked: {r.last_block_reason}.',r.id)
        elif kind=='frame':self.on_frame(m)

    def on_frame(self,m):
        r=self.robots.get(m.get('id'))
        if not r:return
        if m.get('skipped'):
            if m.get('purpose')=='zoom' and r.zoom_pending:
                self.coverage.record(r.zoom_pending['target'],'unreachable',now=self.t)
                self.drop_zoom(r)
            return
        path=Path(m.get('path','')).resolve()
        raw=(RUNTIME/'frames_raw').resolve()
        if not path.is_relative_to(raw):return
        self.stats['frames']+=1
        if m.get('purpose')=='live':
            r.pending_frame=False
            try:
                with Image.open(path) as im:
                    output=io.BytesIO();im.convert('RGB').save(output,format='JPEG',quality=92)
                self.frames[r.id]=output.getvalue();r.frame+=1
                r.frame_times.append(self.t);r.frame_times=r.frame_times[-30:]
                path.unlink(missing_ok=True)
            except OSError:pass
        elif m.get('purpose')=='scan':self.on_scan_frame(r,m,path)
        elif m.get('purpose')=='zoom':self.on_zoom_frame(r,m,path)
        elif m.get('purpose')=='inspect':
            r.inspect_pending=0
            meta=dict(path=str(path),x=m['x'],y=m['y'],z=m['z'],yaw=m['yaw'],t=self.t,session=self.session)
            if self.perception.submit(r.id,str(path),meta):self.stats['vision_calls']+=1

    def on_vision(self,result):
        r=self.robots[result['robot']];meta=result['meta']
        if meta.get('session',self.session)!=self.session:return
        if result.get('stage')=='scan':return self.on_scan_result(r,result)
        if result.get('stage')=='zoom':return self.on_zoom_result(r,result)
        if not result['ok']:
            self.stats['vision_errors']+=1
            self.post('vision','Image analysis failed; a later observation may be analyzed.',r.id);return
        self.stats['vision_ok']+=1
        if result['visibility']=='unassessable':
            self.post('vision','Image too unclear to classify.',r.id);return
        for index,observation in enumerate(result['defects']):
            if observation['confidence']<.45:continue
            # Recording pose is honest; no invented depth or seeded element match. A crack seen again
            # from nearly the same pose and heading is the same observation, not a new one.
            if any(f.get('structuralElement')==observation['structuralElement'] and math.dist((f['x'],f['y'],f['z']),
                         (meta['x'],meta['y'],meta['z']))<1.5 and abs(math.remainder(f.get('yaw',0)-meta.get('yaw',0),math.tau))<.6
                   for f in self.findings):continue
            self.add_visual(r,observation,result,meta['x'],meta['y'],str(self.world.elevation(meta['z'])),first=index==0)
        Path(meta['path']).unlink(missing_ok=True)

    # ------------------------------------------------------------------ two-stage PTZ inspection
    def request_scan(self,r,manual=False):
        """Wide frame from the pan-tilt head, aimed where the most observed-but-uninspected surface is."""
        if self.demo or not self.ue_connected or not self.perception.ready:return False
        if r.scan_pending and self.t-r.scan_pending<4:return False
        level=self.world.elevation(r.z);_,enclosed=self.world.wall_context(self.position(r))
        pan,pitch,score,unseen=self.coverage.choose_view(self.world,r,level,enclosed>0,r.scan_cycle)
        if manual:pan,pitch=0.,10.
        r.scan_cycle+=1;r.scan_pending=self.t;r.next_scan=self.t+self.inspect_interval
        r.look=dict(pan=pan,pitch=pitch,unseen=unseen,t=round(self.t,1))
        self.to_ue(dict(t='frame',id=r.id,purpose='scan',w=SCAN_SIZE[0],h=SCAN_SIZE[1],pan=pan,pitch=pitch,fov=78,depth=True,
                        seq=round(self.t*100),tag='manual' if manual else None))
        return True

    def on_scan_frame(self,r,m,path):
        r.scan_pending=0
        cam=m.get('cam') or [r.x,r.y,r.z+1.1,0,0,78]
        self.coverage.add_rays(cam[:3],m.get('rays'))
        meta=dict(path=str(path),x=m['x'],y=m['y'],z=m['z'],yaw=m['yaw'],cam=cam,rays=m.get('rays') or [],t=self.t,session=self.session,manual=m.get('tag')=='manual')
        if r.zoom_pending or not self.perception.submit(r.id,str(path),meta,'scan'):
            path.unlink(missing_ok=True);return
        self.stats['vision_calls']+=1

    def on_scan_result(self,r,result):
        meta=result['meta'];keep=False
        try:
            if not result['ok']:
                self.stats['vision_errors']+=1;self.stats['lastVisionError']=str(result.get('error'))[:160];return
            self.stats['vision_ok']+=1
            if r.zoom_pending:return
            for region in result['regions']:
                target,size=self.coverage.locate(region,result['size'],meta['rays'],meta['cam'][:3])
                if target is None:continue
                seen=self.coverage.already(target,self.t)
                if seen:
                    if seen['outcome']=='crack' and seen.get('finding'):
                        f=next((f for f in self.findings if f['id']==seen['finding']),None)
                        if f:f['sightings']=f.get('sightings',1)+1
                    continue
                r.zoom_pending=dict(target=target,size=size,t=self.t,context=meta['path'],box=region['box'],wideScore=region['score'],
                                    cam=meta['cam'],pose=[meta['x'],meta['y'],meta['z']],yaw=meta['yaw'])
                keep=True
                self.to_ue(dict(t='frame',id=r.id,purpose='zoom',w=ZOOM_SIZE[0],h=ZOOM_SIZE[1],target=target,size=size,seq=round(self.t*100)))
                self.stats['zooms']=self.stats.get('zooms',0)+1
                return
            if meta.get('manual'):self.post('vision','Camera checked: no crack-like region in view.',r.id)
        finally:
            if not keep:Path(meta['path']).unlink(missing_ok=True)

    def drop_zoom(self,r):
        if r.zoom_pending and r.zoom_pending.get('context'):Path(r.zoom_pending['context']).unlink(missing_ok=True)
        r.zoom_pending=None

    def on_zoom_frame(self,r,m,path):
        z=r.zoom_pending
        if not z:
            path.unlink(missing_ok=True);return
        meta=dict(path=str(path),x=m['x'],y=m['y'],z=m['z'],yaw=m['yaw'],t=self.t,session=self.session,zoom=z,distance=m.get('distance'),cam=m.get('cam'))
        if not self.perception.submit(r.id,str(path),meta,'zoom'):
            path.unlink(missing_ok=True);self.drop_zoom(r)

    def on_zoom_result(self,r,result):
        meta=result['meta'];z=meta['zoom']
        try:
            if not result['ok']:
                self.stats['vision_errors']+=1;self.stats['lastVisionError']=str(result.get('error'))[:160];return
            self.stats['vision_ok']+=1
            target=z['target']
            defects=[d for d in result['defects'] if d['confidence']>=.45]
            if not defects or result['visibility']=='unassessable':
                self.coverage.record(target,'cleared',now=self.t);self.stats['cleared']=self.stats.get('cleared',0)+1;return
            d=defects[0]
            # one crack seen from several places is one finding: depth-grid points scatter ~0.5-1 m with range
            near=sorted((f for f in self.findings if f.get('positionType')=='surface_point' and math.dist((f['x'],f['y'],f['z']),target)<FUSE_RADIUS),key=lambda f:math.dist((f['x'],f['y'],f['z']),target))
            if near:
                self.fuse(near[0],d);self.coverage.record(target,'crack',near[0]['id'],now=self.t);return
            f=self.add_visual(r,d,result,target[0],target[1],str(self.world.elevation(meta['z'])),surface=target,zoom=z,distance=meta.get('distance'))
            self.coverage.record(target,'crack',f['id'],now=self.t)
        finally:
            Path(meta['path']).unlink(missing_ok=True)
            if r.zoom_pending is z:self.drop_zoom(r)
            elif z.get('context'):Path(z['context']).unlink(missing_ok=True)

    def fuse(self,f,d):
        """Another close-up of the same surface point: average the model's class probabilities over the views."""
        n=f.get('views',1)
        for key,names in (('elementProbabilities',('wall','beam','slab','column')),('riskProbabilities',('low','medium','high'))):
            old,new=f.get(key) or {},d.get(key) or {}
            if not old or not new:continue
            f[key]={k:round((old.get(k,0)*n+new.get(k,0))/(n+1),3) for k in names}
        f['views']=n+1;f['conf']=max(f['conf'],d['confidence'])
        if f.get('labelSource')!='team' and f.get('elementProbabilities') and f.get('riskProbabilities'):
            element=max(f['elementProbabilities'],key=f['elementProbabilities'].get)
            risk=max(f['riskProbabilities'],key=f['riskProbabilities'].get)
            f.update(structuralElement=element,element=element,damageRiskLevel=risk,severity=risk,
                     elementConfidence=f['elementProbabilities'][element],riskConfidence=f['riskProbabilities'][risk])
            f['label']=observation_label(f)

    def add_visual(self,r,d,result,x,y,level,first=True,surface=None,zoom=None,distance=None):
        fid=f'{self.session[:6]}-{len(self.findings)+1:03}'
        image=Path(EVIDENCE)/f'{fid}.jpg';image.write_bytes(result['jpeg'])
        context=None
        if zoom:
            try:
                with Image.open(zoom['context']) as wide:
                    wide=wide.convert('RGB');draw=ImageDraw.Draw(wide);b=zoom['box']
                    draw.rectangle([b[0],b[1],b[2],b[3]],outline=(255,196,0),width=3)
                    wide.save(Path(EVIDENCE)/f'{fid}-context.jpg',quality=85);context=f'/evidence/{fid}-context.jpg'
            except OSError:pass
        attention=None
        if result.get('heatmap'):
            (Path(EVIDENCE)/f'{fid}-attention.jpg').write_bytes(result['heatmap']);attention=f'/evidence/{fid}-attention.jpg'
        f=dict(id=fid,code=fid,kind='visual',label=observation_label(d),schemaVersion=SCHEMA_VERSION,
               **{k:d[k] for k in ('crackType','structuralElement','materialType','damageRiskLevel')},
               element=d['structuralElement'],severity=d['damageRiskLevel'],conf=d['confidence'],
               x=x,y=y,z=surface[2] if surface else result['meta']['z'] if 'meta' in result else r.z,level=level,building=None,
               robot=r.id,t=round(self.t,1),review='pending',visibility=result['visibility'],
               image=f'/evidence/{fid}.jpg',boxes=[dict(box=d['box'],type=observation_label(d),conf=d['confidence'])],
               scene=result['scene'],model=result['model'],latency=round(result['latency'],3),
               positionType='surface_point' if surface else 'recording_pose',labelSource='model',yaw=result['meta'].get('yaw',0) if 'meta' in result else r.th,
               attention=attention,elementConfidence=d.get('elementConfidence'),riskConfidence=d.get('riskConfidence'),
               elementProbabilities=d.get('elementProbabilities'),riskProbabilities=d.get('riskProbabilities'),
               context=context,views=1,sightings=1,cameraDistance=distance,
               robotPose=[round(v,2) for v in zoom['pose']] if zoom else None)
        self.findings.insert(0,f);r.findings+=1
        self.post('finding',f"New {f['damageRiskLevel']} crack on a {f['structuralElement']} (close-up{f' at {distance:.1f} m' if distance else ''}).",r.id)
        return f

    def review(self,fid,review,note=None,labels=None):
        if review not in ('pending','confirmed','rejected'):return
        f=next((f for f in self.findings if f['id']==fid),None)
        if not f:return
        if labels is not None and not isinstance(labels,dict):return
        if labels:
            from taxonomy import LABELS
            for k in ('crackType','structuralElement','materialType','damageRiskLevel'):
                if labels.get(k) not in LABELS[k]:return
            f.setdefault('modelAssessment',{k:f[k] for k in ('crackType','structuralElement','materialType','damageRiskLevel')})
            f.update(labels);f['element']=f['structuralElement'];f['severity']=f['damageRiskLevel']
            f['label']=observation_label(f);f['labelSource']='team'
        f['review']=review
        if note is not None:f['note']=str(note)[:2000]

    def start_mission(self):
        if self.started:return
        if not self.ue_connected:return
        self.started=True;self.paused=False
        for r in self.robots.values():r.state='exploring';r.task='Exploring';r.last_move=self.t
        self.post('mission','Exploration started. Map extent is unknown.')

    def command(self,rid,cmd):
        r=self.robots.get(rid)
        if not r:return
        if cmd in ('pause','stop'):
            self.to_ue(dict(t='stop',id=r.id));r.path=[];r.goal=None
            r.retreating=False
            r.state='stopped' if cmd=='stop' else 'paused';r.task='Stopped' if cmd=='stop' else 'Paused'
        elif cmd=='resume':
            if not self.started or not self.ue_connected:return
            r.state='exploring';r.task='Exploring';r.returning=False;r.last_move=self.t
        elif cmd=='home':
            # Returning cannot release a stopped robot.
            if r.state=='stopped':return
            key=self.world.nearest(r.home) if r.home else None
            path=self.world.path(self.position(r),key) if key else None
            if path:
                r.returning=True;r.state='returning';r.task='Returning to start';self.dispatch(r,path)
            else:r.task='No observed route to start';self.command(r.id,'pause')

    def dispatch(self,r,path):
        if len(path)<2:return False
        # Longer straight segments remove 40 cm stop/turn churn without shortcuts.
        grade=max(abs(b[2]-a[2])/max(.01,math.hypot(b[0]-a[0],b[1]-a[1])) for a,b in zip(path,path[1:]))
        near_wall=self.world.wall_distance(path[-1])<1.2
        r.effective_speed=min(r.speed,.8 if grade>.25 else 1.2 if near_wall else r.speed)
        if math.dist(self.position(r),path[0])>.04:path=[list(self.position(r))]+path
        route=compress_route(path)
        r.path=route[1:];r.goal=path[-1];r.last_move=self.t;r.move_anchor=self.position(r)
        self.to_ue(dict(t='path',id=r.id,pts=r.path,speed=r.effective_speed));return True

    def retreat(self,r):
        """Reverse a short actually-traversed route when the local graph disconnects.

        No new geometry is assumed. Unreal's bumper/support checks still apply.
        Paused/stopped robots never enter this recovery path.
        """
        if r.state!='exploring' or r.path or self.t<r.next_retreat or len(r.trail)<3:return False
        reverse=[list(self.position(r))];length=0.
        for index in range(len(r.trail)-1,-1,-1):
            point=r.trail[index];delta=math.dist(reverse[-1],point)
            if delta<.04:continue
            if delta>.7:break
            reverse.append(point);length+=delta
            if length>=1.8:break
        if length<.5:return False
        if not self.dispatch(r,reverse):return False
        r.retreating=True;r.next_retreat=self.t+8
        r.effective_speed=min(.6,r.speed)
        self.to_ue(dict(t='speed',id=r.id,speed=r.effective_speed))
        r.task='Retracing observed route';return True

    def goto(self,rid,target):
        r=self.robots.get(rid)
        if not r or not self.started or r.state=='stopped' or not isinstance(target,list) or len(target)!=3:return False
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in target):return False
        if not self.world.within_mission(target):return False
        key=self.world.nearest(target,limit=.6)
        path=self.world.path(self.position(r),key) if key else None
        if path:
            r.state='goto';r.task='Moving to selected point';self.dispatch(r,path);return True
        return False

    def on_brain(self,p):
        self.brain.apply(p)

    def reinspect(self):
        """Coordinator asked for a second close-up: the nearest free robot within zoom range takes it from its own angle."""
        for fid in list(self.brain.reinspect):
            f=next((f for f in self.findings if f['id']==fid),None)
            if not f or f.get('views',1)>=2 or f['review']!='pending':
                self.brain.reinspect.remove(fid);continue
            target=[f['x'],f['y'],f['z']]
            pose=f.get('robotPose') or target
            options=[r for r in self.robots.values() if not r.zoom_pending and r.state in ('exploring','goto') and r.last_seen is not None
                     and 1.<math.dist(self.position(r),target)<9. and abs(r.z-pose[2])<1.5]
            # a different viewpoint adds information; the same pose would repeat the first photo
            options=[r for r in options if math.dist(self.position(r),pose)>1.2]
            if not options:continue
            r=min(options,key=lambda o:math.dist(self.position(o),target))
            r.zoom_pending=dict(target=target,size=1.6,t=self.t,context=None,box=None,wideScore=None,cam=None,pose=list(self.position(r)),yaw=r.th,recheck=fid)
            self.to_ue(dict(t='frame',id=r.id,purpose='zoom',w=ZOOM_SIZE[0],h=ZOOM_SIZE[1],target=target,size=1.6,seq=round(self.t*100)))
            self.brain.reinspect.remove(fid)
            self.post('coordinator',f'{r.id} re-photographing {fid} from another angle.',r.id)

    def tick(self,dt):
        while not self.inbox.empty():
            kind,p=self.inbox.get()
            if kind=='vision':self.on_vision(p)
            elif kind=='brain':self.on_brain(p)
            elif kind=='report':
                self.report=dict(text=p['text'],source='model' if p['ok'] else 'rules',t=round(self.t,1))
                self.post('coordinator','Mission report ready.')
        if self.demo:self.demo_tick(dt)
        if not self.ue_connected:return
        if self.t>=self._next_heartbeat:
            self._next_heartbeat=self.t+1;self.to_ue(dict(t='heartbeat'))
        for r in self.robots.values():
            if r.last_seen is not None:
                at_dock=r.state=='standby' and r.home and math.dist(self.position(r),r.home)<.8
                r.battery.step(dt,r.v,charging=at_dock)
                if r.battery.percent<20 and r.state in ('exploring','goto'):
                    self.command(r.id,'home');self.post('battery',f'{r.id} returning for simulated battery reserve.',r.id)
                if r.battery.percent<=2 and r.state not in ('stopped','standby'):
                    self.command(r.id,'stop');r.task='Battery depleted · stopped'
            if r.last_seen is None or self.t-r.last_seen>4:
                if r.state in ('exploring','returning','goto'):
                    self.command(r.id,'stop');r.task='Connection lost · resume when ready'
                continue
            if not self.demo:
                # One outstanding capture, latest-frame delivery, and only subscribed cameras.
                viewers=[q for rid,q in self.viewers.values() if rid==r.id]
                if r.pending_frame and self.t-r.frame_requested>4:r.pending_frame=False
                if viewers and self.t>=r.next_live and not r.pending_frame:
                    quality='detail' if 'detail' in viewers else 'balanced' if 'balanced' in viewers else 'fast'
                    w,h,interval={'fast':(480,270,.16),'balanced':(640,360,.2),'detail':(1280,720,.16)}[quality]
                    r.next_live=self.t+interval;r.pending_frame=True;r.frame_requested=self.t
                    self.to_ue(dict(t='frame',id=r.id,w=w,h=h,purpose='live',seq=round(self.t*100)))
            if not self.started:continue
            if r.state=='exploring' and self.world.home and not self.world.within_mission(self.position(r)):
                self.command(r.id,'home');r.task='Returning inside search radius'
            if r.state=='exploring' and not r.path and self.t>=r.wait_until:
                reserved=[o.goal for o in self.robots.values() if o is not r and o.goal]
                candidates=self.world.candidates(self.position(r),reserved,heading=r.th,sector=1-r.idx,bias=self.brain.bias_for(r.id))
                if r.block_streak>=3 and self.retreat(r):continue
                if candidates:
                    c=candidates[0];path=self.world.path(self.position(r),c['key'])
                    if path and self.dispatch(r,path):r.task=c['reason']
                else:
                    if not self.retreat(r):r.task='Waiting for reachable frontier';r.wait_until=self.t+.75
            if r.path and self.t-r.last_move>5:
                self.on_ue(dict(t='blocked',id=r.id,reason='no measured progress for 5 seconds'))
            if not self.demo and self.auto_inspect:
                if r.zoom_pending and self.t-r.zoom_pending['t']>6:self.drop_zoom(r)
                if r.state in ('exploring','goto','returning') and self.t>=r.next_scan and not r.zoom_pending:
                    self.request_scan(r)
        if self.started and not self.demo:
            if self.brain.due():self.brain.request()
            if self.brain.reinspect:self.reinspect()

    def inspect(self,rid):
        """Operator 'Analyze frame': a forward wide frame, zoomed on anything the gate nominates."""
        r=self.robots.get(rid)
        if not r or r.zoom_pending:return False
        return self.request_scan(r,manual=True)

    def set_speed(self,rid,value):
        r=self.robots.get(rid)
        if not r or not isinstance(value,(int,float)) or not math.isfinite(value):return
        r.speed=round(max(.2,min(3.,value)),1)
        r.effective_speed=min(r.effective_speed,r.speed) if r.path else r.speed
        self.to_ue(dict(t='speed',id=rid,speed=r.effective_speed))

    def telemetry(self):
        return dict(type='telemetry',session=self.session,t=round(self.t,1),started=self.started,
                    connected=self.ue_connected,demo=self.demo,
                    robots=[r.public(self.t) for r in self.robots.values()],findings=self.findings,
                    activity=self.feed,summary=self.summary,vision=self.perception.describe(),stream=signalling.relay.status(),ai={**llm.configuration(),
                    'coordinatorBusy':self.brain.busy,'coordinatorCalls':self.brain.calls,
                    'coordinatorFallbacks':self.brain.fallbacks,'visionBusy':sum(bool(v) for v in list(self.perception.busy.values()))},
                    brain=self.brain.public(),report=self.report,resources=self.resources(),
                    inspection=dict(self.coverage.public(),interval=self.inspect_interval,looks={r.id:r.look for r in self.robots.values()}),
                    stats=self.stats,view=self.view,settings=dict(autoInspect=self.auto_inspect,searchRadius=self.world.search_radius),navigation=dict(policy='structure_frontier',blockedEvents=sum(r.block_count for r in self.robots.values())))

    def resources(self):
        """RAM / GPU use of this machine, sampled every 5 s (the operator asked to watch the cost)."""
        if self.t-self._res_t>=5:
            self._res_t=self.t
            import threading
            threading.Thread(target=self._sample_resources,daemon=True).start()
        return self._res

    def _sample_resources(self):
        out={}
        try:
            with open('/proc/meminfo') as fh:info={k:int(v.split()[0]) for k,v in (line.split(':',1) for line in fh) if k in ('MemTotal','MemAvailable')}
            out['ramUsedGb']=round((info['MemTotal']-info['MemAvailable'])/2**20,1);out['ramTotalGb']=round(info['MemTotal']/2**20,1)
        except (OSError,ValueError,KeyError):pass
        try:
            import subprocess
            q=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],
                             capture_output=True,text=True,timeout=2).stdout.strip().split(',')
            out.update(gpuMemUsedGb=round(int(q[0])/1024,2),gpuMemTotalGb=round(int(q[1])/1024,2),gpuUtil=int(q[2]))
        except (OSError,ValueError,IndexError,Exception):pass
        try:
            import resource
            out['stationRssMb']=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        except Exception:pass
        self._res=out

    def enable_demo(self):
        from demo_sensor import DemoSensor
        self.sensor=DemoSensor();self.demo=True;self.ue_connected=True
        for r,p in zip(self.robots.values(),self.sensor.spawn()):self.update_pose(dict(id=r.id,x=p[0],y=p[1],z=p[2],yaw=0,v=0))

    def demo_tick(self,dt):
        for r in self.robots.values():
            r.v=0
            if r.path:
                target=r.path[0];d=math.dist(self.position(r),target);step=min(d,r.effective_speed*dt)
                if d>.001:
                    p=[a+(b-a)*step/d for a,b in zip(self.position(r),target)]
                    r.th=math.atan2(target[1]-r.y,target[0]-r.x)
                    if self.sensor.clear(self.position(r),p):
                        self.update_pose(dict(id=r.id,x=p[0],y=p[1],z=p[2],yaw=r.th,v=r.effective_speed))
                    else:self.on_ue(dict(t='blocked',id=r.id))
                if r.path and d<=step+.05:
                    r.path.pop(0)
                    if not r.path:self.on_ue(dict(t='arrived',id=r.id))
            r.last_seen=self.t
        if self.t>=self._next_sensor:
            self._next_sensor=self.t+.8
            for r in self.robots.values():
                last=self._demo_last_scan.get(r.id)
                if last and math.dist(last[:3],self.position(r))<.25 and abs(last[3]-r.th)<.15:
                    continue
                self._demo_last_scan[r.id]=(*self.position(r),r.th)
                self.on_ue(dict(t='scan',id=r.id,**self.sensor.scan(self.position(r),r.th)))
                self.on_ue(dict(t='terrain',id=r.id,**self.sensor.terrain(self.position(r))))

    def snapshot_full(self):
        # Map serialization is shared across clients and capped at once per second.
        if self._map_cache is None or self.t-self._map_time>=1:
            self._map_cache=self.world.snapshot();self._map_time=self.t
        return dict(self.telemetry(),type='snapshot',map=dict(self._map_cache,inspected=self.coverage.layer(),inspectedCell=.4))


st=Station();app=FastAPI();app.include_router(signalling.router)

@app.get('/api/status')
async def status():return dict(connected=st.ue_connected,started=st.started,demo=st.demo,t=st.t,stats=st.stats,ai=llm.configuration(),vision=st.perception.describe(),stream=signalling.relay.status())
@app.get('/api/brain/traces')
async def brain_traces(limit:int=10):return dict(model=llm.model_card(),provider=llm.configuration(),traces=st.brain.traces[:max(1,min(20,limit))])
@app.get('/api/testbed')
async def testbed():
    path=RUNTIME/'testbed_status.json'
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return dict(active=False)
@app.get('/api/snapshot')
async def snapshot():return st.snapshot_full()
@app.get('/api/navigation')
async def navigation():
    result={}
    for rid,r in st.robots.items():
        distances,_=st.world.paths_from(st.position(r))
        nearest=st.world.nearest(st.position(r))
        result[rid]=dict(nearest=list(nearest) if nearest else None,
            anchor=st.world.nodes.get(nearest),reachableNodes=len(distances),
            reachableFrontiers=sum(k in distances for k in st.world.frontier_nodes()),
            availableCandidates=len(st.world.candidates(st.position(r))),blocked=r.block_count)
    return dict(nodes=len(st.world.nodes),sensed=len(st.world.sensed),robots=result)

@app.get('/frames/{name}')
def frame(name:str):
    try:return Response(st.frames[Path(name).stem] if Path(name).stem in st.frames else (FRAMES/Path(name).name).read_bytes(),media_type='image/jpeg',headers={'Cache-Control':'no-store'})
    except OSError:return Response(status_code=404)
@app.get('/stream/{rid}')
async def stream(rid:str,quality:str='balanced'):
    if rid not in st.robots or quality not in ('fast','balanced','detail'):return Response(status_code=404)
    async def frames():
        token=uuid4().hex;st.viewers[token]=(rid,quality);last=-1
        try:
            while True:
                r=st.robots[rid];data=st.frames.get(rid)
                if data and r.frame!=last:
                    last=r.frame
                    yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n'
                await asyncio.sleep(.025)
        finally:st.viewers.pop(token,None)
    return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame',
                             headers={'Cache-Control':'no-store','X-Accel-Buffering':'no'})

app.mount('/evidence',StaticFiles(directory=EVIDENCE))

@app.websocket('/ws')
async def ws(sock:WebSocket):
    await sock.accept()
    async def send():
        count=0
        while True:
            await sock.send_json(st.snapshot_full() if count%4==0 else st.telemetry())
            count+=1;await asyncio.sleep(.25)
    task=asyncio.create_task(send())
    try:
        while True:
            m=await sock.receive_json();kind=m.get('type')
            if kind=='start':st.start_mission()
            elif kind=='cmd':st.command(m.get('robot'),m.get('cmd'))
            elif kind=='all':
                for rid in st.robots:st.command(rid,m.get('cmd'))
            elif kind=='goto':
                ok=st.goto(m.get('robot'),m.get('point',[]))
                await sock.send_json(dict(type='ack',text='Moving along the observed route.' if ok else 'No observed route to that point. Choose a mapped, reachable location.'))
            elif kind=='speed':st.set_speed(m.get('robot'),m.get('value'))
            elif kind=='camera':
                if m.get('robot') in st.robots:st.view=m['robot'];st.to_ue(dict(t='view',id=st.view))
            elif kind=='settings':
                if isinstance(m.get('autoInspect'),bool):st.auto_inspect=m['autoInspect']
                radius=m.get('searchRadius')
                if isinstance(radius,(int,float)) and math.isfinite(radius):
                    st.world.search_radius=max(20,min(200,radius));st._map_time=-100
                    for r in st.robots.values():
                        if r.state=='exploring' and r.goal and not st.world.within_mission(r.goal):st.command(r.id,'pause');st.command(r.id,'resume')
            elif kind=='inspect':
                ok=st.inspect(m.get('robot'))
                await sock.send_json(dict(type='ack',text='Image queued for the crack model.' if ok else 'Crack model still loading or already analysing this camera.'))
            elif kind=='review':st.review(m.get('id'),m.get('review'),m.get('note'),m.get('labels'))
            elif kind=='brain':
                text=str(m.get('text','')).strip()[:400]
                ok=bool(text) and st.started and st.brain.request('operator',operator=text)
                if ok:st.post('operator',text)
                await sock.send_json(dict(type='ack',text='Instruction sent to the coordinator.' if ok else
                                          'Coordinator busy or mission not started; try again in a few seconds.'))
            elif kind=='report':
                ok=st.brain.request_report()
                await sock.send_json(dict(type='ack',text='Writing the mission report.' if ok else 'Coordinator busy; try again shortly.'))
    except (WebSocketDisconnect,RuntimeError,ValueError,KeyError):pass
    finally:task.cancel()

async def ue_server():
    async def handle(reader,writer):
        if st.ue:
            writer.close();return
        st.ue=writer
        try:
            while line:=await reader.readline():
                try:st.on_ue(json.loads(line))
                except (ValueError,TypeError,KeyError):continue
        except (ConnectionError,asyncio.IncompleteReadError):pass
        finally:
            st.ue=None;st.ue_connected=False
            for rid in st.robots:st.command(rid,'stop')
            writer.close()
    server=await asyncio.start_server(handle,'127.0.0.1',7777,limit=2**22)
    async with server:await server.serve_forever()

async def loop():
    last=time.monotonic()
    while True:
        await asyncio.sleep(.1);now=time.monotonic();st.tick(min(.5,now-last));last=now

async def main():
    if os.environ.get('EQ_DEMO')=='1':st.enable_demo()
    else:st.perception.start()
    if os.environ.get('EQ_SERVE_DASHBOARD')=='1':
        app.mount('/',StaticFiles(directory=str(ROOT/'dashboard/dist'),html=True))
    tasks=[uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=8765,log_level='warning')).serve(),loop()]
    if not st.demo:tasks.append(ue_server())
    if os.environ.get('EQ_SERVE_DASHBOARD')=='1':
        tasks.append(uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=5173,log_level='warning')).serve())
    await asyncio.gather(*tasks)

if __name__=='__main__':asyncio.run(main())
