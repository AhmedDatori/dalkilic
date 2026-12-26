"""Read-only Unreal run evaluator. Scene identities are evaluation-only."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from demo_sensor import inside

scene=json.loads(Path('dashboard/src/data/world.json').read_text())
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--duration',type=float,default=240)
parser.add_argument('--output',default='output/live-navigation-check.json')
args=parser.parse_args()
start=time.monotonic();entries={};samples=[];session=None;mission_start=None
progress={};longest_idle={};max_radius={}


def camera(rid,name):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:5173/stream/{rid}?quality=balanced',timeout=5) as response:
            data=b''
            while len(data)<1000000:
                data+=response.read(1024)
                begin=data.find(b'\xff\xd8');end=data.find(b'\xff\xd9',begin+2)
                if begin>=0 and end>=0:
                    Path(f'output/{name}.jpg').write_bytes(data[begin:end+2]);return
    except Exception as error:print('Camera capture:',type(error).__name__,flush=True)

while time.monotonic()-start<args.duration:
    try:
        s=json.load(urllib.request.urlopen('http://127.0.0.1:5173/api/snapshot',timeout=10))
        navigation=json.load(urllib.request.urlopen('http://127.0.0.1:5173/api/navigation',timeout=10))
    except Exception as error:print(type(error).__name__,flush=True);time.sleep(2);continue
    if session is None:session=s['session']
    elif session!=s['session']:break
    if mission_start is None:
        mission_start=next((a['t']for a in s['activity']if a['text'].startswith('Exploration started.')),s['t'])
    center=s['map'].get('mission',{}).get('center')
    for robot in s['robots']:
        rid=robot['id'];p=[robot['x'],robot['y'],robot['z']]
        old=progress.get(rid)
        if old is None or math.dist(old[0],p)>.25 or robot['state']!='exploring':progress[rid]=(p,s['t'])
        longest_idle[rid]=max(longest_idle.get(rid,0),round(s['t']-progress[rid][1],1))
        if center:max_radius[rid]=max(max_radius.get(rid,0),round(math.dist(p[:2],center[:2]),2))
    samples.append(dict(missionElapsed=round(s['t']-mission_start,1),t=s['t'],area=s['map']['mappedArea'],robots=s['robots'],stats=s['stats'],navigation=navigation))
    for robot in s['robots']:
        for building in scene['buildings']:
            # A doorway/platform boundary alone does not count as entering.
            if building['id'] in ('B1','B2') and inside(robot['x'],robot['y'],building['poly']) and .15<robot['z']<1.:
                bounds=building['poly'];xs=[p[0]for p in bounds];ys=[p[1]for p in bounds]
                if min(robot['x']-min(xs),max(xs)-robot['x'],robot['y']-min(ys),max(ys)-robot['y'])<.6:continue
                key=building['id']+'-'+robot['id']
                if key not in entries:
                    entries[key]=dict(t=s['t'],missionElapsed=round(s['t']-mission_start,1),robot=robot['id'],building=building['id'],position=[robot['x'],robot['y'],robot['z']])
                    print('LIVE ENTRY',entries[key],flush=True);camera(robot['id'],f'{Path(args.output).stem}-entry-{key}')
    if len(samples)%10==0:print('t',round(s['t']),[(r['id'],r['x'],r['y'],r['z'],r['task'],r['distance'])for r in s['robots']],flush=True)
    Path(args.output).write_text(json.dumps(dict(session=session,entries=entries,longestIdleSeconds=longest_idle,maxRadiusMeters=max_radius,samples=samples,note='Read-only Unreal evaluation. Building identities are evaluation-only, never controller inputs.'),indent=2)+'\n')
    time.sleep(2)
