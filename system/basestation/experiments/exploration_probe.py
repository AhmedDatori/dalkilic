"""Offline routing probe. Only the private physics/evaluator sees the scene catalogue.

Routes execute along observed graph edges. Decision count/path distance are useful
functional metrics; this is not a real-time Unreal traversal benchmark.
"""
import json
import math
from pathlib import Path
import sys
import time
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'unreal/EQSim/Scripts')]
from exploration import ObservedWorld,node_key
from demo_sensor import DemoSensor,inside


def probe(steps=100):
    sensor=DemoSensor();world=ObservedWorld();positions=sensor.spawn();world.home=positions[1]
    headings=[0.]*3;goals=[None]*3;travel=[0.]*3;entries={};start=time.monotonic()
    for step in range(steps):
        for index,position in enumerate(positions):
            world.integrate_scan(sensor.scan(position,headings[index]));world.integrate_terrain(sensor.terrain(position))
            candidates=world.candidates(position,[g for i,g in enumerate(goals)if g and i!=index],heading=headings[index],sector=1-index)
            if not candidates:goals[index]=None;continue
            choice=candidates[0];route=world.path(position,choice['key']);goals[index]=choice['point']
            for point in route:
                if math.dist(position,point)>.01:headings[index]=math.atan2(point[1]-position[1],point[0]-position[0])
                world.note_travel(point);travel[index]+=math.dist(position,point);position=point
            positions[index]=position;world.visits[world.key(position)]+=1
            # Evaluation only: these identities never enter candidate generation.
            for building in sensor._scene['buildings']:
                if inside(position[0],position[1],building['poly']) and building['id']not in entries:
                    entries[building['id']]=dict(decision=step,robot=index+1,position=position,distance=round(travel[index],1))
                    print('Entry:',building['id'],entries[building['id']],flush=True)
        if step%10==0:print('Decision',step,'positions',positions,flush=True)
        if len(entries)>=2:break
    return dict(entries=entries,decisions=step,travel=travel,nodes=len(world.nodes),wall_time=round(time.monotonic()-start,2),
                note='Offline observed-edge execution; hidden catalogue used only by physics/evaluator. Not an Unreal timing benchmark.')

if __name__=='__main__':
    result=probe();print(json.dumps(result,indent=2));Path('output/structure-exploration-probe.json').write_text(json.dumps(result,indent=2)+'\n')
