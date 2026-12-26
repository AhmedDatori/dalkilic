"""Unknown-world invariants and closed-loop discovery, with no Unreal/API calls."""
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'unreal/EQSim/Scripts'))
from exploration import ObservedWorld,node_key
from terrain_sensor import sample_terrain
from server import Station


class ExplorationTests(unittest.TestCase):
    def test_cold_start_has_no_world_catalogue_or_total(self):
        st=Station()
        try:
            snap=st.snapshot_full()
            self.assertEqual(snap['map']['layers'],[])
            self.assertEqual(st.brain.sectors(),{})
            self.assertFalse(snap['map']['extentKnown'])
            for secret in ('buildings','rooms','floors','coverage','B1','B2','stair_path'):
                self.assertNotIn('"'+secret+'"',json.dumps(snap))
        finally:st.brain.pool.shutdown();st.perception.pool.shutdown()

    def test_observations_cannot_supply_nonlocal_nodes_or_unseen_routes(self):
        world=ObservedWorld()
        world.integrate_terrain(dict(origin=[0,0,0],edges=[[[0,0,0],[.4,0,0]],[[90,0,0],[90.4,0,0]]],sampled=[[0,0,0]]))
        self.assertEqual(len(world.nodes),2)
        self.assertIsNone(world.path([0,0,0],node_key([90,0,0])))
        self.assertIsNotNone(world.path([0,0,0],node_key([.4,0,0])))
        world.mark_blocked([0,0,0],[[.4,0,0]])
        world.integrate_terrain(dict(origin=[0,0,0],edges=[[[0,0,0],[.4,0,0]]],sampled=[]))
        self.assertIsNone(world.path([0,0,0],node_key([.4,0,0])))

    def test_floor_layers_are_created_only_by_scans_at_new_heights(self):
        world=ObservedWorld()
        scan=dict(x=0,y=0,z=0,yaw=0,ranges=[1]*120,max=12)
        world.integrate_scan(scan)
        self.assertEqual(len(world.maps),1)
        self.assertNotIn('total',world.snapshot())
        world.integrate_scan(dict(scan,z=3.1))
        self.assertEqual(len(world.maps),2)
        self.assertNotIn('floor',json.dumps(world.snapshot()))

    def test_closed_loop_maps_hidden_corridor_and_climbs_observed_ramp(self):
        # Hidden surface has a turn and a rise. Controller only sees bounded
        # local edge samples. This is a sensor test, not an exported stair path.
        def height(x,y,z):
            if not (0<=x<=8 and abs(y)<.45):return None
            value=max(0,min(2,(x-3)*.5))
            return value if abs(value-z)<=.42 else None
        world=ObservedWorld();position=[0,0,0];visited=[]
        for _ in range(80):
            packet=sample_terrain(position,height,lambda a,b:True,radius=1.2)
            world.integrate_terrain(packet)
            candidates=world.candidates(position)
            if not candidates:break
            route=world.path(position,candidates[0]['key'])
            self.assertIsNotNone(route)
            for point in route:
                self.assertLessEqual(abs(point[2]-position[2]),.42)
                position=point;visited.append(point)
            world.visits[node_key(position)]+=1
        self.assertGreater(max(p[0] for p in visited),7)
        self.assertGreater(max(p[2] for p in visited),1.8)
        self.assertFalse(world.candidates(position))

    def test_stop_cannot_be_released_by_return_or_model(self):
        st=Station()
        try:
            r=st.robots['R1'];r.state='exploring'
            st.command('R1','stop');st.command('R1','home')
            st.on_brain(dict(ok=True,res=dict(focus={'R1':'0,0'},actions=[dict(robot='R1',do='resume')]),state=dict(sectors=[dict(id='0,0')]),operator='carry on'))
            self.assertEqual(r.state,'stopped');self.assertFalse(r.path)
        finally:st.brain.pool.shutdown();st.perception.pool.shutdown()

    def test_scene_sensor_can_observe_a_stair_without_exporting_its_route(self):
        from demo_sensor import DemoSensor
        sensor=DemoSensor()
        packet=sensor.terrain([7.6,17.6,2.027])
        self.assertGreater(max(b[2] for a,b in packet['edges']),2.5)
        self.assertEqual(set(packet),{'origin','edges','sampled','anchor'})
        self.assertTrue(all(math.dist(packet['origin'],b)<3.1 for a,b in packet['edges']))

    def test_bridge_disconnect_clears_paths_and_requires_recent_heartbeat(self):
        import importlib.util
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        bridge_path=Path(__file__).resolve().parents[2]/'unreal/EQSim/Scripts/eq_bridge.py'
        with patch.dict('sys.modules',{'unreal':MagicMock()}):
            spec=importlib.util.spec_from_file_location('bridge_fixture',bridge_path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            bridge=module.Bridge();robot=SimpleNamespace(path=[[1,0,0]],speed=1,blocked=False)
            bridge.robots={'R1':robot};bridge.sock=MagicMock();bridge.drop()
            self.assertFalse(robot.path)
            bridge.last_heartbeat=0
            bridge.handle_msg(dict(t='path',id='R1',pts=[[1,0,0]]))
            self.assertFalse(robot.path)
            bridge.handle_msg(dict(t='heartbeat'))
            bridge.handle_msg(dict(t='path',id='R1',pts=[[1,0,0]]))
            self.assertTrue(robot.path)

    def test_operational_modules_do_not_import_scene_geometry(self):
        root=Path(__file__).resolve().parents[1]
        for name in ('server.py','brain.py','exploration.py'):
            text=(root/name).read_text()
            self.assertNotIn('world.json',text)
            self.assertNotIn('Wd.',text)
            self.assertNotIn('PLANS',text)

if __name__=='__main__':unittest.main()
