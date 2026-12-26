"""Regression checks for unknown-world navigation and simulated energy."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'unreal/EQSim/Scripts')]
from exploration import ObservedWorld,node_key,compress_route
from terrain_sensor import sample_terrain
from server import Station
from battery import SimBattery


class NavigationPolicyTests(unittest.TestCase):
    def test_lidar_endpoints_are_not_erased_by_neighbouring_free_rays(self):
        w=ObservedWorld();ranges=[12.]*120;ranges[0]=1.
        w.integrate_scan(dict(x=0.,y=0.,z=0.,yaw=0.,ranges=ranges,max=12.))
        self.assertGreater(w.maps[0.][(5,0)],0)
        self.assertTrue(w.wall_bins[0.])

    def test_slow_motion_accumulates_progress_instead_of_false_stall(self):
        st=Station()
        try:
            r=st.robots['R1'];st.t0=0
            with patch('server.time.monotonic',return_value=100.):
                st.update_pose(dict(id='R1',x=0.,y=0.,z=0.))
                r.last_move=0
                for i in range(1,10):st.update_pose(dict(id='R1',x=i*.02,y=0.,z=0.))
                self.assertEqual(r.last_move,100.)
        finally:st.brain.pool.shutdown();st.perception.pool.shutdown()

    def test_routes_compress_only_collinear_observed_segments(self):
        path=[[0,0,0],[.4,0,0],[.8,0,0],[.8,.4,0],[.8,.8,.3]]
        self.assertEqual(compress_route(path),[path[0],path[2],path[3],path[4]])
        w=ObservedWorld();w.integrate_terrain(dict(origin=[0,0,0],edges=[[path[0],path[1]],[path[1],path[2]]],sampled=[]))
        w.mark_blocked(path[0],[path[2]])
        self.assertIsNone(w.path(path[0],node_key(path[2])))

    def test_deployment_radius_filters_goals_without_world_boundary(self):
        w=ObservedWorld();w.home=(0,0,0);w.search_radius=1.
        w.integrate_terrain(dict(origin=[0,0,0],edges=[[[i*.4,0,0],[(i+1)*.4,0,0]]for i in range(6)],sampled=[]))
        self.assertTrue(w.candidates([0,0,0]))
        self.assertTrue(all(math.hypot(c['point'][0],c['point'][1])<=1 for c in w.candidates([0,0,0])))
        self.assertFalse(w.path([0,0,0],node_key([2.,0,0])))

    def test_sensor_only_policy_enters_an_unseen_room_through_doorway(self):
        def solid(x,y):
            return (6<=x<=6.2 and .8<=abs(y)<=3) or (11.8<=x<=12 and abs(y)<=3) or (6<=x<=12 and 2.8<=abs(y)<=3)
        def clear(a,b):
            dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
            return not any(solid(a[0]+dx*t-dy/length*side,a[1]+dy*t+dx/length*side) for t in (0,.25,.5,.75,1) for side in (-.3,0,.3))
        w=ObservedWorld();w.home=(0,0,0);w.search_radius=16;position=[0.,0.,0.];heading=0.;entered=False
        for _ in range(45):
            ranges=[]
            for ray in range(120):
                a=heading+ray*math.tau/120
                ranges.append(next((n*.2 for n in range(1,61)if solid(position[0]+math.cos(a)*n*.2,position[1]+math.sin(a)*n*.2)),12.))
            w.integrate_scan(dict(x=position[0],y=position[1],z=0.,yaw=heading,ranges=ranges,max=12.))
            w.integrate_terrain(sample_terrain(position,lambda x,y,z:0.,clear))
            cs=w.candidates(position,heading=heading)
            if not cs:break
            route=w.path(position,cs[0]['key'])
            for point in route:
                if math.dist(position,point)>.01:heading=math.atan2(point[1]-position[1],point[0]-position[0])
                w.note_travel(point);position=point
                if 6.3<point[0]<11.7 and abs(point[1])<2.7:entered=True
            w.visits[node_key(position)]+=1
            if entered:break
        self.assertTrue(entered,'Planner must investigate the locally observed opening, not orbit outside indefinitely')

    def test_local_clear_anchor_recovers_from_nearest_isolated_grid_node(self):
        w=ObservedWorld();isolated=node_key([0,0,0]);w.nodes[isolated]=(0,0,0)
        w.integrate_terrain(dict(origin=[.05,0,0],anchor=[0,.4,0],edges=[[[0,.4,0],[.4,.4,0]]],sampled=[]))
        route=w.path([.05,0,0],node_key([.4,.4,0]))
        self.assertIsNotNone(route);self.assertEqual(route[0],[0,.4,0])

    def test_follower_does_not_probe_past_a_corner_or_in_a_different_direction(self):
        import importlib.util
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        bridge_path=Path(__file__).resolve().parents[2]/'unreal/EQSim/Scripts/eq_bridge.py'
        with patch.dict('sys.modules',{'unreal':MagicMock()}):
            spec=importlib.util.spec_from_file_location('follower_fixture',bridge_path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.to_ue=lambda x,y,z:(x,y,z)
            bridge=module.Bridge();robot=SimpleNamespace(id='R1',actor=None,path=[[.4,0,0],[.4,.8,0]],speed=2.,x=0.,y=0.,z=0.,yaw=0.,v=0.,blocked=False)
            bridge.robots={'R1':robot};messages=[];bridge.send=messages.append
            bridge.ground=lambda *args:0.
            bridge.body_clear=lambda a,b,yaw=None: b[0]+.52<1.02 or b[1]>=.1
            # Wall beyond a right-angle waypoint, outside the full body footprint.
            def ray(a,b,ignore):
                for t in (0,.25,.5,.75,1):
                    x=a[0]+(b[0]-a[0])*t;y=a[1]+(b[1]-a[1])*t
                    if x>=1.02 and y<.1:return True
                return None
            bridge.trace=ray
            for _ in range(120):bridge.move(robot,.05)
            self.assertFalse(robot.path)
            self.assertFalse(any(m['t']=='blocked' for m in messages))
            self.assertAlmostEqual(robot.x,.4,places=2);self.assertAlmostEqual(robot.y,.8,places=1)

    def test_sampler_uses_an_alternative_local_anchor_if_rounding_hits_wall(self):
        packet=sample_terrain([.18,0,0],lambda x,y,z:None if x==0 else 0.,lambda a,b:True)
        self.assertIsNotNone(packet['anchor']);self.assertNotEqual(packet['anchor'][0],0)
        self.assertTrue(packet['edges'])

    def test_information_gain_drops_after_space_is_observed(self):
        w=ObservedWorld();self.assertEqual(w.view_gain([0,0,0]),1.)
        w.integrate_scan(dict(x=0.,y=0.,z=0.,yaw=0.,ranges=[12.]*120,max=12.))
        self.assertLess(w.view_gain([0,0,0]),.2)

    def test_robot_sector_preferences_split_symmetric_frontiers(self):
        w=ObservedWorld();w.home=(0,0,0)
        w.integrate_terrain(dict(origin=[0,0,0],edges=[[[0,0,0],[0,.4,0]],[[0,0,0],[0,-.4,0]]],sampled=[[0,0,0]]))
        self.assertGreater(w.candidates([0,0,0],sector=1)[0]['point'][1],0)
        self.assertLess(w.candidates([0,0,0],sector=-1)[0]['point'][1],0)

    def test_flat_floor_measurements_across_quantization_boundary_stay_connected(self):
        w=ObservedWorld()
        w.integrate_terrain(dict(origin=[0,0,.3],edges=[[[0,0,.3],[.4,0,.3]]],sampled=[[0,0,.3]]))
        w.integrate_terrain(dict(origin=[.4,0,.308],edges=[[[.4,0,.308],[.8,0,.308]]],sampled=[[.4,0,.308]]))
        self.assertEqual(len(w.nodes),3)
        self.assertIsNotNone(w.path([0,0,.3],w.key([.8,0,.308])))
        self.assertEqual(w.key([.4,0,.308]),w.key([.4,0,.3]))
        self.assertEqual(len([k for k in w.nodes if k[:2]==(1,0)]),1)

    def test_graph_disconnection_recovery_reverses_only_recorded_motion(self):
        st=Station();sent=[];st.to_ue=sent.append
        try:
            r=st.robots['R1'];r.x=2.;r.y=r.z=0.;r.state='exploring'
            r.trail=[[x*.25,0.,0.]for x in range(9)]
            self.assertTrue(st.retreat(r));self.assertTrue(r.retreating)
            self.assertEqual(r.task,'Retracing observed route')
            self.assertTrue(all(p in [[x*.25,0.,0.]for x in range(9)]for p in r.path))
            self.assertLess(r.path[-1][0],1.)
            r.path=[];st.command(r.id,'stop');self.assertFalse(st.retreat(r))
        finally:st.brain.pool.shutdown();st.perception.pool.shutdown()

    def test_failed_retreat_preserves_untravelled_return_trail_and_resumes_recording(self):
        st=Station();st.to_ue=lambda m:None
        try:
            r=st.robots['R1'];r.x=2.;r.state='exploring'
            trail=[[x*.25,0.,0.]for x in range(9)];r.trail=[p[:]for p in trail]
            self.assertTrue(st.retreat(r))
            self.assertEqual(r.trail,trail,'Sending a path must not consume it')
            st.update_pose(dict(id=r.id,x=1.75,y=0.,z=0.,path_left=1))
            self.assertEqual(r.trail[-1],[1.75,0.,0.])
            st.on_ue(dict(t='blocked',id=r.id,reason='body clearance'))
            self.assertFalse(r.retreating)
            st.update_pose(dict(id=r.id,x=1.75,y=.3,z=0.))
            self.assertEqual(r.trail[-1],[1.75,.3,0.])
            self.assertEqual(r.last_block_reason,'body clearance')
        finally:st.brain.pool.shutdown();st.perception.pool.shutdown()

    def test_recovery_at_a_self_crossing_keeps_the_recent_return_route(self):
        st=Station();st.to_ue=lambda m:None
        try:
            r=st.robots['R1'];r.state='exploring';r.retreating=True
            # Return to a previously visited crossing after a long loop.
            trail=[[0.,0.,0.]]+[[float(i),1.,0.]for i in range(20)]+[[.25,0.,0.],[0.,0.,0.]]
            r.trail=[p[:]for p in trail]
            st.update_pose(dict(id=r.id,x=0.,y=0.,z=0.))
            self.assertEqual(r.trail,trail,'A repeated coordinate is not evidence that the loop was retraced')
        finally:st.brain.pool.shutdown();st.perception.pool.shutdown()

    def test_repeated_blocks_trigger_backtrack_even_when_graph_has_candidates(self):
        st=Station();st.to_ue=lambda m:None;st.ue_connected=st.started=True;st.auto_inspect=False
        try:
            r=st.robots['R1'];r.x=2.;r.state='exploring';r.last_seen=st.t
            r.trail=[[x*.25,0.,0.]for x in range(9)]
            for _ in range(3):st.on_ue(dict(t='blocked',id=r.id,reason='body clearance'))
            self.assertEqual(r.block_streak,3);self.assertGreater(r.wait_until-st.t,1.9)
            r.wait_until=0
            with patch.object(st.world,'candidates',return_value=[dict(key=(8,0,0),reason='frontier')]),patch.object(st.brain,'due',return_value=False):
                st.tick(.1)
            self.assertTrue(r.retreating);self.assertEqual(r.task,'Retracing observed route')
            st.update_pose(dict(id=r.id,x=.8,y=0.,z=0.))
            self.assertEqual(r.block_streak,0)
        finally:st.brain.pool.shutdown();st.perception.pool.shutdown()

    def test_surface_edge_checks_support_between_grid_endpoints(self):
        from motion_safety import supported_segment
        def gap(x,y,z):return None if .14<x<.26 else 0.
        point,reason=supported_segment((0,0,0),(.4,0,0),gap,lambda a,b:True)
        self.assertIsNone(point);self.assertEqual(reason,'no ground support')
        # A short valid stair and the same observed descent are executable.
        def stair(x,y,z):return .2 if x>=.2 else 0.
        for a,b in (((0,0,0),(.4,0,.2)),((.4,0,.2),(0,0,0))):
            point,reason=supported_segment(a,b,stair,lambda a,b:True)
            self.assertIsNone(reason);self.assertEqual(point,b)
        point,reason=supported_segment((0,0,0),(.4,0,0),stair,lambda a,b:True)
        self.assertIsNone(point);self.assertEqual(reason,'support differs from observed route')

    def test_follower_checks_clearance_at_raised_support_before_moving(self):
        import importlib.util
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        bridge_path=Path(__file__).resolve().parents[2]/'unreal/EQSim/Scripts/eq_bridge.py'
        with patch.dict('sys.modules',{'unreal':MagicMock()}):
            spec=importlib.util.spec_from_file_location('raised_support_fixture',bridge_path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.to_ue=lambda x,y,z:(x,y,z)
            bridge=module.Bridge();robot=SimpleNamespace(id='R1',actor=None,path=[[.4,0,.3]],speed=2.,x=0.,y=0.,z=0.,yaw=0.,v=0.,blocked=False)
            bridge.robots={'R1':robot};messages=[];bridge.send=messages.append
            bridge.ground=lambda *args:.15
            bridge.body_clear=lambda a,b,yaw=None:b[2]<.1
            bridge.move(robot,.05)
            self.assertEqual(robot.x,0.,'Do not move under an overhang then lift into it')
            self.assertTrue(robot.blocked);self.assertEqual(messages[-1]['reason'],'body clearance')

    def test_diagnostic_http_reads_run_on_state_owner_event_loop(self):
        import inspect
        import server
        self.assertTrue(inspect.iscoroutinefunction(server.snapshot))
        self.assertTrue(inspect.iscoroutinefunction(server.navigation))

    def test_simulated_battery_drains_faster_in_motion_and_recharges_bounded(self):
        idle=SimBattery();moving=SimBattery();idle.step(360,0);moving.step(360,2)
        self.assertLess(moving.percent,idle.percent)
        self.assertEqual(moving.public()['source'],'simulated')
        moving.step(100000,3);self.assertEqual(moving.percent,0)
        moving.step(100000,0,charging=True);self.assertEqual(moving.percent,100)

if __name__=='__main__':unittest.main()
