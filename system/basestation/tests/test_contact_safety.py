"""Body-sized collision and distributed contact regressions, without an engine."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock,patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'unreal/EQSim/Scripts'))
from contact_safety import FOOTPRINT,contact_plane,MAX_STEP
from motion_safety import supported_segment

class ContactSafetyTests(unittest.TestCase):
    def test_single_rubble_hit_cannot_lift_the_robot_or_support_air(self):
        self.assertIsNone(contact_plane([(.33,.29,.2)]))
        plane=contact_plane([(x,y,.2 if x==.33 and y==.29 else 0.)for x,y in FOOTPRINT])
        self.assertIsNotNone(plane);self.assertLess(plane[0],.04)
        self.assertIsNone(contact_plane([(x,y,0.)for x,y in FOOTPRINT if x>=0]))

    def test_supported_ramp_produces_contact_plane_and_rejects_steep_faces(self):
        plane=contact_plane([(x,y,.2*x+.1*y+.3)for x,y in FOOTPRINT])
        self.assertIsNotNone(plane)
        for actual,expected in zip(plane,(.3,.2,.1)):self.assertAlmostEqual(actual,expected)
        self.assertIsNone(contact_plane([(x,y,2.*x)for x,y in FOOTPRINT]))
        import math
        self.assertIsNotNone(contact_plane([(x,y,math.tan(math.radians(32))*x)for x,y in FOOTPRINT]))

    def test_a_car_sized_step_is_not_a_stair(self):
        p,reason=supported_segment((0,0,0),(.1,0,.4),lambda *args:.4,lambda a,b:True)
        self.assertIsNone(p);self.assertEqual(reason,'step exceeds local limit')
        self.assertEqual(MAX_STEP,.2)

    def test_body_collision_uses_native_volume_and_complex_geometry(self):
        engine=MagicMock();engine.SystemLibrary.box_trace_single.return_value=SimpleNamespace(to_tuple=lambda:(True,False))
        bridge_path=Path(__file__).resolve().parents[2]/'unreal/EQSim/Scripts/eq_bridge.py'
        with patch.dict('sys.modules',{'unreal':engine}):
            spec=importlib.util.spec_from_file_location('body_volume_fixture',bridge_path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.to_ue=lambda *args:args
            bridge=module.Bridge();bridge.world=object();bridge.robots={}
            self.assertFalse(bridge.body_clear((0,0,0),(.05,0,0)))
            args=engine.SystemLibrary.box_trace_single.call_args.args
            self.assertTrue(args[6],'Query actual triangle geometry')
            self.assertAlmostEqual(args[1][2],.645)
            engine.Vector.assert_called_with(52.,40.,43.5)
            engine.SystemLibrary.box_trace_single.return_value=None
            self.assertTrue(bridge.body_clear((0,0,0),(.05,0,0)))
            bridge.contact_planes[(0,0,0)]=(0,.4,0)
            bridge.body_clear((0,0,0),(.05,0,0))
            orientation=engine.Rotator.call_args.kwargs
            self.assertGreater(orientation['pitch'],20.,'Sweep follows the fitted ground attitude on stairs')

if __name__=='__main__':unittest.main()
