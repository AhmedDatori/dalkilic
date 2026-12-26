"""Two-stage pan-tilt-zoom inspection, camera coverage and the coordinator, without Unreal or paid APIs."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server  # noqa: E402
from inspection import Coverage  # noqa: E402
from exploration import ObservedWorld  # noqa: E402


def wall_world():
    """A robot at the origin with an observed wall 3 m to its left (y = 3)."""
    world = ObservedWorld()
    world.elevation(0.0)
    grid = world.maps.setdefault(0.0, {})
    for c in range(-20, 21):
        grid[(c, 15)] = 10
    return world


class Robot:
    def __init__(self, x=0.0, y=0.0, th=0.0):
        self.x, self.y, self.z, self.th = x, y, 0.0, th


DEFECT = dict(crackType='other_unknown', structuralElement='column', materialType='unknown', damageRiskLevel='high',
              box=[0.1, 0.1, 0.5, 0.5], confidence=0.9, elementConfidence=0.6, riskConfidence=0.7,
              elementProbabilities=dict(wall=0.2, beam=0.1, slab=0.1, column=0.6),
              riskProbabilities=dict(low=0.1, medium=0.2, high=0.7))


class CoverageTests(unittest.TestCase):
    def test_head_turns_towards_uninspected_wall_then_moves_on(self):
        world, cov = wall_world(), Coverage()
        pan, pitch, score, unseen = cov.choose_view(world, Robot(), 0.0, False, 0)
        self.assertGreater(unseen, 0)
        self.assertGreater(pan, 0)                         # the wall is on the left (+y): pan left
        rays = [[0.5, 0.5, x * 0.2, 3.0, 1.0, 0.0] for x in range(-20, 21)]
        cov.add_rays((0, 0, 1.1), rays)
        _, _, score2, unseen2 = cov.choose_view(world, Robot(), 0.0, False, 1)
        self.assertLess(unseen2, unseen)
        self.assertGreater(cov.area()['wall'], 0)

    def test_far_surfaces_are_not_counted_as_inspected(self):
        cov = Coverage()
        cov.add_rays((0, 0, 1), [[0.5, 0.5, 11.0, 0.0, 1.0, 0.0]])
        self.assertEqual(cov.area()['wall'], 0)

    def test_locate_uses_nearest_surface_in_the_region(self):
        cov = Coverage()
        rays = [[0.55, 0.5, 2.0, 0.0, 1.0, 0.0], [0.56, 0.52, 6.0, 0.0, 1.0, 0.0], [0.9, 0.9, 9.0, 0.0, 0.0, 1.0]]
        point, size = cov.locate(dict(box=[380, 180, 460, 250]), (768, 432), rays, (0, 0, 1.1))
        self.assertEqual(point, [2.0, 0.0, 1.0])
        self.assertTrue(1.1 <= size <= 3.0)
        self.assertEqual(cov.locate(dict(box=[0, 0, 40, 40]), (768, 432), rays, (0, 0, 1.1)), (None, None))

    def test_locate_ignores_floor_in_front_of_a_column_and_aims_at_peak_tile(self):
        cov = Coverage()
        floor = [0.5, 0.55, 1.5, 0.0, 0.0, 1.0]                 # ground just in front, facing up
        column = [0.52, 0.45, 3.0, 0.0, 1.2, 0.0]
        far = [0.9, 0.5, 9.0, 4.0, 1.0, 0.0]                    # inside the merged region, outside the peak tile
        region = dict(box=[300, 150, 760, 300], peak=[360, 170, 440, 260])
        point, _ = cov.locate(region, (768, 432), [floor, column, far], (0, 0, 1.1))
        self.assertEqual(point, [3.0, 0.0, 1.2])
        self.assertEqual(cov.locate(dict(box=[360, 170, 440, 260]), (768, 432), [floor], (0, 0, 1.1)), (None, None))

    def test_inspected_point_is_not_zoomed_twice(self):
        cov = Coverage()
        cov.record([1, 2, 1], 'cleared', now=0)
        self.assertIsNotNone(cov.already([1.2, 2.1, 1.0], now=10))
        cov.record([5, 5, 1], 'unreachable', now=0)
        self.assertIsNone(cov.already([5, 5, 1], now=100))      # a blocked view may be retried later

    def test_planner_prefers_frontiers_near_uninspected_walls(self):
        world = wall_world()
        world.coverage = Coverage()
        self.assertGreater(world.unseen_walls((0.0, 2.0, 0.0)), 0)
        self.assertEqual(world.unseen_walls((0.0, -10.0, 0.0)), 0)


class StationInspectionTests(unittest.TestCase):
    def setUp(self):
        self.st = server.Station()
        self.sent = []
        self.st.to_ue = self.sent.append
        self.st.ue_connected = True
        self.st.perception.detector = object()          # ready; submit() is replaced per test
        self.submitted = []
        self.st.perception.submit = lambda rid, path, meta, stage='frame': self.submitted.append((rid, path, meta, stage)) or True
        self.tmp = tempfile.TemporaryDirectory()
        r = self.st.robots['R1']
        r.last_seen = self.st.t
        self.st.update_pose(dict(id='R1', x=0, y=0, z=0, yaw=0))

    def tearDown(self):
        self.st.brain.pool.shutdown()
        self.st.perception.pool.shutdown()
        self.tmp.cleanup()

    def image(self, name):
        path = Path(self.tmp.name) / name
        Image.new('RGB', (64, 64), (128, 120, 110)).save(path)
        return path

    def scan_to_finding(self, target=(2.0, 0.0, 1.0)):
        r = self.st.robots['R1']
        self.assertTrue(self.st.request_scan(r))
        scan = [m for m in self.sent if m.get('purpose') == 'scan'][-1]
        self.assertTrue(scan['depth'])
        wide = self.image('wide.jpg')
        rays = [[0.5, 0.5, *target, 0.0]]
        self.st.on_scan_frame(r, dict(x=0, y=0, z=0, yaw=0, cam=[0, 0, 1.1, 0, 10, 78], rays=rays), wide)
        rid, path, meta, stage = self.submitted[-1]
        self.assertEqual(stage, 'scan')
        self.st.on_scan_result(r, dict(ok=True, stage='scan', regions=[dict(box=[340, 170, 420, 260], score=0.9, tiles=3)],
                                       size=(768, 432), meta=meta))
        zoom = [m for m in self.sent if m.get('purpose') == 'zoom'][-1]
        self.assertEqual(zoom['target'], list(target))
        self.assertTrue(wide.exists())                    # kept as context for the finding
        close = self.image('zoom.jpg')
        self.st.on_zoom_frame(r, dict(x=0, y=0, z=0, yaw=0, distance=2.0), close)
        rid, path, meta, stage = self.submitted[-1]
        self.assertEqual(stage, 'zoom')
        return r, meta

    def test_wide_alarm_zooms_and_close_up_becomes_located_finding(self):
        r, meta = self.scan_to_finding()
        self.st.on_zoom_result(r, dict(ok=True, stage='zoom', defects=[dict(DEFECT)], visibility='usable', scene='',
                                       latency=0.05, model='m', jpeg=b'jpeg', heatmap=None, meta=meta))
        f = self.st.findings[0]
        self.assertEqual(f['positionType'], 'surface_point')
        self.assertEqual((f['x'], f['y'], f['z']), (2.0, 0.0, 1.0))
        self.assertTrue(f['context'])
        self.assertIsNone(r.zoom_pending)

    def test_close_up_without_crack_clears_the_alarm(self):
        r, meta = self.scan_to_finding()
        self.st.on_zoom_result(r, dict(ok=True, stage='zoom', defects=[], visibility='usable', scene='', latency=0.05,
                                       model='m', jpeg=b'jpeg', heatmap=None, meta=meta))
        self.assertFalse(self.st.findings)
        self.assertEqual(self.st.coverage.public()['cleared'], 1)

    def test_second_view_fuses_probabilities(self):
        r, meta = self.scan_to_finding()
        self.st.on_zoom_result(r, dict(ok=True, stage='zoom', defects=[dict(DEFECT)], visibility='usable', scene='',
                                       latency=0.05, model='m', jpeg=b'jpeg', heatmap=None, meta=meta))
        f = self.st.findings[0]
        other = dict(DEFECT, structuralElement='wall', elementProbabilities=dict(wall=0.9, beam=0.0, slab=0.0, column=0.1))
        self.st.fuse(f, other)
        self.assertEqual(f['views'], 2)
        self.assertEqual(f['structuralElement'], 'wall')     # mean of (0.2, 0.9) beats mean of (0.6, 0.1)
        self.assertAlmostEqual(f['elementProbabilities']['wall'], 0.55)

    def test_blocked_zoom_is_recorded_and_released(self):
        r = self.st.robots['R1']
        self.st.request_scan(r)
        wide = self.image('wide.jpg')
        self.st.on_scan_frame(r, dict(x=0, y=0, z=0, yaw=0, cam=[0, 0, 1.1, 0, 10, 78], rays=[[0.5, 0.5, 3.0, 0.0, 1.0, 0.0]]), wide)
        meta = self.submitted[-1][2]
        self.st.on_scan_result(r, dict(ok=True, stage='scan', regions=[dict(box=[340, 170, 420, 260], score=0.9, tiles=3)],
                                       size=(768, 432), meta=meta))
        self.st.on_frame(dict(id='R1', purpose='zoom', skipped='view blocked'))
        self.assertIsNone(r.zoom_pending)
        self.assertFalse(wide.exists())


class CoordinatorTests(unittest.TestCase):
    def test_rules_spread_robots_and_request_recheck(self):
        from brain import Brain
        state = dict(robots=[dict(id='R1', state='exploring', sector='0,0'), dict(id='R2', state='exploring', sector='0,0'),
                             dict(id='R3', state='stopped', sector='0,0')],
                     sectors=[dict(id='0,0', frontiers=2, uninspectedWalls=1, robots=['R1', 'R2']),
                              dict(id='1,0', frontiers=20, uninspectedWalls=5, robots=[]),
                              dict(id='0,1', frontiers=10, uninspectedWalls=8, robots=[])],
                     findings=[dict(id='F1', level='high', views=1, review='pending', elementConfidence=.9, levelConfidence=.9)],
                     inspection=dict(area=dict(wall=4.0, ceiling=1.0)))
        out = Brain.deterministic(state)
        self.assertNotEqual(out['focus']['R1'], out['focus']['R2'])
        self.assertIsNone(out['focus']['R3'])
        self.assertEqual(out['reinspect'], ['F1'])

    def test_model_focus_is_validated_and_biases_planner(self):
        st = server.Station()
        try:
            st.world.home = (0.0, 0.0, 0.0)
            st.on_brain(dict(ok=True, res=dict(focus={'R1': '1,0', 'R2': '9,9', 'R9': '1,0'}, reinspect=['nope']),
                             state=dict(sectors=[dict(id='1,0')]), operator=None))
            self.assertEqual(st.brain.focus['R1']['sector'], '1,0')
            self.assertNotIn('R2', st.brain.focus)
            self.assertEqual(st.brain.ignored, 3)
            x, y, w = st.brain.bias_for('R1')
            self.assertEqual((x, y), (12.0, 4.0))
        finally:
            st.brain.pool.shutdown()
            st.perception.pool.shutdown()


if __name__ == '__main__':
    unittest.main()
