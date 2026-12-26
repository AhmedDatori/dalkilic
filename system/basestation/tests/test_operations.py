"""Camera backpressure and operational controls without Unreal or paid APIs."""
import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import server
from server import Station


class OperationsTests(unittest.TestCase):
    def setUp(self):
        self.st=Station();self.messages=[];self.st.to_ue=self.messages.append
        self.st.ue_connected=True
        for r in self.st.robots.values():r.last_seen=self.st.t
    def tearDown(self):
        self.st.brain.pool.shutdown();self.st.perception.pool.shutdown()
    def test_camera_only_captures_subscribed_robot_with_backpressure_before_mission(self):
        self.st.tick(.1);self.assertFalse([m for m in self.messages if m['t']=='frame'])
        self.st.viewers['browser']=('R2','balanced');self.st.tick(.1)
        frames=[m for m in self.messages if m['t']=='frame']
        self.assertEqual(len(frames),1);self.assertEqual(frames[0]['id'],'R2')
        self.assertEqual((frames[0]['w'],frames[0]['h']),(640,360))
        self.st.robots['R2'].next_live=0;self.st.tick(.1)
        self.assertEqual(len([m for m in self.messages if m['t']=='frame']),1)
        self.st.robots['R2'].pending_frame=False;self.st.viewers.clear();self.st.tick(.1)
        self.assertEqual(len([m for m in self.messages if m['t']=='frame']),1)
    def test_stalled_capture_releases_pending_request(self):
        r=self.st.robots['R1'];r.pending_frame=True;r.frame_requested=self.st.t-5
        self.st.viewers['browser']=('R1','fast');self.st.tick(.1)
        self.assertTrue(any(m.get('purpose')=='live' for m in self.messages))
    def test_stream_delivers_latest_jpeg_and_unregisters_disconnected_viewer(self):
        async def check():
            with patch.object(server,'st',self.st):
                response=await server.stream('R1','balanced')
                self.st.frames['R1']=b'newest-jpeg';self.st.robots['R1'].frame=8
                data=await anext(response.body_iterator)
                self.assertIn(b'newest-jpeg',data);self.assertIn(b'Content-Length: 11',data)
                self.assertEqual(len(self.st.viewers),1)
                await response.body_iterator.aclose()
                self.assertFalse(self.st.viewers)
        asyncio.run(check())
    def test_speed_is_bounded_and_cannot_resume_stopped_robot(self):
        self.st.command('R1','stop');self.st.set_speed('R1',50)
        self.assertEqual(self.st.robots['R1'].speed,3)
        self.assertEqual(self.st.robots['R1'].state,'stopped')
        self.st.set_speed('R1',float('nan'));self.assertEqual(self.st.robots['R1'].speed,3)
        self.st.set_speed('R1',-.5);self.assertEqual(self.st.robots['R1'].speed,.2)
    def test_manual_analysis_has_one_outstanding_capture(self):
        self.assertFalse(self.st.inspect('R1'))          # crack model not loaded yet: nothing is requested
        self.st.perception.detector=object()
        self.assertTrue(self.st.inspect('R1'));self.assertFalse(self.st.inspect('R1'))
        self.assertEqual(len(self.messages),1)
    def test_destination_rejects_malformed_and_unobserved_points(self):
        self.st.started=True
        for point in (None,{},[1,2],[float('inf'),0,0],[99,99,0]):
            self.assertFalse(self.st.goto('R1',point))
        self.assertFalse(self.messages)

if __name__=='__main__':unittest.main()
