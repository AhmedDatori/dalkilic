"""Taxonomy contract and inference-to-finding integration, without paid inference."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taxonomy import validate_observation, SCHEMA_VERSION
from perception import Perception
import server

OBSERVATION = dict(crackType='flexural_moment', structuralElement='beam',
                   materialType='concrete', damageRiskLevel='medium',
                   box=[0.1, 0.2, 0.3, 0.4], confidence=0.8)


class TaxonomyTests(unittest.TestCase):
    def test_all_four_attributes_are_independent_and_unknown_is_preserved(self):
        data=dict(OBSERVATION, structuralElement='unknown', damageRiskLevel='unknown')
        self.assertEqual(validate_observation(data), data)

    def test_rejects_old_labels_critical_risk_and_malformed_geometry(self):
        for field, value in [('crackType','crack'), ('damageRiskLevel','critical'),
                             ('structuralElement','other'), ('materialType','plaster'),
                             ('box',[0.9,0.2,0.3,0.4]), ('box',[0,0,0,1]),
                             ('confidence',float('nan')), ('confidence',1.1)]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_observation(dict(OBSERVATION, **{field:value}))
        for field in ('crackType','structuralElement','materialType','damageRiskLevel'):
            data=copy.deepcopy(OBSERVATION); del data[field]
            with self.subTest(missing=field), self.assertRaises(ValueError): validate_observation(data)

    def run_perception(self, directory, visibility='usable'):
        path=Path(directory)/'frame.png'; Image.new('RGB',(20,20)).save(path)
        results=[]
        detector=MagicMock()
        detector.analyze.return_value=dict(defects=[] if visibility=='unassessable' else [dict(OBSERVATION,elementConfidence=.9,riskConfidence=.8)],
                                           visibility=visibility,scene='Visible damage test fixture',latency=.1,model='fixture',heatmap=b'JPEG')
        perception=Perception(lambda rid, result: results.append(result),detector=detector)
        try:
            perception._run('R1',path,dict(path=str(path),x=0,y=0,z=0,yaw=0,level='G',front=2,t=0))
        finally: perception.pool.shutdown()
        return results[0]

    def test_inference_finding_and_coordinator_preserve_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            result=self.run_perception(directory)
            self.assertTrue(result['ok'])
            result['robot']='R1'
            with patch.object(server, 'EVIDENCE', directory):
                station=server.Station()
                try:
                    station.on_vision(result)
                    finding=station.findings[0]
                    for field in ('crackType','structuralElement','materialType','damageRiskLevel'):
                        self.assertEqual(finding[field],OBSERVATION[field])
                    self.assertEqual(finding['element'],'beam')
                    self.assertEqual(finding['severity'],'medium')
                    self.assertEqual(finding['schemaVersion'],SCHEMA_VERSION)
                    state=station.brain.state_json()
                    self.assertEqual(state['findings'][0]['material'],'concrete')
                    self.assertNotIn('critical',json.dumps(state['findings']))
                    corrected=dict(OBSERVATION)
                    corrected={k:corrected[k] for k in ('crackType','structuralElement','materialType','damageRiskLevel')}
                    corrected['structuralElement']='column'
                    station.review(finding['id'],'confirmed','Team checked',corrected)
                    self.assertEqual(finding['structuralElement'],'column')
                    self.assertEqual(finding['modelAssessment']['structuralElement'],'beam')
                    self.assertEqual(finding['review'],'confirmed')
                    station.review(finding['id'],'escalated')
                    self.assertEqual(finding['review'],'confirmed')
                finally:
                    station.brain.pool.shutdown(); station.perception.pool.shutdown()

    def test_unassessable_image_does_not_become_a_damage_finding(self):
        with tempfile.TemporaryDirectory() as directory:
            result=self.run_perception(directory,'unassessable')
        self.assertTrue(result['ok'])
        self.assertEqual(result['defects'],[])
        self.assertEqual(result['visibility'],'unassessable')

if __name__ == '__main__': unittest.main()
