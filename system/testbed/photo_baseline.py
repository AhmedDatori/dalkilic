"""Colab: the vision model on the original crack photos hidden in the scene (no robot, no rendering): the upper bound
for the mission's element / risk accuracy.

    EQ_V3_DIR=/content/models/crack_v3 python photo_baseline.py SCENE_DIR OUT_JSON
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'basestation'))
from vision.v3 import V3Classifier  # noqa: E402

ELEMENTS, RISKS = ['wall', 'beam', 'slab', 'column'], ['low', 'medium', 'high']   # pack label order
scene, out = Path(sys.argv[1]), Path(sys.argv[2])
panels = json.loads((scene / 'anchors.json').read_text())
clf = V3Classifier(os.environ.get('EQ_V3_DIR'))
rows = []
for p in panels:
    r = clf.predict(Image.open(scene / p['photo']).convert('RGB'))
    rows.append(dict(id=p['id'], role=p['role'], element=p['element'], risk=p['risk'],
                     pred_element=ELEMENTS[int(np.argmax(r['element']))], pred_risk=RISKS[int(np.argmax(r['risk']))]))
el = np.mean([r['pred_element'] == r['element'] for r in rows])
rk = np.mean([r['pred_risk'] == r['risk'] for r in rows])
res = dict(photos=len(rows), element_accuracy=round(float(el), 3), risk_accuracy=round(float(rk), 3),
           example=rows[:3])
for role in ('real_test', 'student_test'):
    sub = [r for r in rows if r['role'] == role]
    res[role] = dict(n=len(sub), element_accuracy=round(float(np.mean([r['pred_element'] == r['element'] for r in sub])), 3),
                     risk_accuracy=round(float(np.mean([r['pred_risk'] == r['risk'] for r in sub])), 3))
out.write_text(json.dumps(dict(summary=res, rows=rows), indent=1))
print(json.dumps(res, indent=1))
