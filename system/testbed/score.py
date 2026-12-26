"""Score a test bench mission against the hidden crack panels (ground truth).

    python score.py SCENE_DIR [--station http://127.0.0.1:8765] [--out DIR] [--radius 1.0]

A panel counts as found when a finding's surface point lies within --radius metres of the panel centre (each finding
matches at most one panel, nearest first). Unmatched findings are false alarms. Labels are compared on found panels:
structural element (4 classes) and visual risk level (3 classes), accuracy and macro F1, overall and per photo source
(team test photos / student test photos). Panels never seen by a camera are reported separately: the robots did not
get there, which is a coverage result, not a vision result.
"""
import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np

ELEMENTS, RISKS = ['wall', 'beam', 'slab', 'column'], ['low', 'medium', 'high']


def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return round(float(np.mean(f)), 3) if f else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene')
    ap.add_argument('--station', default='http://127.0.0.1:8765')
    ap.add_argument('--out')
    ap.add_argument('--radius', type=float, default=1.0)
    a = ap.parse_args()
    scene = Path(a.scene)
    panels = json.loads((scene / 'anchors.json').read_text())
    snap = json.loads(urllib.request.urlopen(a.station + '/api/snapshot', timeout=20).read())
    findings = [f for f in snap['findings'] if f.get('positionType') == 'surface_point']
    seen = {}
    p = Path(__file__).resolve().parents[1] / 'runtime/testbed_panels.json'
    if p.exists():
        seen = json.loads(p.read_text())
    pairs = sorted(((math.dist((f['x'], f['y'], f['z']), q['center']), i, j) for i, f in enumerate(findings) for j, q in enumerate(panels)))
    used_f, used_p, match = set(), set(), {}
    for d, i, j in pairs:
        if d > a.radius:
            break
        if i in used_f or j in used_p:
            continue
        used_f.add(i); used_p.add(j); match[j] = findings[i]
    rows = []
    for j, q in enumerate(panels):
        f = match.get(j)
        rows.append(dict(panel=q['id'], role=q['role'], element=q['element'], risk=q['risk'],
                         seen=bool(seen.get(q['id'], {}).get('scan')), zoomed=bool(seen.get(q['id'], {}).get('zoom')), found=f is not None,
                         pred_element=f['structuralElement'] if f else None, pred_risk=f['damageRiskLevel'] if f else None,
                         finding=f['id'] if f else None, views=f.get('views') if f else None))

    def summary(sub):
        found = [r for r in sub if r['found']]
        seen_ = [r for r in sub if r['seen']]
        y_e = [ELEMENTS.index(r['element']) for r in found]
        p_e = [ELEMENTS.index(r['pred_element']) for r in found]
        y_r = [RISKS.index(r['risk']) for r in found]
        p_r = [RISKS.index(r['pred_risk']) for r in found]
        return dict(panels=len(sub), seen_by_a_camera=len(seen_), found=len(found),
                    recall_of_seen=round(len([r for r in seen_ if r['found']]) / len(seen_), 3) if seen_ else None,
                    element_accuracy=round(float(np.mean(np.array(y_e) == np.array(p_e))), 3) if found else None,
                    element_macro_f1=macro_f1(y_e, p_e, 4), risk_accuracy=round(float(np.mean(np.array(y_r) == np.array(p_r))), 3) if found else None,
                    risk_macro_f1=macro_f1(y_r, p_r, 3))
    out = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), mission_seconds=snap.get('t'), scene=scene.name, radius_m=a.radius,
               overall=summary(rows), team_test=summary([r for r in rows if r['role'] == 'real_test']),
               student_test=summary([r for r in rows if r['role'] == 'student_test']),
               findings=len(findings), false_alarms=len(findings) - len(used_f),
               inspected=snap.get('inspection', {}).get('area'), rows=rows)
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / 'score.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
