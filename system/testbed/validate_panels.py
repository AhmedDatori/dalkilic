"""Colab: keep only crack panels that sit on a visible surface of the reconstruction.

    python validate_panels.py SCENE_DIR [anchors.json anchors_fit.json ...]

For each panel, the splat (panels hidden) is rendered from 1.5 m in front of it; the reconstructed surface must be
within -10..+12 cm of the panel (median; every point within -20..+25 cm) at its centre and at 4 points halfway to its corners (flat, not floating, not hidden
behind furniture or a lamp). The rejected ones are listed in validate_report.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene import Scene, intrinsics  # noqa: E402
from render import Renderer          # noqa: E402

scene_dir = Path(sys.argv[1])
import os
TOL = float(os.environ.get('PANEL_TOL', '1.0'))      # >1 for noisier reconstructions (e.g. drone video)
files = sys.argv[2:] or ['anchors.json', 'anchors_fit.json']
sc = Scene(scene_dir)
ren = Renderer(sc)
report = {}
for name in files:
    path = scene_dir / name
    raw = scene_dir / name.replace('.json', '_raw.json')
    if not raw.exists():
        if not path.exists():
            continue
        raw.write_text(path.read_text())               # the unfiltered placement, kept for re-validation
    panels = json.loads(raw.read_text())
    keep, drop = [], []
    for p in panels:
        c, n = np.array(p['center']), np.array(p['normal'])
        cam = c + n * 1.5
        to = c - cam
        yaw = math.degrees(math.atan2(to[1], to[0]))
        pitch = math.degrees(math.atan2(to[2], math.hypot(to[0], to[1])))
        w = h = 240
        K = intrinsics(50, w, h)
        Rwc, _ = sc.viewmat(cam, yaw, pitch)
        _, depth, alpha, _ = ren.render(cam, yaw, pitch, 50, w, h, panels=False)
        pts = [c] + [c + (np.array(q) - c) * 0.5 for q in p['corners']]
        errs = []
        for q in pts:
            pc = Rwc @ (q - cam)
            u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
            if not (0 <= u < w and 0 <= v < h):
                errs.append(9.0)
                continue
            errs.append(float(depth[int(v), int(u)]) - float(pc[2]))       # >0: surface behind the panel
        # rendered splat depth is fuzzy by ~5-10 cm on flat walls; reject floating / hidden panels (tens of cm off)
        ok = -0.10 * TOL <= float(np.median(errs)) <= 0.12 * TOL and all(-0.2 * TOL <= e <= 0.25 * TOL for e in errs) and float(alpha.mean()) > 0.9
        (keep if ok else drop).append(p)
        if not ok:
            report.setdefault(name, []).append(dict(id=p['id'], gaps=[round(e, 3) for e in errs]))
    path.write_text(json.dumps(keep, indent=1))
    print(f'{name}: kept {len(keep)} of {len(panels)} panels')
(scene_dir / 'validate_report.json').write_text(json.dumps(report, indent=1))
