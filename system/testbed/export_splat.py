"""Colab: put a trained gsplat checkpoint into a test bench scene folder.

    python export_splat.py CKPT DATA_DIR SCENE_DIR [--normalized]

With --normalized (gsplat's default world normalisation was on during training) the Gaussians live in the parser's
normalised frame: to_world becomes (COLMAP -> world) @ inverse(COLMAP -> normalised), the latter recomputed with
gsplat's own Parser on the same data, so nothing is re-sampled or rotated (spherical harmonics stay valid).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('ckpt')
ap.add_argument('data')
ap.add_argument('scene')
ap.add_argument('--normalized', action='store_true')
ap.add_argument('--test-every', type=int, default=50)
a = ap.parse_args()
scene = Path(a.scene)
meta = json.loads((scene / 'scene.json').read_text())
Tw = np.array(meta.get('to_world_colmap') or meta['to_world'])
meta['to_world_colmap'] = Tw.tolist()
if a.normalized:
    sys.path.insert(0, '/content/gsplat/examples')
    from datasets.colmap import Parser
    p = Parser(a.data, factor=1, normalize=True, test_every=a.test_every)
    meta['to_world'] = (Tw @ np.linalg.inv(p.transform)).tolist()
    meta['normalisation'] = np.asarray(p.transform).tolist()
else:
    meta['to_world'] = Tw.tolist()
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
s = ck['splats']
torch.save({'splats': {k: (v.half() if k == 'shN' else v) for k, v in s.items()}}, scene / 'splat.pt')
(scene / 'scene.json').write_text(json.dumps(meta, indent=1))
print('gaussians', s['means'].shape[0], 'to_world', np.round(np.array(meta['to_world']), 4).tolist())
