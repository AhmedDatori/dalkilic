"""Write a copy of a COLMAP sparse model whose points3D.bin keeps a random subset of the points (splat initialisation).

    python subsample_points.py SPARSE_DIR OUT_DIR N
cameras.bin and images.bin are copied unchanged (images keep their 2D observations; gsplat only reads point xyz/rgb
and per-image point ids, missing ids are ignored).
"""
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

src, dst, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
for f in ('cameras.bin', 'images.bin'):
    shutil.copy(src / f, dst / f)
data = (src / 'points3D.bin').read_bytes()
count = struct.unpack_from('<Q', data, 0)[0]
offsets, pos = np.empty(count, np.int64), 8
for i in range(count):
    offsets[i] = pos
    track = struct.unpack_from('<Q', data, pos + 43)[0]
    pos += 51 + 8 * track
ends = np.append(offsets[1:], pos)
keep = np.sort(np.random.default_rng(0).choice(count, size=min(n, count), replace=False))
with open(dst / 'points3D.bin', 'wb') as f:
    f.write(struct.pack('<Q', len(keep)))
    for i in keep:
        f.write(data[offsets[i]:ends[i]])
print(f'kept {len(keep)} of {count} points')
