#!/usr/bin/env python3
"""Do the ONNX files give the same answers as the reference PyTorch model? Measured on real photos.

Every photo goes through predict.py's own preprocessing (load_photo: PIL RGB, 384 x 384 BICUBIC; to_input: bilinear
antialiased resize to 224, /255). The same 224 px tensor is fed to PyTorch (predict.py's CrackNet, float32) and to each
ONNX file (onnxruntime, CPU), so the numbers measure the model files only, not the preprocessing.

Two photo sets:
  study    real study photos, stratified: --per-class photos from each of the 12 element x damage classes
           (the final model was trained on all 1,704 of them, so its answers there are confident: an easy test)
  reserve  real reserve photos the final model never trained on (--reserve-n, random): less confident answers,
           closer calls, a harder test of the same thing

    python tools/parity.py --model-dir MODEL_DIR --images IMAGES_DIR --split split.csv \
        --onnx work/onnx/*.onnx --out work/parity.json \
        [--ref-dir work/ref --ref-onnx work/onnx/crack_int8b16.onnx]

    # later runs reuse the saved inputs and PyTorch answers (much faster):
    python tools/parity.py --from-ref work/ref --onnx site/model/crack_vits16_int8b16.onnx \
        --ref-onnx site/model/crack_vits16_int8b16.onnx --out work/parity_site.json

IMAGES_DIR holds images/<element>/<level>/<id>.webp for every photo of split.csv (the photos are not
shared publicly: see README.md). With --ref-dir it also writes what
tools/browser_test.py needs: ref.json (reference probabilities, SHA-256 of the 384 px RGB array) and one .bin per photo
(the 224 px float32 input, CHW).
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

THRESHOLD = 0.14          # the page's element list: every element with p >= 0.14, the first choice always


def load_reference(model_dir: Path):
    spec = importlib.util.spec_from_file_location('crack_predict', model_dir / 'predict.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net, cfg = mod.load_model(model_dir, 'cpu')
    return mod, net, cfg


def pick_photos(split_csv: Path, per_class: int, reserve_n: int, seed: int):
    rows = list(csv.DictReader(open(split_csv)))
    rng = random.Random(seed)
    study = []
    for el in ('Wall', 'Beam', 'Slab', 'Column'):
        for lv in ('Low', 'Medium', 'High'):
            cls = sorted((r for r in rows if r['role'] == 'subset' and r['element'] == el and r['damage_level'] == lv),
                         key=lambda r: r['image_id'])
            study += [dict(r, set='study') for r in rng.sample(cls, per_class)]
    res = sorted((r for r in rows if r['role'] == 'reserve'), key=lambda r: r['image_id'])
    reserve = [dict(r, set='reserve') for r in rng.sample(res, reserve_n)]
    return study + reserve


def element_list(p):
    """Indices the page lists: p >= THRESHOLD, sorted by probability, the first choice always."""
    order = np.argsort(-p, kind='stable')
    return tuple(int(i) for i in order if p[i] >= THRESHOLD or i == order[0])


def compare(ref_e, ref_d, e, d):
    ae = ref_e.argmax(1) == e.argmax(1)
    ad = ref_d.argmax(1) == d.argmax(1)
    lists = np.array([element_list(a) == element_list(b) for a, b in zip(ref_e, e)])
    n = len(ae)
    return dict(n=n,
                element_argmax_agree=int(ae.sum()), element_argmax_agree_pct=round(100 * ae.mean(), 2),
                damage_argmax_agree=int(ad.sum()), damage_argmax_agree_pct=round(100 * ad.mean(), 2),
                both_agree_pct=round(100 * (ae & ad).mean(), 2),
                element_list_same_pct=round(100 * lists.mean(), 2),
                max_abs_element=float(np.abs(ref_e - e).max()), max_abs_damage=float(np.abs(ref_d - d).max()),
                mean_abs_element=float(np.abs(ref_e - e).mean()), mean_abs_damage=float(np.abs(ref_d - d).mean()))


def run_onnx(path: Path, x: np.ndarray, threads: int, bs=32):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])
    pe, pd = [], []
    t = time.perf_counter()
    for i in range(0, len(x), bs):
        e, d = s.run(None, {'pixels': x[i:i + bs]})
        pe.append(e)
        pd.append(d)
    sec = time.perf_counter() - t
    t1 = time.perf_counter()                      # one photo at a time, as in the browser
    for i in range(8):
        s.run(None, {'pixels': x[i:i + 1]})
    one = (time.perf_counter() - t1) / 8
    return np.concatenate(pe), np.concatenate(pd), dict(ms_per_photo_batched=round(1000 * sec / len(x), 1),
                                                      ms_one_photo=round(1000 * one, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--model-dir', type=Path)
    ap.add_argument('--images', type=Path, help='folder with images/<element>/<level>/<id>.webp')
    ap.add_argument('--split', type=Path, help='split.csv (results/02_splits in the repository)')
    ap.add_argument('--from-ref', type=Path, help='reuse a reference written earlier with --ref-dir (inputs + '
                                                   'PyTorch answers): checks only the ONNX files')
    ap.add_argument('--limit', type=int, help='with --from-ref: only N evenly spaced photos (a quick screen)')
    ap.add_argument('--onnx', nargs='+', type=Path, required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--per-class', type=int, default=20)
    ap.add_argument('--reserve-n', type=int, default=120)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--ref-dir', type=Path, help='also write the browser-test reference here')
    ap.add_argument('--ref-onnx', type=Path, help='the ONNX file the site uses (its Python answers go into ref.json)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    if a.from_ref:          # re-check new ONNX files against a saved reference: no PyTorch, no image decoding
        saved = json.loads((a.from_ref / 'ref.json').read_text())['items']
        if a.limit:                                    # evenly spaced, so both photo sets stay in the screen
            saved = [saved[i] for i in np.unique(np.linspace(0, len(saved) - 1, a.limit).astype(int))]
        photos = [dict(r, image_id=r['id'], relative_path=r['file'], damage_level=r['damage']) for r in saved]
        xn = np.stack([np.fromfile(a.from_ref / 'bin' / f"{r['id']}.bin", '<f4').reshape(3, 224, 224) for r in saved])
        pt_e = np.array([r['pt_element'] for r in saved], np.float32)
        pt_d = np.array([r['pt_damage'] for r in saved], np.float32)
        t_prep = t_pt = 0.0
    else:
        ref, net, cfg = load_reference(a.model_dir)
        photos = pick_photos(a.split, a.per_class, a.reserve_n, a.seed)
        paths = [a.images / r['relative_path'] for r in photos]
        t = time.perf_counter()
        cache = torch.stack([ref.load_photo(p, cfg['cache_side']) for p in paths])      # uint8 (N, 3, 384, 384)
        x = ref.to_input(cache, cfg['input_size'])                                       # float (N, 3, 224, 224)
        t_prep = time.perf_counter() - t
        t = time.perf_counter()
        pt_e, pt_d = ref.predict_tensors(net, cache, 'cpu', bs=32)                      # the reference, float32
        t_pt = time.perf_counter() - t
        xn = x.numpy().astype(np.float32)
    sets = {'study': np.array([r['set'] == 'study' for r in photos]),
            'reserve': np.array([r['set'] == 'reserve' for r in photos])}
    sets['all'] = np.ones(len(photos), bool)

    out = dict(photos=dict(study=int(sets['study'].sum()), reserve=int(sets['reserve'].sum()), seed=a.seed),
               threshold=THRESHOLD, reference='predict.py CrackNet, float32, PyTorch %s, CPU' % torch.__version__,
               pytorch_ms_per_photo_batched=round(1000 * t_pt / len(photos), 1) if t_pt else None,
               from_ref=str(a.from_ref) if a.from_ref else None, files={})
    probs = {}
    for p in a.onnx:
        e, d, timing = run_onnx(p, xn, a.threads)
        probs[p.name] = (e, d)
        out['files'][p.name] = dict(mb=round(p.stat().st_size / 1e6, 1), **timing,
                                    **{k: compare(pt_e[m], pt_d[m], e[m], d[m]) for k, m in sets.items()})
        r = out['files'][p.name]['all']
        print(f"{p.name:22s} {out['files'][p.name]['mb']:6.1f} MB  element {r['element_argmax_agree']}/{r['n']} "
              f"({r['element_argmax_agree_pct']}%)  damage {r['damage_argmax_agree']}/{r['n']} "
              f"({r['damage_argmax_agree_pct']}%)  lists same {r['element_list_same_pct']}%  "
              f"max|dp| {r['max_abs_element']:.2e} / {r['max_abs_damage']:.2e}  {timing}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))

    if a.from_ref and a.ref_onnx and not a.limit:     # store the site file's own answers for tools/browser_test.py
        path = a.from_ref / 'ref.json'
        saved = json.loads(path.read_text())
        oe, od = probs[a.ref_onnx.name]
        for i, r in enumerate(saved['items']):
            r['onnx_element'] = [float(v) for v in oe[i]]
            r['onnx_damage'] = [float(v) for v in od[i]]
        saved['onnx'] = a.ref_onnx.name
        path.write_text(json.dumps(saved, indent=0))
        print('updated', path, 'with the answers of', a.ref_onnx.name)

    if a.ref_dir and not a.from_ref:
        a.ref_dir.mkdir(parents=True, exist_ok=True)
        (a.ref_dir / 'bin').mkdir(exist_ok=True)
        oe, od = probs[a.ref_onnx.name] if a.ref_onnx else (None, None)
        items = []
        for i, r in enumerate(photos):
            rgb = cache[i].permute(1, 2, 0).contiguous().numpy()                      # (384, 384, 3) uint8, HWC
            xn[i].astype('<f4').tofile(a.ref_dir / 'bin' / f"{r['image_id']}.bin")
            items.append(dict(id=r['image_id'], set=r['set'], file=r['relative_path'], element=r['element'],
                              damage=r['damage_level'], source=r['source'],
                              rgb384_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                              pt_element=[float(v) for v in pt_e[i]], pt_damage=[float(v) for v in pt_d[i]],
                              onnx_element=None if oe is None else [float(v) for v in oe[i]],
                              onnx_damage=None if od is None else [float(v) for v in od[i]]))
        (a.ref_dir / 'ref.json').write_text(json.dumps(dict(onnx=a.ref_onnx.name if a.ref_onnx else None,
                                                            items=items), indent=0))
        print('reference for the browser test:', a.ref_dir, len(items), 'photos')
    print(f'preprocessing {t_prep:.1f} s, PyTorch {t_pt:.1f} s for {len(photos)} photos')


if __name__ == '__main__':
    main()
