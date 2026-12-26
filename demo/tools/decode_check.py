#!/usr/bin/env python3
"""Does the browser decode JPEG and PNG photos to the same pixels as Pillow? (browser_test.py uses WebP photos.)

Takes N of the reference photos, saves a JPEG (quality 90, Pillow's default 4:2:0 chroma) and a PNG copy of each in a
temporary folder, and prepares each file the predict.py way in Python (Pillow decode, 384 x 384 BICUBIC, torch
bilinear-antialias 224, the site's ONNX file in onnxruntime). The page prepares and runs the same files
(window.crackDemo.classify with debug). Reports, per format: how many 384 px images are byte-identical, the largest
pixel difference, and the agreement of the answers.

    python tools/decode_check.py --site site --ref work/ref --images IMAGES_DIR --out work/decode.json [--n 20]
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from browser_test import agree, find_chrome, free_port, wait_port   # noqa: E402

PAGE_JS = """async ({ file, raw }) => {
  const blob = await (await fetch(file)).blob();
  const r = await window.crackDemo.classify(blob, { debug: true });
  const ref = new Uint8Array(await (await fetch(raw)).arrayBuffer());
  const mine = new Uint8Array(r.rgb384);
  let maxd = 0, diff = 0;
  for (let i = 0; i < mine.length; i++) { const d = Math.abs(mine[i] - ref[i]); if (d) diff++; if (d > maxd) maxd = d; }
  return { element: r.element, damage: r.damage, maxDiff: maxd, bytesDifferent: diff, n: mine.length };
}"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--site', required=True, type=Path)
    ap.add_argument('--ref', required=True, type=Path)
    ap.add_argument('--images', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--chrome')
    a = ap.parse_args()
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from playwright.sync_api import sync_playwright

    ref = json.loads((a.ref / 'ref.json').read_text())
    items = [ref['items'][i] for i in np.unique(np.linspace(0, len(ref['items']) - 1, a.n).astype(int))]
    work = Path(tempfile.mkdtemp(prefix='crack_decode_'))
    files = []
    for it in items:
        im = Image.open(a.images / it['file']).convert('RGB')
        for fmt, ext, kw in (('jpeg', 'jpg', dict(quality=90)), ('png', 'png', {})):
            f = work / f"{it['id']}.{ext}"
            im.save(f, fmt.upper(), **kw)
            files.append((fmt, f))
    # Python, the predict.py way
    onnx_file = a.site / 'model' / Path(ref['onnx']).name if ref.get('onnx') else next((a.site / 'model').glob('*.onnx'))
    sess = ort.InferenceSession(str(onnx_file), providers=['CPUExecutionProvider'])
    py = {}
    for fmt, f in files:
        rgb = np.asarray(Image.open(f).convert('RGB').resize((384, 384), Image.BICUBIC))
        rgb.tofile(f.with_suffix(f.suffix + '.rgb'))
        x = F.interpolate(torch.from_numpy(rgb.transpose(2, 0, 1).copy())[None].float() / 255.0, size=(224, 224),
                          mode='bilinear', antialias=True, align_corners=False).numpy()
        e, d = sess.run(None, {'pixels': x})
        py[f.name] = (e[0], d[0])

    serve = Path(tempfile.mkdtemp(prefix='crack_decode_serve_'))
    (serve / 'site').symlink_to(a.site.resolve())
    (serve / 'files').symlink_to(work)
    port = free_port()
    server = subprocess.Popen([sys.executable, '-I', '-m', 'http.server', str(port), '--bind', '127.0.0.1',
                               '--directory', str(serve)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res = {}
    try:
        wait_port(port)
        chrome = a.chrome or find_chrome()
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
            page = browser.new_page()
            page.goto(f'http://127.0.0.1:{port}/site/index.html', wait_until='load')
            page.wait_for_function('window.crackDemo !== undefined')
            page.evaluate('() => window.crackDemo.ready()')
            for fmt, f in files:
                res[f.name] = (fmt, page.evaluate(PAGE_JS, {'file': f'/files/{f.name}', 'raw': f'/files/{f.name}.rgb'}))
            version = browser.version
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)
        for link in ('site', 'files'):           # remove the links only, never what they point to
            (serve / link).unlink(missing_ok=True)
        serve.rmdir()
        shutil.rmtree(work, ignore_errors=True)    # the JPEG/PNG copies

    summary = dict(browser=version, photos=len(items), onnx=onnx_file.name)
    for fmt in ('jpeg', 'png'):
        names = [n for n, (f, _) in res.items() if f == fmt]
        r = [res[n][1] for n in names]
        summary[fmt] = dict(identical_384=sum(x['maxDiff'] == 0 for x in r), of=len(r),
                            max_pixel_diff=max(x['maxDiff'] for x in r),
                            mean_share_of_bytes_different=round(float(np.mean([x['bytesDifferent'] / x['n'] for x in r])), 5),
                            answers=agree([x['element'] for x in r], [x['damage'] for x in r],
                                          [py[n][0] for n in names], [py[n][1] for n in names]))
    a.out.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
