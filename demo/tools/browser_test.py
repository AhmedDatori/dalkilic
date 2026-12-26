#!/usr/bin/env python3
"""Run the real page in headless Chromium and compare its answers with Python on the same photos.

Serves a temporary folder on 127.0.0.1 (python -m http.server, stopped at the end) that holds the site, the photos and
the reference written by tools/parity.py, opens site/index.html and, for every photo, calls
window.crackDemo.classify(blob, {debug: true}): the page's own decoding, preparation (assets/js/imaging.js) and model
(assets/js/worker.js + onnxruntime-web, WebAssembly). Measured per photo:
  - the 384 x 384 RGB image: byte-identical to Pillow's (predict.py's load_photo)? (SHA-256 of the bytes)
  - the 224 x 224 input: largest difference to torch's to_input
  - the probabilities: against the same ONNX file in Python (onnxruntime, CPU) and against PyTorch (predict.py, fp32)
Also checks the upload path (file input) and the example buttons, and collects console errors.

    python tools/browser_test.py --site site --ref work/ref --images IMAGES_DIR --out work/browser.json \
        [--n 360] [--chrome /path/to/chrome] [--screenshots DIR]

--ref is the folder tools/parity.py wrote (ref.json + bin/); run parity.py --from-ref ... --ref-onnx site/model/X.onnx
first so ref.json holds the Python answers of the site's model file.
"""
import argparse
import glob
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

THRESHOLD = 0.14

CLASSIFY_JS = """async ({ file, bin }) => {
  const blob = await (await fetch(file)).blob();
  const r = await window.crackDemo.classify(blob, { debug: true });
  const digest = await crypto.subtle.digest('SHA-256', r.rgb384);
  const hash = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
  const ref = new Float32Array(await (await fetch(bin)).arrayBuffer());
  const x = new Float32Array(r.input);
  let maxd = 0;
  for (let i = 0; i < x.length; i++) { const d = Math.abs(x[i] - ref[i]); if (d > maxd) maxd = d; }
  return { element: r.element, damage: r.damage, rgbHash: hash, inputMaxDiff: maxd, ms: r.ms, size: r.size };
}"""


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def find_chrome():
    """The newest Chromium that Playwright installed (any version: the page needs nothing special)."""
    import re
    for pat in ('~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome',
                '~/.cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell'):
        hits = glob.glob(os.path.expanduser(pat))
        if hits:
            return max(hits, key=lambda p: int(re.search(r'-(\d+)/chrome', p).group(1)))
    return None


def element_list(p):
    order = np.argsort(-np.asarray(p), kind='stable')
    return tuple(int(i) for i in order if p[i] >= THRESHOLD or i == order[0])


def agree(a_e, a_d, b_e, b_d):
    a_e, a_d, b_e, b_d = map(np.asarray, (a_e, a_d, b_e, b_d))
    ae = a_e.argmax(1) == b_e.argmax(1)
    ad = a_d.argmax(1) == b_d.argmax(1)
    lists = np.array([element_list(x) == element_list(y) for x, y in zip(a_e, b_e)])
    return dict(n=len(ae), element_agree=int(ae.sum()), element_agree_pct=round(100 * ae.mean(), 2),
                damage_agree=int(ad.sum()), damage_agree_pct=round(100 * ad.mean(), 2),
                both_agree_pct=round(100 * (ae & ad).mean(), 2), element_list_same_pct=round(100 * lists.mean(), 2),
                max_abs_element=float(np.abs(a_e - b_e).max()), max_abs_damage=float(np.abs(a_d - b_d).max()))


def wait_port(port, timeout=20):
    t = time.time()
    while time.time() - t < timeout:
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1', port)) == 0:
                return
        time.sleep(0.2)
    raise RuntimeError('the test server did not start')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--site', required=True, type=Path)
    ap.add_argument('--ref', required=True, type=Path, help='folder written by tools/parity.py (ref.json, bin/)')
    ap.add_argument('--images', required=True, type=Path, help='folder with images/<element>/<level>/<id>.webp')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--n', type=int, default=0, help='number of photos (evenly spaced; default all)')
    ap.add_argument('--chrome', help='Chromium/Chrome binary (default: newest under ~/.cache/ms-playwright)')
    ap.add_argument('--screenshots', type=Path, help='also save desktop.png and mobile.png here')
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    ref = json.loads((a.ref / 'ref.json').read_text())
    items = ref['items']
    if a.n and a.n < len(items):
        items = [items[i] for i in np.unique(np.linspace(0, len(items) - 1, a.n).astype(int))]
    if items[0].get('onnx_element') is None:
        sys.exit('ref.json has no ONNX answers: run tools/parity.py --from-ref ... --ref-onnx SITE_MODEL first')

    serve = Path(tempfile.mkdtemp(prefix='crack_demo_test_'))
    (serve / 'site').symlink_to(a.site.resolve())
    (serve / 'photos').symlink_to(a.images.resolve())
    (serve / 'ref').symlink_to(a.ref.resolve())
    port = free_port()
    server = subprocess.Popen([sys.executable, '-I', '-m', 'http.server', str(port), '--bind', '127.0.0.1',
                               '--directory', str(serve)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f'http://127.0.0.1:{port}'
    logs, results = [], []
    try:
        wait_port(port)
        chrome = a.chrome or find_chrome()
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
            ctx = browser.new_context(viewport={'width': 1280, 'height': 900})
            page = ctx.new_page()
            page.on('console', lambda m: logs.append(f'{m.type}: {m.text}') if m.type in ('error', 'warning') else None)
            page.on('pageerror', lambda e: logs.append(f'pageerror: {e}'))
            t0 = time.time()
            page.goto(f'{base}/site/index.html', wait_until='load')
            page.wait_for_function('window.crackDemo !== undefined')
            page.evaluate('() => window.crackDemo.ready()')
            load_s = time.time() - t0
            print(f'page + model ready in {load_s:.1f} s ({browser.version})', flush=True)
            t1 = time.time()
            for k, it in enumerate(items):
                r = page.evaluate(CLASSIFY_JS, {'file': f"/photos/{it['file']}", 'bin': f"/ref/bin/{it['id']}.bin"})
                r['id'] = it['id']
                results.append(r)
                if k % 40 == 0:
                    print(f"{k:4d} {it['id']} model {r['ms']['model']:.0f} ms, prepare {r['ms']['prepare']:.0f} ms", flush=True)
            run_s = time.time() - t1

            # the upload path and an example button, as a visitor uses them
            up = items[0]
            page.set_input_files('#file', str(a.images / up['file']))
            page.wait_for_selector('.res-sec', timeout=60000)
            upload_ok = page.locator('.el-list li').count() == 4 and page.locator('.dm-list li').count() == 3
            page.locator('.ex').first.click()
            page.wait_for_function("document.querySelector('.res-photo figcaption')?.textContent.includes('Project label')",
                                   timeout=60000)
            page.wait_for_selector('.res-sec', timeout=60000)
            example_ok = page.locator('.el-list li').count() == 4
            browser_version = browser.version
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)
        for link in ('site', 'photos', 'ref'):   # remove the links only, never what they point to
            (serve / link).unlink(missing_ok=True)
        serve.rmdir()

    ids = [r['id'] for r in results]
    by = {it['id']: it for it in items}
    be = [r['element'] for r in results]
    bd = [r['damage'] for r in results]
    sets = {'all': ids, 'study': [i for i in ids if by[i]['set'] == 'study'],
            'reserve': [i for i in ids if by[i]['set'] == 'reserve']}
    idx = {i: k for k, i in enumerate(ids)}
    summary = dict(browser=browser_version, onnx=ref.get('onnx'), photos=len(results),
                   page_and_model_ready_s=round(load_s, 1), seconds_for_all_photos=round(run_s, 1),
                   upload_path_ok=upload_ok, example_button_ok=example_ok,
                   rgb384_identical=sum(r['rgbHash'] == by[r['id']]['rgb384_sha256'] for r in results),
                   input224_max_abs_diff=max(r['inputMaxDiff'] for r in results),
                   ms_model_median=round(float(np.median([r['ms']['model'] for r in results])), 1),
                   ms_prepare_median=round(float(np.median([r['ms']['prepare'] for r in results])), 1),
                   console=logs[:50])
    for name, sel in sets.items():
        if not sel:
            continue
        k = [idx[i] for i in sel]
        summary[f'vs_python_onnx_{name}'] = agree([be[j] for j in k], [bd[j] for j in k],
                                                  [by[i]['onnx_element'] for i in sel], [by[i]['onnx_damage'] for i in sel])
        summary[f'vs_pytorch_{name}'] = agree([be[j] for j in k], [bd[j] for j in k],
                                              [by[i]['pt_element'] for i in sel], [by[i]['pt_damage'] for i in sel])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(summary=summary, photos=results), indent=0))
    print(json.dumps(summary, indent=1))

    if a.screenshots:
        screenshots(a.site, a.screenshots, a.chrome or find_chrome())


def screenshots(site: Path, out: Path, chrome):
    """desktop.png (light, 1440 px wide) and mobile.png (dark, 390 px wide), each with a result on screen."""
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    port = free_port()
    server = subprocess.Popen([sys.executable, '-I', '-m', 'http.server', str(port), '--bind', '127.0.0.1',
                               '--directory', str(site.resolve())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_port(port)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
            for name, opts, example, full in (
                    ('desktop', dict(viewport={'width': 1440, 'height': 1000}, color_scheme='light'), 1, True),
                    ('mobile', dict(viewport={'width': 390, 'height': 844}, device_scale_factor=2, is_mobile=True,
                                    has_touch=True, color_scheme='dark'), 3, True)):
                ctx = browser.new_context(**opts)
                page = ctx.new_page()
                page.goto(f'http://127.0.0.1:{port}/index.html', wait_until='load')
                page.wait_for_function('window.crackDemo !== undefined')
                page.evaluate('() => window.crackDemo.ready()')
                page.locator('.ex').nth(example).click()
                page.wait_for_selector('.res-sec', timeout=60000)
                page.wait_for_timeout(900)                       # let the bars finish growing
                page.evaluate('() => window.scrollTo(0, 0)')
                page.screenshot(path=str(out / f'{name}.png'), full_page=full)
                print('saved', out / f'{name}.png')
                ctx.close()
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == '__main__':
    main()
