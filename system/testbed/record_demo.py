"""Colab: record a backup video of a full mission in the dashboard (headless Chromium), then the brain inspector.

    python record_demo.py OUT_DIR [--minutes 7] [--url http://127.0.0.1:5173]

Starts the mission from the dashboard's own "Start mission" button, keeps the split view (camera + discovered map),
opens the brain panel and the evidence, and finally records the decision inspector (/?view=inspector).
Writes OUT_DIR/mission.webm and OUT_DIR/inspector.webm, plus screenshots.
"""
import argparse
import shutil
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--minutes', type=float, default=7)
    ap.add_argument('--url', default='http://127.0.0.1:5173')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    size = {'width': 1600, 'height': 900}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=['--use-gl=swiftshader', '--enable-unsafe-swiftshader'])
        ctx = browser.new_context(viewport=size, record_video_dir=str(out / 'raw'), record_video_size=size)
        page = ctx.new_page()
        page.goto(a.url, wait_until='load')
        page.wait_for_timeout(4000)
        page.get_by_role('button', name='Start mission').click()
        t0 = time.time()
        shots = 0
        end = t0 + a.minutes * 60
        while time.time() < end:
            page.wait_for_timeout(15000)
            el = time.time() - t0
            try:
                if 150 < el < 170:                                   # a moment on the brain panel
                    page.get_by_role('button', name='Brain', exact=False).first.click(timeout=2000)
                if 230 < el < 250:
                    page.get_by_role('button', name='Activity', exact=False).first.click(timeout=2000)
            except Exception:
                pass
            page.screenshot(path=str(out / f'mission_{shots:02d}.png'))
            shots += 1
        video = page.video.path()
        ctx.close()
        shutil.move(video, out / 'mission.webm')
        ctx = browser.new_context(viewport=size, record_video_dir=str(out / 'raw'), record_video_size=size)
        page = ctx.new_page()
        page.goto(a.url + '/?view=inspector', wait_until='load')
        page.wait_for_timeout(5000)
        buttons = page.locator('.insp-list button')
        for k in range(min(4, buttons.count())):
            buttons.nth(k).click()
            page.wait_for_timeout(9000)
            page.screenshot(path=str(out / f'inspector_{k}.png'))
            page.mouse.wheel(0, 700)
            page.wait_for_timeout(5000)
            page.mouse.wheel(0, -2000)
        video = page.video.path()
        ctx.close()
        shutil.move(video, out / 'inspector.webm')
        browser.close()
    shutil.rmtree(out / 'raw', ignore_errors=True)
    print('recorded', out)


if __name__ == '__main__':
    main()
