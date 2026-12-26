"""Colab: log a running mission's numbers over time (no control), for the mission analysis.

    python measure.py OUT_DIR [--seconds 740] [--every 10]

Reads the base station's live state (same websocket as the dashboard) and appends one JSON line per sample to
OUT_DIR/timeline.jsonl: mapped area, camera-inspected area, distance per robot, findings, close-ups, vision and brain
counters. Ends by saving the last full state (final.json).
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import websockets


def pick(m):
    st, insp, brain, mp = m.get('stats', {}) or {}, m.get('inspection', {}) or {}, m.get('brain', {}) or {}, m.get('map', {}) or {}
    return dict(t=round(m.get('t', 0), 1), started=m.get('started'), mapped=round(mp.get('mappedArea', 0) or 0, 1),
                inspected=insp.get('area'), frames=insp.get('frames'), zooms=insp.get('zooms'), cleared=insp.get('cleared'),
                findings=len(m.get('findings', [])),
                robots={r['id']: dict(x=round(r['x'], 2), y=round(r['y'], 2), state=r.get('state'), distance=r.get('distance'),
                                      task=r.get('task')) for r in m.get('robots', [])},
                vision_ok=st.get('vision_ok'), vision_errors=st.get('vision_errors'), brain_calls=brain.get('calls'),
                brain_fallbacks=brain.get('fallbacks'))


async def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / 'timeline.jsonl').open('w')
    last, nxt = None, 0.0
    async with websockets.connect('ws://127.0.0.1:8765/ws', max_size=2 ** 27) as ws:
        t0 = time.time()
        while time.time() - t0 < a.seconds:
            m = json.loads(await ws.recv())
            if 'robots' not in m:
                continue
            last = m
            if time.time() - t0 >= nxt:
                nxt += a.every
                log.write(json.dumps(pick(m)) + '\n')
                log.flush()
    final = {k: v for k, v in last.items() if k not in ('frames', 'map')}
    final['map'] = {k: v for k, v in (last.get('map') or {}).items() if not isinstance(v, (list, dict)) or k == 'layers'}
    (out / 'final.json').write_text(json.dumps(final, indent=1, default=str)[:20_000_000])
    print('measured', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--seconds', type=float, default=740)
    ap.add_argument('--every', type=float, default=10)
    asyncio.run(main(ap.parse_args()))
