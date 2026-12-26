"""Start a mission on the running base station and report progress (headless check / scripted demo run).

    python drive.py [--seconds 300] [--every 30] [--no-start]
"""
import argparse
import asyncio
import json
import time

import websockets


async def main(a):
    async with websockets.connect('ws://127.0.0.1:8765/ws', max_size=2 ** 26) as ws:
        if not a.no_start:
            await ws.send(json.dumps({'type': 'start'}))
            await asyncio.sleep(1)
            await ws.send(json.dumps({'type': 'all', 'cmd': 'resume'}))
        t0, nxt = time.time(), 0
        while time.time() - t0 < a.seconds:
            m = json.loads(await ws.recv())
            if time.time() - t0 < nxt:
                continue
            nxt += a.every
            robots = ' '.join(f"{r['id']}({r['x']:.1f},{r['y']:.1f} {r['state']} {r['distance']}m)" for r in m['robots'])
            st = m.get('stats', {})
            insp = m.get('inspection', {})
            brain = m.get('brain', {})
            print(f"t={m['t']:.0f}s connected={m['connected']} {robots} | scans={st.get('scans')} frames={st.get('frames')} "
                  f"vision ok/err={st.get('vision_ok')}/{st.get('vision_errors')} zooms={st.get('zooms', 0)} cleared={st.get('cleared', 0)} "
                  f"findings={len(m['findings'])} inspected={insp.get('area')} brain calls/fallbacks={brain.get('calls')}/{brain.get('fallbacks')} "
                  f"err={st.get('lastVisionError', '')}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=300)
    ap.add_argument('--every', type=float, default=30)
    ap.add_argument('--no-start', action='store_true')
    asyncio.run(main(ap.parse_args()))
