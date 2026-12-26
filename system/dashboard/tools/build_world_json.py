"""Convert the Blender world metadata into a compact 2D world description for the dashboard."""
import json, math, os, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, '..', 'environment', 'export', 'world_metadata.json')
DST = os.path.join(ROOT, 'src', 'data', 'world.json')
d = json.load(open(SRC))

PASSABLE = {'door', 'entrance'}
r2 = lambda v: round(v, 2)


def level_key(b, f):
    return 'G' if f == 0 else f'{b}-{f}'


levels = collections.defaultdict(lambda: dict(solids=[], doors=[], rooms=[], glass=[]))
findings = []
for e in d['elements']:
    if e['type'] in ('beam', 'slab'):
        continue
    f = e['floor']
    lk = level_key(e['building'], f)
    x0, y0 = e['world_min'][:2]
    x1, y1 = e['world_max'][:2]
    if e['type'] == 'column':
        levels[lk]['solids'].append([r2(x0), r2(y0), r2(x1), r2(y1)])
    else:
        # split the wall footprint at door openings (gaps at floor level)
        axis_x = (x1 - x0) >= (y1 - y0)
        gaps = []
        for o in e.get('openings', []):
            if 'p0' not in o:
                continue
            lo = min(o['p0'][0], o['p1'][0]) if axis_x else min(o['p0'][1], o['p1'][1])
            hi = max(o['p0'][0], o['p1'][0]) if axis_x else max(o['p0'][1], o['p1'][1])
            if o['type'] in PASSABLE:
                gaps.append((lo, hi))
                levels[lk]['doors'].append([r2(o['p0'][0]), r2(o['p0'][1]), r2(o['p1'][0]), r2(o['p1'][1]), o['type']])
            elif o['type'] in ('shop', 'window', 'balcony_door'):
                levels[lk]['glass'].append([r2(o['p0'][0]), r2(o['p0'][1]), r2(o['p1'][0]), r2(o['p1'][1]), o['type']])
        a0, a1 = (x0, x1) if axis_x else (y0, y1)
        cur = a0
        for lo, hi in sorted(gaps):
            if lo > cur + 0.01:
                seg = (cur, lo)
                levels[lk]['solids'].append([r2(seg[0]), r2(y0), r2(seg[1]), r2(y1)] if axis_x else
                                            [r2(x0), r2(seg[0]), r2(x1), r2(seg[1])])
            cur = max(cur, hi)
        if a1 > cur + 0.01:
            levels[lk]['solids'].append([r2(cur), r2(y0), r2(a1), r2(y1)] if axis_x else
                                        [r2(x0), r2(cur), r2(x1), r2(a1)])
    tags = [t for t in e.get('damage', []) if t]
    if tags:
        findings.append(dict(id=e['id'], building=e['building'], floor=f, level=lk, element=e['type'],
                             x=r2((x0 + x1) / 2), y=r2((y0 + y1) / 2), tags=tags))

plans = {}
for p in d['plans']:
    lk = level_key(p['building'], p['floor'])
    levels[lk]['rooms'] += [dict(type=r['type'], poly=[[r2(a), r2(b)] for a, b in r['poly']], collapsed=r['collapsed'])
                            for r in p['rooms']]
    plans[f"{p['building']}-{p['floor']}"] = dict(building=p['building'], floor=p['floor'], z=r2(p['z']), height=r2(p['height']),
                     stair=[[r2(a), r2(b)] for a, b in p['stair']], hall=[[r2(a), r2(b)] for a, b in p['hall']],
                     stair_entry=[r2(v) for v in p['stair_entry']], stair_arrival=[r2(v) for v in p['stair_arrival']],
                     stair_path=p.get('stair_path', []))

buildings = []
for b in d['buildings']:
    ox, oy = b['origin'][:2]
    yaw = math.radians(b['yaw_deg'])
    W, D = b['width'], b['depth']
    pts = [(0, 0), (W, 0), (W, D), (0, D)]
    poly = [[r2(ox + x * math.cos(yaw) - y * math.sin(yaw)), r2(oy + x * math.sin(yaw) + y * math.cos(yaw))] for x, y in pts]
    buildings.append(dict(id=b['id'], damage=b['damage_level'], damage_name=b['damage_name'], floors=b['floors'],
                          apartments=b['apartments_per_floor'], poly=poly, entry_allowed=b['entry_allowed']))

zones = []
for z in d['zones']:
    if 'world_poly' in z:
        zones.append(dict(kind=z['kind'], building=z.get('building'), floor=z.get('floor'), reason=z['reason'],
                          poly=[[r2(a), r2(b)] for a, b in z['world_poly']]))
    elif 'world_line' in z:
        zones.append(dict(kind='fissure', reason=z['reason'], line=[[r2(a), r2(b)] for a, b in z['world_line']]))

out = dict(bounds=[-45, -26, 100, 26], road_half_width=d['road_half_width'], sidewalk_outer=d['sidewalk_outer'],
           buildings=buildings, levels=levels, plans=plans, zones=zones, cars=d['cars'], obstacles=d['obstacles'],
           findings=findings, home=[-34.0, 0.0])
json.dump(out, open(DST, 'w'), separators=(',', ':'))
print('levels', {k: len(v['solids']) for k, v in levels.items()})
print('findings', len(findings), collections.Counter(t for f in findings for t in f['tags']))
print('size KB', os.path.getsize(DST) // 1024)
