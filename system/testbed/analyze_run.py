"""Colab: analysis of a measured mission (measured_run.sh): mapping speed, coverage, crack detection, vision accuracy, brain.

    python analyze_run.py RUN_DIR [--scene /content/scenes/flat] [--station http://127.0.0.1:8765]

Reads RUN_DIR/timeline.jsonl, score/score.json, brain_traces.json and the station's live snapshot (findings with
positions). Unmatched findings are split by distance to the nearest crack photo: duplicates (< 1 m: a second finding on
an already-found photo), near misses (1-2 m) and real false alarms (> 2 m: nothing there).
Writes RUN_DIR/analysis.json and prints it.
"""
import argparse
import json
import math
import urllib.request
from pathlib import Path

import numpy as np

ELEMENTS, RISKS = ['wall', 'beam', 'slab', 'column'], ['low', 'medium', 'high']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--scene', default='/content/scenes/flat')
    ap.add_argument('--station', default='http://127.0.0.1:8765')
    a = ap.parse_args()
    run, scene = Path(a.run), Path(a.scene)
    tl = [json.loads(x) for x in (run / 'timeline.jsonl').read_text().splitlines() if x.strip()]
    tl = [x for x in tl if x.get('started')] or tl
    t0 = tl[0]['t']
    occ = np.load(scene / 'occupancy.npz')
    footprint = float(occ['floor'].sum() * occ['res'] ** 2)
    free = float((occ['floor'] & ~occ['low'] & ~occ['high']).sum() * occ['res'] ** 2)
    final = tl[-1]

    def first_time(key, frac, total):
        for x in tl:
            if (x.get(key) or 0) >= frac * total:
                return round(x['t'] - t0)
        return None

    mapping = dict(building_footprint_m2=round(footprint), free_floor_m2=round(free), mapped_m2=final['mapped'],
                   mapped_pct_of_footprint=round(100 * final['mapped'] / footprint, 1),
                   seconds_to_50pct=first_time('mapped', 0.5, footprint), seconds_to_80pct=first_time('mapped', 0.8, footprint),
                   seconds_to_90pct=first_time('mapped', 0.9, footprint),
                   seconds_to_95pct_of_final=first_time('mapped', 0.95, final['mapped']),
                   mapped_at_60s=next((x['mapped'] for x in tl if x['t'] - t0 >= 60), None),
                   mapped_at_180s=next((x['mapped'] for x in tl if x['t'] - t0 >= 180), None),
                   mapped_at_300s=next((x['mapped'] for x in tl if x['t'] - t0 >= 300), None),
                   distance_m={k: v['distance'] for k, v in final['robots'].items()},
                   camera_inspected_m2=final.get('inspected'))
    mission_s = round(final['t'] - t0)
    sc = json.loads((run / 'score' / 'score.json').read_text())
    panels = json.loads((scene / 'anchors.json').read_text())
    snap = json.loads(urllib.request.urlopen(a.station + '/api/snapshot', timeout=20).read())
    findings = [f for f in snap['findings'] if f.get('positionType') == 'surface_point']
    matched = {r['finding'] for r in sc['rows'] if r['finding']}
    dup = near = false = 0
    for f in findings:
        if f['id'] in matched:
            continue
        d = min(math.dist((f['x'], f['y'], f['z']), q['center']) for q in panels)
        if d < 1.0:
            dup += 1
        elif d < 2.0:
            near += 1
        else:
            false += 1
    rows = sc['rows']
    found = [r for r in rows if r['found']]
    seen = [r for r in rows if r['seen']]
    conf_e = np.zeros((4, 4), int)
    conf_r = np.zeros((3, 3), int)
    for r in found:
        conf_e[ELEMENTS.index(r['element']), ELEMENTS.index(r['pred_element'])] += 1
        conf_r[RISKS.index(r['risk']), RISKS.index(r['pred_risk'])] += 1
    within_one = np.mean([abs(RISKS.index(r['risk']) - RISKS.index(r['pred_risk'])) <= 1 for r in found]) if found else None
    first_find = next((round(x['t'] - t0) for x in tl if x['findings'] > 0), None)
    detection = dict(crack_photos_hidden=len(rows), seen_by_a_camera=len(seen), seen_pct=round(100 * len(seen) / len(rows), 1),
                     found=len(found), found_pct_of_all=round(100 * len(found) / len(rows), 1),
                     found_pct_of_seen=round(100 * len(found) / max(1, len(seen)), 1),
                     findings_reported=len(findings), correct_findings=len(found), duplicate_findings=dup,
                     near_miss_findings_1_to_2m=near, false_alarms_over_2m=false,
                     precision_pct=round(100 * len(found) / max(1, len(findings)), 1),
                     precision_counting_duplicates_as_correct_pct=round(100 * (len(found) + dup) / max(1, len(findings)), 1),
                     seconds_to_first_finding=first_find,
                     found_by_element={e: f"{sum(r['found'] for r in rows if r['element'] == e)}/{sum(r['element'] == e for r in rows)}" for e in ELEMENTS},
                     team_photos=sc['team_test'], student_photos=sc['student_test'])
    vision = dict(element_accuracy_pct=round(100 * sc['overall']['element_accuracy'], 1) if found else None,
                  element_macro_f1=sc['overall']['element_macro_f1'],
                  risk_accuracy_pct=round(100 * sc['overall']['risk_accuracy'], 1) if found else None,
                  risk_within_one_level_pct=round(100 * within_one, 1) if found else None, risk_macro_f1=sc['overall']['risk_macro_f1'],
                  element_confusion={'rows=true ' + '/'.join(ELEMENTS): conf_e.tolist()},
                  risk_confusion={'rows=true ' + '/'.join(RISKS): conf_r.tolist()},
                  frames_analysed=final.get('vision_ok'), vision_errors=final.get('vision_errors'), wide_frames=final.get('frames'),
                  close_ups=final.get('zooms'), alarms_cleared_by_close_up=final.get('cleared'))
    traces = json.loads((run / 'brain_traces.json').read_text())
    traces = traces.get('traces', traces) if isinstance(traces, dict) else traces
    lat = [t['latency'] for t in traces if t.get('latency')]
    toks = [(t.get('usage') or {}).get('completion_tokens') for t in traces if t.get('usage')]
    brain = dict(decisions=len(traces), by_model=sum(t.get('source') == 'model' for t in traces),
                 by_rules_fallback=sum(t.get('source') != 'model' for t in traces), calls=final.get('brain_calls'),
                 fallbacks=final.get('brain_fallbacks'),
                 mean_latency_s=round(float(np.mean(lat)), 1) if lat else None, max_latency_s=round(float(np.max(lat)), 1) if lat else None,
                 mean_generated_tokens=round(float(np.mean([x for x in toks if x])), 0) if toks else None,
                 decisions_with_dropped_items=sum(1 for t in traces if t.get('ignored')))
    out = dict(mission_seconds=mission_s, mapping=mapping, detection=detection, vision=vision, brain=brain)
    (run / 'analysis.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
