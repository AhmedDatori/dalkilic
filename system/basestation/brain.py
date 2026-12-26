"""Mission coordinator: the 'AI brain' above the local planner.

Division of work
  * Local planner (exploration.py, every 0.1 s): picks each robot's next reachable frontier and drives it.
    It is fast and always on; the coordinator never replaces it.
  * Coordinator (this file, every ~25 s and on events): reads a compact *observed* mission picture (sectors of
    the map with mapped area, open frontiers, walls the camera has not inspected, findings) and decides
      - focus: which map sector each robot should favour (a soft score bonus in the planner, 60 s),
      - reinspect: uncertain findings to photograph again from another robot / angle (views are fused),
      - reply: an answer to the operator's typed instruction, with the same validated actions,
      - headline: one factual status line.
    The language model is DeepSeek V4.1 Flash through OpenRouter (llm.py). Its output is validated: unknown
    robots, sectors or findings are dropped and counted as ignored. Without a key, or when a call fails, a
    deterministic coordinator makes the same kind of decision so the mission never depends on the network.

No building list, floor plan, crack catalogue or completion percentage exists here: only what the robots observed.
"""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import llm

SECTOR = 8.0          # metres; sector ids are 'x,y' indices relative to the launch point
FOCUS_SECONDS = 60.0
FOCUS_WEIGHT = 16.0

SYSTEM = '''You coordinate three ground robots inspecting earthquake-damaged buildings for cracks.
You only know what the robots observed. The map is split into 8 m sectors around the launch point
(sector "i,j" covers x in [8i, 8i+8) and y in [8j, 8j+8) metres from launch; +x is east, +y is north; robots launch facing +x).
For each sector you get: mapped free area, open frontiers (reachable edges of unexplored space), walls seen by
LiDAR that the cameras have not inspected yet, inspected surface, findings and which robots are there.
Robots explore on their own with a local planner; you set priorities:
  focus      - per robot, a sector id it should favour for the next minute (or null for no preference).
               Spread robots over different sectors; prefer sectors with many open frontiers and uninspected
               walls that are reachable (near sectors the robot is in or next to). Low battery: focus near launch.
  reinspect  - ids of findings worth a second close-up from another angle (low confidence, or High level with
               only one view). At most 2.
  actions    - only when the operator asked for it: [{"robot":"R1","do":"home"|"pause"|"resume"}].
  reply      - a short answer to the operator if an instruction is given, else "".
  headline   - one short factual status line (what is covered, what was found, what is next).
Never invent sectors, robots, findings, places, percentages or safety decisions. Unknown is not Low.
Think briefly (a few short steps), then return JSON only:
{"focus":{"R1":"2,0","R2":null,"R3":"1,-1"},"reinspect":[],"actions":[],"reply":"","headline":""}'''


def sector_of(point, home):
    return f'{math.floor((point[0] - home[0]) / SECTOR)},{math.floor((point[1] - home[1]) / SECTOR)}'


def sector_centre(sid, home):
    i, j = (int(v) for v in sid.split(','))
    return home[0] + (i + .5) * SECTOR, home[1] + (j + .5) * SECTOR


class Brain:
    def __init__(self, station):
        self.st = station
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='brain')
        self.busy = False
        self.last = -100
        self.calls = 0
        self.fallbacks = 0
        self.applied = 0
        self.ignored = 0
        self.focus = {}            # robot -> dict(sector, centre, until, source)
        self.reinspect = []        # finding ids waiting for a second close-up
        self.log = []              # recent decisions for the dashboard
        self.messages = []         # operator conversation
        self.latency = None
        self.source = None
        self.traces = []           # full decision records (test bench Brain inspector)
        self.seq = 0

    # ------------------------------------------------------------------ observed mission picture
    def sectors(self):
        st, world = self.st, self.st.world
        home = world.home
        if home is None:
            return {}
        out = {}

        def cell(point):
            sid = sector_of(point, home)
            if sid not in out:
                out[sid] = dict(id=sid, mappedM2=0.0, frontiers=0, uninspectedWalls=0, inspectedM2=0.0, findings={}, robots=[])
            return out[sid]
        res = .2
        for grid in world.maps.values():
            for (c, r), v in grid.items():
                p = ((c + .5) * res, (r + .5) * res)
                s = cell(p)
                if v <= 0:
                    s['mappedM2'] += res * res
                elif world.coverage is not None and not world.coverage.wall_seen(*p):
                    s['uninspectedWalls'] += 1
        for key in world.frontier_nodes():
            cell(world.nodes[key])['frontiers'] += 1
        if world.coverage is not None:
            for (ix, iy, _iz), kind in world.coverage.voxels.items():
                if kind != 'floor':
                    cell(((ix + .5) * .4, (iy + .5) * .4))['inspectedM2'] += .16
        for f in st.findings:
            s = cell((f['x'], f['y']))
            s['findings'][f['damageRiskLevel']] = s['findings'].get(f['damageRiskLevel'], 0) + 1
        for r in st.robots.values():
            if r.last_seen is not None:
                cell((r.x, r.y))['robots'].append(r.id)
        for s in out.values():
            s['mappedM2'] = round(s['mappedM2'], 1)
            s['inspectedM2'] = round(s['inspectedM2'], 1)
            s['uninspectedWalls'] = round(s['uninspectedWalls'] * .2, 1)      # metres of wall line
        return out

    def state_json(self, operator=None):
        st = self.st
        sectors = sorted(self.sectors().values(), key=lambda s: -(s['frontiers'] + s['uninspectedWalls'] + s['mappedM2'] / 20))[:30]
        findings = [dict(id=f['id'], sector=sector_of((f['x'], f['y']), st.world.home) if st.world.home else None,
                         element=f['structuralElement'], material=f.get('materialType'), level=f['damageRiskLevel'], confidence=f['conf'],
                         elementConfidence=f.get('elementConfidence'), levelConfidence=f.get('riskConfidence'),
                         views=f.get('views', 1), review=f['review']) for f in st.findings[:25]]
        robots = [dict(id=r.id, state=r.state, sector=sector_of((r.x, r.y), st.world.home) if st.world.home else None,
                       battery=r.battery.public().get('percent'), task=r.task,
                       focus=(self.focus.get(r.id) or {}).get('sector')) for r in st.robots.values()]
        out = dict(missionTimeS=round(st.t), robots=robots, sectors=sectors, findings=findings,
                   inspection=st.coverage.public(), extentKnown=False)
        if operator:
            out['operatorInstruction'] = operator
        return out

    # ------------------------------------------------------------------ scheduling
    def due(self):
        return not self.busy and self.st.t - self.last > 25

    def request(self, reason='periodic', operator=None):
        if self.busy or self.st.world.home is None:
            return False
        self.last = self.st.t
        self.busy = True
        state = self.state_json(operator)
        self.pool.submit(self._run, state, reason, operator)
        return True

    def _run(self, state, reason, operator):
        try:
            if not llm.configuration()['configured']:
                raise RuntimeError('no OpenRouter key: deterministic coordinator')
            messages = [{'role': 'system', 'content': SYSTEM}]
            for m in self.messages[-6:]:
                messages.append(m)
            messages.append({'role': 'user', 'content': json.dumps(state, separators=(',', ':'))})
            trace = None
            if llm.LOCAL_BASE:
                r = llm.chat_traced(messages, timeout=120, think_budget=1200)
                if not (r['text'] or '').strip():
                    raise ValueError(f"no answer after the reasoning (finish: {r.get('finish')}, {(r.get('usage') or {}).get('completion_tokens')} tokens)")
                text, latency, model = r['text'], r['latency'], r['model']
                trace = dict(messages=messages, reasoning=r['reasoning'], output=text, usage=r.get('usage'),
                             tokens=r['tokens'], finish=r.get('finish'))
            else:
                text, latency, model = llm.chat(messages, max_tokens=900, timeout=30, json_mode=True)
            result = llm.parse_json(text)
            if not isinstance(result, dict):
                raise ValueError('coordinator reply is not an object')
            self.calls += 1
            self.st.post_async('brain', dict(ok=True, res=result, latency=latency, model=model, reason=reason, operator=operator, state=state,
                                             trace=trace))
        except Exception as error:      # noqa - fall back, never stall the mission
            self.fallbacks += 1
            self.st.post_async('brain', dict(ok=False, error=str(error)[:160], res=self.deterministic(state), reason=reason,
                                             operator=operator, state=state))
        finally:
            self.busy = False

    @staticmethod
    def deterministic(state):
        """Same decision without the language model: spread robots over the most valuable reachable sectors."""
        sectors = {s['id']: s for s in state['sectors']}

        def value(s):
            return s['frontiers'] * 1.0 + s['uninspectedWalls'] * 1.5
        focus, taken = {}, set()
        for robot in sorted(state['robots'], key=lambda r: r['id']):
            if robot['state'] not in ('exploring',) or not robot['sector']:
                focus[robot['id']] = None
                continue
            i, j = (int(v) for v in robot['sector'].split(','))
            best, best_score = None, 0.0
            for sid, s in sectors.items():
                if sid in taken:
                    continue
                a, b = (int(v) for v in sid.split(','))
                hops = max(abs(a - i), abs(b - j))
                if hops > 2:
                    continue
                score = value(s) / (1 + hops) - 3 * len([r for r in s['robots'] if r != robot['id']])
                if score > best_score:
                    best, best_score = sid, score
            focus[robot['id']] = best
            if best:
                taken.add(best)
        reinspect = [f['id'] for f in state['findings'] if f['review'] == 'pending' and f['views'] < 2
                     and ((f.get('elementConfidence') or 1) < .55 or (f.get('levelConfidence') or 1) < .5 or f['level'] == 'high')][:2]
        found = len(state['findings'])
        headline = (f"{state['inspection']['area']['wall']} m² of wall and {state['inspection']['area']['ceiling']} m² of ceiling "
                    f"camera-inspected; {found} finding{'s' if found != 1 else ''} so far.")
        return dict(focus=focus, reinspect=reinspect, actions=[], reply='', headline=headline)

    # ------------------------------------------------------------------ applying a decision (station thread)
    def apply(self, payload):
        st = self.st
        res = payload.get('res') or {}
        home = st.world.home
        known = {s['id'] for s in payload['state']['sectors']}
        source = 'model' if payload['ok'] else 'rules'
        applied = ignored = 0
        notes = []
        focus = res.get('focus') if isinstance(res.get('focus'), dict) else {}
        for rid, sid in focus.items():
            if rid not in st.robots:
                ignored += 1
                continue
            if sid in (None, '', 'null'):
                self.focus.pop(rid, None)
                continue
            if not isinstance(sid, str) or sid not in known or home is None:
                ignored += 1
                continue
            centre = sector_centre(sid, home)
            self.focus[rid] = dict(sector=sid, centre=centre, until=st.t + FOCUS_SECONDS, source=source)
            applied += 1
            notes.append(f'{rid}→{sid}')
        ids = {f['id'] for f in st.findings}
        for fid in (res.get('reinspect') or [])[:2]:
            if isinstance(fid, str) and fid in ids and fid not in self.reinspect:
                self.reinspect.append(fid)
                applied += 1
                notes.append(f're-check {fid}')
            else:
                ignored += 1
        for action in (res.get('actions') or [])[:3] if payload.get('operator') else ():
            # A stopped robot is released only by the operator's own Resume control, never by the model.
            if (isinstance(action, dict) and action.get('robot') in st.robots and action.get('do') in ('home', 'pause', 'resume')
                    and not (action['do'] == 'resume' and st.robots[action['robot']].state == 'stopped')):
                st.command(action['robot'], action['do'])
                applied += 1
                notes.append(f"{action['robot']} {action['do']}")
            else:
                ignored += 1
        self.applied += applied
        self.ignored += ignored
        headline = res.get('headline')
        if isinstance(headline, str) and headline.strip():
            st.summary = headline.strip()[:250]
        reply = res.get('reply') if isinstance(res.get('reply'), str) else ''
        if payload.get('operator'):
            text = reply.strip()[:600] or ('Done: ' + ', '.join(notes) if notes else 'No change was needed.')
            if not payload['ok']:
                text = '(language model unavailable, rule-based coordinator) ' + text
            self.messages.append({'role': 'user', 'content': 'Operator: ' + payload['operator'][:400]})
            self.messages.append({'role': 'assistant', 'content': json.dumps(dict(reply=text, applied=notes))})
            self.messages = self.messages[-12:]
            st.post('coordinator', text)
        self.latency = round(payload.get('latency') or 0, 2) if payload['ok'] else None
        self.source = source
        self.log.insert(0, dict(t=round(st.t, 1), source=source, reason=payload.get('reason'), applied=notes, ignored=ignored,
                                error=payload.get('error'), latency=self.latency))
        del self.log[12:]
        # Full decision record for the Brain inspector: input, reasoning, output, validation, effect.
        tr = payload.get('trace') or {}
        self.seq += 1
        self.traces.insert(0, dict(id=self.seq, t=round(st.t, 1), source=source, reason=payload.get('reason'), operator=payload.get('operator'),
                                   input=payload['state'], system=SYSTEM, history=[m for m in (tr.get('messages') or [])[1:-1]],
                                   reasoning=tr.get('reasoning'), output=tr.get('output'), decision=res, usage=tr.get('usage'),
                                   finish=tr.get('finish'), latency=self.latency, error=payload.get('error'),
                                   applied=notes, ignored=ignored, choices=self.choice_probabilities(tr.get('tokens'), res)))
        del self.traces[20:]

    @staticmethod
    def choice_probabilities(tokens, res):
        """For each robot's focus sector in the JSON answer: the probability the model gave the first token of the sector id,
        and the other tokens it considered at that position. Read straight from the model's output distribution."""
        if not tokens or not isinstance(res.get('focus'), dict):
            return []
        text, starts = '', []
        for tok in tokens:
            starts.append(len(text)); text += tok['t']
        out = []
        for rid in res['focus']:
            key = f'"{rid}"'
            i = text.find(key)
            if i < 0:
                continue
            j = i + len(key)
            while j < len(text) and text[j] in ' :':
                j += 1
            if j < len(text) and text[j] == '"':
                j += 1
            end = text.find('"', j)
            span = [n for n, s0 in enumerate(starts) if s0 < (end if end > j else j + 1) and s0 + len(tokens[n]['t']) > j]
            if not span:
                continue
            k = min(span, key=lambda n: tokens[n]['p'])           # the least certain token of the sector id
            tok = tokens[k]
            out.append(dict(robot=rid, chosen=res['focus'][rid], token=tok['t'], p=tok['p'], alternatives=tok['alt']))
        return out

    # ------------------------------------------------------------------ mission report
    REPORT = ('''Write a short mission report for the inspection team in plain English (B1 level), Markdown,
under 250 words: 1) what area was explored and camera-inspected, 2) findings grouped by visual level with
element and finding id, 3) which findings need a person to look first (High, low-confidence, single-view),
4) what was not covered. Use only the JSON data. Say these are model observations awaiting team review,
not structural safety decisions. Do not invent anything.''')

    def request_report(self):
        if self.busy:
            return False
        self.busy = True
        state = self.state_json()
        state['findings'] = [dict(f, robot=None) for f in state['findings']]

        def run():
            try:
                if not llm.configuration()['configured']:
                    raise RuntimeError('no OpenRouter key')
                text, latency, _ = llm.chat([{'role': 'system', 'content': self.REPORT},
                                             {'role': 'user', 'content': json.dumps(state, separators=(',', ':'))}],
                                            max_tokens=900, timeout=40, json_mode=False)
                self.st.post_async('report', dict(ok=True, text=text.strip()[:6000], latency=latency))
            except Exception as error:      # noqa
                lines = ['# Mission report (rule-based)', '',
                         f"Camera-inspected: {state['inspection']['area']['wall']} m² wall, {state['inspection']['area']['ceiling']} m² ceiling.",
                         f"Findings: {len(state['findings'])} (model observations awaiting team review).", '']
                for level in ('high', 'medium', 'low'):
                    items = [f for f in state['findings'] if f['level'] == level]
                    if items:
                        lines.append(f"**{level.title()}**: " + ', '.join(f"{f['id']} ({f['element']}, {f['views']} view{'s' if f['views'] > 1 else ''})" for f in items))
                self.st.post_async('report', dict(ok=False, text='\n'.join(lines), error=str(error)[:120]))
            finally:
                self.busy = False
        self.pool.submit(run)
        return True

    def bias_for(self, rid):
        f = self.focus.get(rid)
        if not f or self.st.t > f['until']:
            self.focus.pop(rid, None)
            return None
        return (f['centre'][0], f['centre'][1], FOCUS_WEIGHT)

    def public(self):
        return dict(provider=llm.configuration()['provider'], model=llm.MODEL, traces=len(self.traces), configured=llm.configuration()['configured'], busy=self.busy,
                    calls=self.calls, fallbacks=self.fallbacks, applied=self.applied, ignored=self.ignored,
                    latency=self.latency, source=self.source,
                    focus={rid: dict(sector=f['sector'], centre=[round(v, 1) for v in f['centre']], remaining=round(f['until'] - self.st.t),
                                     source=f['source']) for rid, f in self.focus.items() if f['until'] > self.st.t},
                    reinspect=list(self.reinspect), log=self.log[:8], conversation=[
                        m['content'] if m['role'] == 'user' else json.loads(m['content']).get('reply', '') for m in self.messages[-8:]])
