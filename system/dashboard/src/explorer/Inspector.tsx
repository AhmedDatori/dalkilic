import { useEffect, useMemo, useState } from 'react'
import { ArrowLeft, BrainCircuit, Cpu, FileJson, ListChecks, MessageSquareText, Percent } from 'lucide-react'
import './inspector.css'

type Alt = { t: string; p: number }
type Choice = { robot: string; chosen: string | null; token: string; p: number; alternatives: Alt[] }
type Trace = {
  id: number; t: number; source: 'model' | 'rules'; reason?: string; operator?: string | null
  input: unknown; system: string; reasoning?: string | null; output?: string | null; decision: Record<string, unknown>
  usage?: { prompt_tokens?: number; completion_tokens?: number } | null; latency?: number | null; error?: string | null
  applied: string[]; ignored: number; choices: Choice[]; finish?: string | null
}
type Card = {
  model: string; architecture: string; type: string; layers: number; hiddenSize: number; attentionHeads: number; keyValueHeads: number
  headDim?: number; feedForwardSize: number; vocabulary: number; contextLength: number; activation: string; normalisation: string
  positionEncoding: string; dtype: string; parametersEstimate?: number; licence: string
}
type Bench = { active?: boolean; scene?: string; credit?: string; licence?: string; source?: string; gaussians?: number; parts?: number; panels?: number
  panelsSeen?: number; panelsZoomed?: number; renderMs?: number; renders?: number }

const fmt = (n?: number) => n == null ? '–' : n >= 1e9 ? `${(n / 1e9).toFixed(2)} B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n.toLocaleString()
const clock = (t: number) => `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(Math.floor(t % 60)).padStart(2, '0')}`

export function Inspector() {
  const [card, setCard] = useState<Card | null>(null)
  const [provider, setProvider] = useState<{ provider?: string; model?: string } | null>(null)
  const [traces, setTraces] = useState<Trace[]>([])
  const [bench, setBench] = useState<Bench>({})
  const [pick, setPick] = useState<number | null>(null)
  useEffect(() => {
    let live = true
    const load = async () => {
      try {
        const r = await fetch('/api/brain/traces?limit=20').then(x => x.json())
        if (!live) return
        setCard(r.model); setProvider(r.provider); setTraces(r.traces || [])
        setBench(await fetch('/api/testbed').then(x => x.json()))
      } catch { /* station restarting */ }
    }
    load(); const id = setInterval(load, 3000)
    return () => { live = false; clearInterval(id) }
  }, [])
  const tr = useMemo(() => traces.find(x => x.id === pick) || traces[0], [traces, pick])
  return <div className="inspector">
    <header className="insp-head">
      <a href="/" className="insp-back"><ArrowLeft size={14} />Dashboard</a>
      <div><span className="overline">MISSION COORDINATOR</span><h1>Brain inspector</h1></div>
      <p>Every decision of the coordinator: what it read, what it thought, what it answered, how sure it was, and what our
        rules let through to the robots. Refreshes every 3 s.</p>
    </header>
    <section className="insp-flow" aria-label="How a decision is made">
      {['Robots observe (LiDAR map, camera findings)', 'Mission state → JSON (sectors, frontiers, unseen walls, findings)', `${card?.model || provider?.model || 'Language model'} reads it and reasons`, 'JSON decision: focus sector per robot, re-checks, status', 'Rules validate (unknown ids dropped)', 'Planner bias for 60 s (robots still drive themselves)']
        .map((s, i) => <div key={i} className="insp-step"><b>{i + 1}</b><span>{s}</span></div>)}
    </section>
    <div className="insp-grid">
      <aside className="insp-card insp-model">
        <h2><Cpu size={14} />Model</h2>
        {card ? <>
          <p className="insp-model-name">{card.model}</p>
          <dl>
            <div><dt>Architecture</dt><dd>{card.architecture} (decoder-only transformer)</dd></div>
            <div><dt>Parameters</dt><dd>{fmt(card.parametersEstimate)} (from config)</dd></div>
            <div><dt>Layers</dt><dd>{card.layers}</dd></div>
            <div><dt>Hidden size</dt><dd>{card.hiddenSize}</dd></div>
            <div><dt>Attention heads</dt><dd>{card.attentionHeads} query · {card.keyValueHeads} key/value (grouped-query)</dd></div>
            <div><dt>Feed-forward</dt><dd>{card.feedForwardSize} ({card.activation}, gated)</dd></div>
            <div><dt>Vocabulary</dt><dd>{fmt(card.vocabulary)} tokens</dd></div>
            <div><dt>Context</dt><dd>{fmt(card.contextLength)} tokens</dd></div>
            <div><dt>Positions</dt><dd>{card.positionEncoding}</dd></div>
            <div><dt>Weights</dt><dd>{card.dtype} · open weights · {card.licence}</dd></div>
            <div><dt>Runs on</dt><dd>{provider?.provider}</dd></div>
          </dl>
        </> : <p className="muted">{provider?.provider || 'Waiting for the base station…'}</p>}
        {bench.active && <div className="insp-bench">
          <span className="overline">TEST BENCH WORLD</span>
          <p><b>{bench.scene}</b></p>
          <p>{bench.parts ? `Designed floor plan, ${bench.parts} building parts` : `${fmt(bench.gaussians)} Gaussians`} · {bench.renderMs ?? '–'} ms per camera image · {bench.panels} crack photo panels ({bench.panelsSeen} seen, {bench.panelsZoomed} zoomed)</p>
          <p className="muted">{bench.credit} · {bench.licence}</p>
        </div>}
      </aside>
      <nav className="insp-card insp-list" aria-label="Decisions">
        <h2><ListChecks size={14} />Decisions</h2>
        {traces.length ? traces.map(x => <button key={x.id} className={x.id === tr?.id ? 'on' : ''} onClick={() => setPick(x.id)}>
          <time>{clock(x.t)}</time><span className={`src ${x.source}`}>{x.source === 'model' ? 'model' : 'rules'}</span>
          <span className="why">{x.operator ? `Operator: ${x.operator}` : x.reason}</span>
          <span className="eff">{x.applied.length ? x.applied.join(', ') : 'no change'}</span>
        </button>) : <p className="muted">The first decision arrives about 25 s after the mission starts.</p>}
      </nav>
      {tr && <main className="insp-detail">
        <div className="insp-card">
          <h2><Percent size={14} />Decision and confidence</h2>
          <p className="muted">{tr.source === 'model' ? `Answered in ${tr.latency ?? '–'} s · ${tr.usage?.prompt_tokens ?? '–'} input tokens · ${tr.usage?.completion_tokens ?? '–'} generated` : `Rule-based coordinator (${tr.error || 'model unavailable'})`}</p>
          {tr.choices?.length ? <div className="insp-choices">{tr.choices.map(c => <div key={c.robot} className="choice">
            <b>{c.robot} → sector {c.chosen ?? 'none'}</b>
            <div className="bars">{[{ t: c.token, p: c.p }, ...c.alternatives.filter(a => a.t !== c.token)].slice(0, 5).map((a, i) =>
              <div key={i} className={i === 0 ? 'bar chosen' : 'bar'}><span className="tok">{JSON.stringify(a.t)}</span><span className="track"><i style={{ width: `${Math.max(2, a.p * 100)}%` }} /></span><span className="pct">{(a.p * 100).toFixed(1)}%</span></div>)}</div>
          </div>)}<p className="muted small">Probability the model gave to the first token of each sector id it wrote, and the other tokens it considered at that position.</p></div> : null}
          <div className="insp-effect"><span className="overline">LET THROUGH BY THE RULES</span><p>{tr.applied.length ? tr.applied.join(' · ') : 'Nothing changed'}{tr.ignored ? ` · ${tr.ignored} item(s) rejected` : ''}</p></div>
          {typeof tr.decision?.headline === 'string' && tr.decision.headline && <p className="insp-headline">“{tr.decision.headline as string}”</p>}
        </div>
        <div className="insp-card">
          <h2><MessageSquareText size={14} />Reasoning</h2>
          {tr.reasoning ? <pre className="insp-pre reasoning">{tr.reasoning}</pre> : <p className="muted">No reasoning text for this decision.</p>}
        </div>
        <div className="insp-two">
          <div className="insp-card"><h2><FileJson size={14} />Input (mission state)</h2><pre className="insp-pre">{JSON.stringify(tr.input, null, 1)}</pre></div>
          <div className="insp-card"><h2><BrainCircuit size={14} />Output</h2><pre className="insp-pre">{tr.output || JSON.stringify(tr.decision, null, 1)}</pre>
            <details><summary>System instructions</summary><pre className="insp-pre">{tr.system}</pre></details></div>
        </div>
      </main>}
    </div>
  </div>
}
