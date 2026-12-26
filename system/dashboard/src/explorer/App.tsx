import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowDownToLine, ArrowLeft, Check, ChevronDown, Crosshair, Expand, Map as MapIcon, MoreHorizontal, Pause, Play, Plus, Minus, X, Camera, Columns2, Radio, Navigation, Square, ScanLine, Activity, Gauge, Route, LocateFixed, Maximize2, Flag, Settings2, Battery, Flame, Info, BrainCircuit, Send, FileText, Cpu, Eye } from 'lucide-react'
import { ATTRIBUTE_TITLES, TAXONOMY, assessment, UNKNOWN_ASSESSMENT } from '../sim/taxonomy'
import type { Finding } from '../sim/types'
import { colors, empty, title, time } from './client'
import type { Snapshot, Layer, Robot } from './client'
import { playStream } from './stream'
import type { StreamState, StreamStats } from './stream'
import { damageHeatmap, findingOnLayer, groupEvidence, placeRobots, projectedCells, riskColors } from './mapModel'

function useStation() {
  const [state, setState] = useState<Snapshot>(empty)
  const [connected, setConnected] = useState(false)
  const [notice, setNotice] = useState('')
  const sock = useRef<WebSocket | null>(null)
  useEffect(() => {
    let disposed = false, timer: ReturnType<typeof setTimeout>
    function connect() {
      const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`)
      sock.current = ws
      ws.onopen = () => setConnected(true)
      ws.onmessage = (event) => {
        const m = JSON.parse(event.data)
        if (m.type === 'snapshot') setState(m)
        if (m.type === 'telemetry') setState(previous => ({...previous,...m}))
        if (m.type === 'ack') setNotice(m.text)
      }
      ws.onclose = () => { setConnected(false); if (!disposed) timer = setTimeout(connect, 1500) }
    }
    connect()
    return () => { disposed = true; clearTimeout(timer); sock.current?.close() }
  }, [])
  const send=useCallback((m:object)=>{if(sock.current?.readyState===1)sock.current.send(JSON.stringify(m))},[])
  return { state, connected, send, notice, setNotice }
}

export function App() {
  const {state:s,connected,send,notice,setNotice}=useStation()
  const [tab,setTab]=useState<'findings'|'brain'|'activity'|'system'>('findings')
  const [finding,setFinding]=useState<any|null>(null)
  const [selected,setSelected]=useState('R1')
  const [view,setView]=useState<'split'|'camera'|'map'>('split')
  const [quality,setQuality]=useState('webrtc')
  const [level,setLevel]=useState('all')
  const [heatmap,setHeatmap]=useState(false)
  const [filter,setFilter]=useState('pending')
  const [example,setExample]=useState<any|null>(null)
  const [waypoint,setWaypoint]=useState(false)
  const [controlsOpen,setControlsOpen]=useState(false)
  const paused=s.robots.length>0&&s.robots.every(r=>['paused','stopped','standby'].includes(r.state))
  const active=s.robots.find(r=>r.id===selected)
  const current=finding?s.findings.find(f=>f.id===finding.id)||finding:example
  const layers=level==='all'?s.map.layers:s.map.layers.filter(l=>l.id===level)
  const pending=s.findings.filter(f=>f.review==='pending').length
  const list=s.findings.filter(f=>filter==='all'||f.review===filter)
  const distance=s.robots.reduce((n,r)=>n+(r.distance||0),0)
  const command=(cmd:string)=>send({type:'cmd',robot:selected,cmd})
  const download=()=>{
    const report={...s,generated:new Date().toISOString(),label_schema:TAXONOMY}
    const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}))
    const a=document.createElement('a');a.href=url;a.download=`exploration-${s.session.slice(0,8)}.json`;a.click();URL.revokeObjectURL(url)
  }
  const loadExample=async()=>{
    document.querySelector<HTMLDetailsElement>('.more')?.removeAttribute('open')
    try{const m=await fetch('/data/manifest.json').then(r=>r.json());const image=m.cracks?.[0]
      if(!image){setNotice('No example photos available.');return}
      setExample({id:'example',kind:'visual',...UNKNOWN_ASSESSMENT,labelSource:'example',review:'pending',image:`/data/${image.image}`,scene:'Example photo',conf:null,credit:image.author||image.source||'Dataset example',license:image.license,url:image.url})
    }catch{setNotice('The example photo could not be loaded.')}
  }
  useEffect(()=>{if(!notice)return;const timer=setTimeout(()=>setNotice(''),7000);return()=>clearTimeout(timer)},[notice])
  useEffect(()=>{const handle=(e:KeyboardEvent)=>{if(e.key==='Escape'){setFinding(null);setExample(null);setWaypoint(false)}};window.addEventListener('keydown',handle);return()=>window.removeEventListener('keydown',handle)},[])
  return <main className="workspace">
    <header className="mission-bar">
      <a className="identity" href="#"><span className="mark"><Navigation size={21}/></span><span>DALKILIÇ<small>MISSION CONTROL</small></span></a>
      <span className={`status ${connected&&s.connected?'online':''}`}><i/>{!connected?'Reconnecting':s.demo?'Sensor demo':s.connected?'Simulation connected':'Waiting for simulation'}</span>
      <div className="mission-actions"><span className="elapsed"><small>SESSION TIME</small>{time(s.t)}</span>
        {!s.started?<button className="primary" disabled={!connected||!s.connected} onClick={()=>send({type:'start'})}><Play size={15}/>Start mission</button>:<button className="primary" disabled={!connected} onClick={()=>send({type:'all',cmd:paused?'resume':'pause'})}>{paused?<Play size={15}/>:<Pause size={15}/>} {paused?'Resume all':'Pause all'}</button>}
        <button className="stop-all" disabled={!connected} onClick={()=>send({type:'all',cmd:'stop'})}><Square size={13}/>Stop all</button>
        <details className="more"><summary aria-label="More mission actions"><MoreHorizontal size={20}/></summary><div className="menu"><button onClick={()=>send({type:'all',cmd:'home'})}><ArrowLeft size={15}/>Return fleet to start</button><button onClick={download}><ArrowDownToLine size={15}/>Export mission</button><button onClick={loadExample}>Review example photo</button></div></details>
      </div>
    </header>
    <section className="metrics-bar" aria-label="Mission telemetry">
      <Metric icon={<MapIcon size={17}/>} label="OBSERVED AREA" value={`${Math.round(s.map.mappedArea).toLocaleString()}`} unit="m²" detail="Extent unknown"/>
      <Metric icon={<Radio size={17}/>} label="FLEET ONLINE" value={`${s.robots.filter(r=>r.online).length} / ${s.robots.length||3}`} detail={s.started?paused?'Mission paused':'Mission running':'Ready when connected'}/>
      <Metric icon={<Route size={17}/>} label="DISTANCE TRAVELLED" value={distance.toFixed(1)} unit="m" detail="Combined robot odometry"/>
      <Metric icon={<Eye size={17}/>} label="CAMERA-INSPECTED" value={`${Math.round((s.inspection?.area.wall||0)+(s.inspection?.area.ceiling||0)).toLocaleString()}`} unit="m²" detail={`${s.inspection?.zooms||0} close-ups · ${s.inspection?.cleared||0} alarms cleared`}/>
      <Metric icon={<Activity size={17}/>} label="SIMULATION" value={s.connected&&!s.demo?`${s.stats?.simFps||0}`:'—'} unit="fps" detail={s.resources?.gpuMemUsedGb!=null?`GPU ${s.resources.gpuMemUsedGb.toFixed(1)}/${s.resources.gpuMemTotalGb?.toFixed(0)} GB · RAM ${s.resources.ramUsedGb}/${s.resources.ramTotalGb} GB`:`${s.stats?.vision_calls||0} image analyses`}/>
    </section>
    <div className="operations-grid">
      <aside className="fleet-panel"><div className="section-heading"><span>ROBOT FLEET</span><span>{s.robots.filter(r=>r.online).length} online</span></div>
        <div className="fleet-list">{s.robots.map(r=><button key={r.id} className={`fleet-card ${r.id===selected?'selected':''}`} onClick={()=>setSelected(r.id)} style={{'--robot':colors[r.id]} as React.CSSProperties}>
          <div className="fleet-card-top"><span className="robot-avatar">{r.id}</span><b>Robot {r.id.slice(1)}</b><i className={r.online?'robot-online':''}/></div>
          <div className="fleet-state"><span className={`state-pill ${r.state}`}>{r.state}</span><span>{r.v.toFixed(2)} m/s</span></div><p>{r.task}</p>
          <div className="robot-battery" title="Simulated 240 Wh battery; not hardware telemetry"><Battery size={13}/><div><i style={{width:`${r.battery?.percent??100}%`}}/></div><b>{Math.round(r.battery?.percent??100)}%</b><small>SIM</small></div>
          <div className="fleet-mini"><span><Route size={12}/>{r.distance.toFixed(1)} m</span><span><Camera size={12}/>{r.findings} findings</span></div>
          {(s.brain?.focus?.[r.id]||s.inspection?.looks?.[r.id])&&<div className="fleet-brain">{s.brain?.focus?.[r.id]&&<span title="Coordinator focus sector (soft priority)"><BrainCircuit size={11}/>sector {s.brain.focus[r.id].sector}</span>}{s.inspection?.looks?.[r.id]&&<span title="Pan-tilt camera: last look relative to heading"><Eye size={11}/>{(()=>{const l=s.inspection!.looks[r.id]!;return `${l.pan>0?'L':l.pan<0?'R':''}${Math.abs(Math.round(l.pan))}°${l.pitch>20?' ↑':''}`})()}</span>}</div>}
        </button>)}</div>
        <button className="mobile-controls-toggle secondary" aria-expanded={controlsOpen} onClick={()=>setControlsOpen(!controlsOpen)}><Settings2 size={14}/>{selected} controls<ChevronDown size={14}/></button>
        {active&&<section className={`robot-controls ${controlsOpen?'expanded':''}`}><div className="section-heading"><span>{selected} CONTROLS</span><Settings2 size={14}/></div>
          <div className="control-pair"><button disabled={!connected||!active.online||!s.started} className="secondary" onClick={()=>command(['paused','stopped','standby'].includes(active.state)?'resume':'pause')}>{['paused','stopped','standby'].includes(active.state)?<Play size={14}/>:<Pause size={14}/>} {['paused','stopped','standby'].includes(active.state)?'Resume':'Pause'}</button><button className="danger-subtle" disabled={!connected||!active.online} onClick={()=>command('stop')}><Square size={12}/>Stop</button></div>
          <button className="control-wide secondary" disabled={!connected||!s.started||!active.online||active.state==='stopped'} onClick={()=>command('home')}><ArrowLeft size={14}/>Return to launch</button>
          <label className="speed-label"><span>Travel speed limit</span><b>{active.speedLimit.toFixed(1)} m/s</b><input aria-label={`${selected} travel speed limit`} type="range" min="0.2" max="3" step="0.1" value={active.speedLimit} disabled={!connected} onChange={e=>send({type:'speed',robot:selected,value:Number(e.target.value)})}/></label>
          <div className="pose-grid"><span>X<b>{active.x.toFixed(1)} m</b></span><span>Y<b>{active.y.toFixed(1)} m</b></span><span>HEIGHT<b>{(active.z-(s.map.originZ||0)).toFixed(1)} m</b></span><span>HEADING<b>{Math.round((active.th*180/Math.PI%360+360)%360)%360}°</b></span></div>
        </section>}
        <div className="fleet-foot"><span className="small-dot"/>Sensor-led exploration<p>Only observed space enters the map.</p></div>
      </aside>
      <section className="visual-workspace">
        <div className="view-toolbar"><div><h1>Live operations</h1><span>{active?.task||'Waiting for robot telemetry'}</span></div><div className="segmented" aria-label="Workspace view">{([['split',Columns2,'Split'],['camera',Camera,'Camera'],['map',MapIcon,'Map']] as const).map(([id,Icon,label])=><button key={id} className={view===id?'active':''} onClick={()=>{setView(id);setWaypoint(false)}}><Icon size={14}/>{label}</button>)}</div></div>
        <div className={`visual-grid ${view}`}>
          {view!=='map'&&<LiveCamera robot={active} session={s.session} demo={s.demo} connected={connected&&s.connected} streamLive={!!s.stream?.live} viewport={s.stats?.viewport} vision={s.vision} quality={quality} onQuality={setQuality} onSelect={setSelected} send={send}/>}
          {view!=='camera'&&<section className={`map-panel ${waypoint?'targeting':''}`}><header className="panel-bar"><span><MapIcon size={14}/>Discovered map <small>{Math.round(s.map.mappedArea).toLocaleString()} m²</small></span><div><button className={heatmap?'heat-toggle active-tool':'heat-toggle'} aria-label="Toggle damage heatmap" aria-pressed={heatmap} onClick={()=>setHeatmap(!heatmap)}><Flame size={14}/><span>Heatmap</span></button><label className="map-height" title="Heights relative to launch, measured by sensors. Floors have not been identified."><span>Map height</span><select aria-label="Map height" value={level} onChange={e=>setLevel(e.target.value)}><option value="all">All heights</option>{s.map.layers.map(l=><option key={l.id} value={l.id}>{l.name}</option>)}</select></label><button className={waypoint?'active-tool':''} title="Send selected robot to an observed location" aria-label="Set robot destination" disabled={!s.started||!active?.online||active?.state==='stopped'} onClick={()=>setWaypoint(!waypoint)}><Flag size={15}/><span>Go to</span></button></div></header>
            <div className="map-surface"><button className="search-range-badge" title="Operator search radius; change it in System" onClick={()=>setTab('system')}>Search radius · {s.settings?.searchRadius||80} m</button><ObservedMap state={s} layers={layers} selected={selected} heatmap={heatmap} onEvidence={setFinding} onSelect={setSelected} waypoint={waypoint} onGoal={point=>{send({type:'goto',robot:selected,point});setWaypoint(false)}}/>
              {!s.map.layers.length&&<div className="map-empty"><Crosshair size={28}/><strong>Waiting for observations</strong><span>The map grows as robots discover the environment.</span></div>}
              {waypoint&&<div className="map-hint">Click an observed location for {selected} <button aria-label="Cancel destination" onClick={()=>setWaypoint(false)}><X size={13}/></button></div>}
              <div className="map-key">{heatmap?<><span><i style={{background:riskColors.low}}/>Low</span><span><i style={{background:riskColors.medium}}/>Medium</span><span><i style={{background:riskColors.high}}/>High</span><span>Evidence proximity · unassessed stays uncolored</span></>:<><span><i className="free"/>Observed</span><span><i className="wall"/>Obstacle</span><span><i className="unseen"/>Unseen</span><span><i className="inspected"/>Camera-inspected wall</span><span>Dots = damage location</span></>}</div>
            </div>
          </section>}
        </div>
        <div className="workspace-foot"><span><i/> Live telemetry · 4 updates/s</span><span>Map from local sensors · no known floor plan</span></div>
      </section>
      <aside className="sidebar"><nav className="sidebar-tabs"><button className={tab==='findings'?'active':''} onClick={()=>setTab('findings')}>Findings <span>{pending}</span></button><button className={tab==='brain'?'active':''} onClick={()=>setTab('brain')}>Brain</button><button className={tab==='activity'?'active':''} onClick={()=>setTab('activity')}>Activity</button><button className={tab==='system'?'active':''} onClick={()=>setTab('system')}>System</button></nav>
        {tab==='findings'?<><div className="sidebar-intro"><div><h2>Visual observations</h2><span>{s.findings.length} captured</span></div><div className="filter-row">{[['pending','To review'],['confirmed','Confirmed'],['all','All']].map(([id,text])=><button key={id} className={filter===id?'active':''} onClick={()=>setFilter(id)}>{text}</button>)}</div></div>
          <div className="finding-list">{list.length?list.map(f=><button key={f.id} className="finding-card" onClick={()=>setFinding(f)}><div className="finding-image">{f.image&&<img src={f.image} alt="Robot observation" loading="lazy"/>}<span className={`risk-badge ${f.damageRiskLevel}`}>{TAXONOMY.damageRiskLevel[f.damageRiskLevel as keyof typeof TAXONOMY.damageRiskLevel]}</span></div><div className="finding-content"><span className="finding-meta">{f.robot} · {time(f.t)}{f.views>1&&<span className="views-chip">{f.views} views</span>}<span>{Math.round(f.conf*100)}% conf.</span></span><h3>{title(f)}</h3><span className={`review-chip ${f.review}`}>{f.review==='confirmed'?'Confirmed':f.review==='rejected'?'Dismissed':'Review observation'} →</span></div></button>):<div className="empty-findings"><ScanLine size={27}/><h3>{filter==='pending'?'Review queue clear':'No observations here'}</h3><p>AI observations appear as the robots explore.</p></div>}</div>
        </>:tab==='brain'?<BrainPanel state={s} send={send} connected={connected}/>:tab==='activity'?<div className="activity-list"><h2>Mission timeline</h2>{s.summary&&<p className="summary-note">{s.summary}</p>}{s.activity.length?s.activity.slice(0,40).map(a=><div key={a.id}><time>{time(a.t)}</time><p>{a.text}</p></div>):<p>Updates appear when the mission starts.</p>}</div>:<div className="system-panel"><h2>AI & sensors</h2><a href="/scene-credits.html" target="_blank" rel="noreferrer">Scene credits</a><div className="system-card"><span className="overline">SEARCH AREA</span><b>{s.settings?.searchRadius||80} m radius from launch</b><p>Deployment limit. Building positions and layouts remain unknown.</p><label className="search-radius-label">Search radius<input aria-label="Search radius in metres" type="range" min="20" max="200" step="10" value={s.settings?.searchRadius||80} onChange={e=>send({type:'settings',searchRadius:Number(e.target.value)})}/></label><p>Planner prioritizes unexplored space beside sensed structures.</p></div><div className="system-card"><span className="overline">VISION PIPELINE</span><b>{s.demo?'Disabled in sensor demo':s.vision?.ready?'Team crack model · running locally':s.vision?.error?'Crack model failed to load':'Loading crack model'}</b><p>{s.vision?.ready?`${s.vision.model} on ${s.vision.device==='cuda'?'GPU':'CPU'}${s.vision.latency?` · ${Math.round(s.vision.latency*1000)} ms per frame`:''} · no image leaves this computer`:s.vision?.error||'Element and visual-level networks from the team dataset'}</p><dl><div><dt>Successful analyses</dt><dd>{s.stats?.vision_ok||0}</dd></div><div><dt>Failed analyses</dt><dd>{s.stats?.vision_errors||0}</dd></div><div><dt>In progress</dt><dd>{s.ai?.visionBusy||0}</dd></div></dl><label className="toggle-label"><span>Automatic image analysis</span><input type="checkbox" checked={s.settings?.autoInspect??true} disabled={s.demo||!connected} onChange={e=>send({type:'settings',autoInspect:e.target.checked})}/></label></div><div className="system-card"><span className="overline">PAN-TILT INSPECTION CAMERA</span><b>Wide look every {s.inspection?.interval??1} s per robot</b><p>The mast camera turns toward walls the robot has sensed but not yet photographed, while the robot keeps driving. A crack alarm in the wide view triggers a zoomed close-up framed like an inspection photo; only the close-up is classified.</p><dl><div><dt>Wide frames</dt><dd>{s.inspection?.frames||0}</dd></div><div><dt>Close-ups</dt><dd>{s.inspection?.zooms||0}</dd></div><div><dt>Alarms cleared by close-up</dt><dd>{s.inspection?.cleared||0}</dd></div></dl></div>
          <div className="system-card"><span className="overline">COMPUTER RESOURCES</span><b><Cpu size={13}/> {s.resources?.gpuUtil!=null?`GPU ${s.resources.gpuUtil}% busy`:'GPU not reported'}</b><dl><div><dt>GPU memory</dt><dd>{s.resources?.gpuMemUsedGb!=null?`${s.resources.gpuMemUsedGb.toFixed(2)} / ${s.resources.gpuMemTotalGb?.toFixed(1)} GB`:'—'}</dd></div><div><dt>System RAM</dt><dd>{s.resources?.ramUsedGb!=null?`${s.resources.ramUsedGb} / ${s.resources.ramTotalGb} GB`:'—'}</dd></div><div><dt>Base station process</dt><dd>{s.resources?.stationRssMb!=null?`${s.resources.stationRssMb} MB peak`:'—'}</dd></div></dl><p>Whole-machine figures, sampled every 5 s. Unreal, the crack model and the browser share one GPU.</p></div></div>}
        <footer className="sidebar-footer"><span className="small-dot"/>{s.demo?'Sensor demo · no AI calls':`${s.findings.filter(f=>f.review==='confirmed').length} confirmed · ${pending} awaiting review`}</footer>
      </aside>
    </div>
    <footer className="mission-footer"><span>UNKNOWN ENVIRONMENT EXPLORATION</span><span>SESSION {s.session.slice(0,8).toUpperCase()||'—'} <span className="middot">·</span>{s.demo?'LOCAL SENSOR DEMO':'SIMULATED WORLD'}</span></footer>
    {notice&&<button className="notice" onClick={()=>setNotice('')}>{notice}<X size={14}/></button>}
    {current&&<FindingDetail key={current.id} finding={current} onClose={()=>{setFinding(null);setExample(null)}} onReview={(review,note,labels)=>{if(current.labelSource==='example'){setExample({...current,...labels,review,note,labelSource:'example'});setNotice('Example reviewed locally. It is not part of the mission report.')}else{send({type:'review',id:current.id,review,note,labels});setFinding(null)}}}/>}
  </main>
}

function BrainPanel({state:s,send,connected}:{state:Snapshot;send:(m:object)=>void;connected:boolean}){
  const [text,setText]=useState('')
  const b=s.brain
  const submit=()=>{if(!text.trim())return;send({type:'brain',text});setText('')}
  return <div className="brain-panel">
    <a className="inspector-link" href="/?view=inspector" target="_blank" rel="noreferrer"><BrainCircuit size={14}/>Open the brain inspector: model, input, reasoning, decision</a>
    <div className="system-card"><span className="overline">MISSION COORDINATOR</span><b><BrainCircuit size={14}/> {b?.configured?b.model:'Rule-based coordinator'}</b>
      <p>The local planner drives every robot. The coordinator sets priorities every 25 s: a focus sector per robot (a soft pull, 60 s), second close-ups of uncertain findings, and your typed instructions.</p>
      <dl><div><dt>Decisions applied</dt><dd>{b?.applied||0}</dd></div><div><dt>Rejected by validation</dt><dd>{b?.ignored||0}</dd></div><div><dt>Model calls / rule fallbacks</dt><dd>{b?.calls||0} / {b?.fallbacks||0}</dd></div>{b?.latency!=null&&<div><dt>Last reply</dt><dd>{b.latency.toFixed(1)} s</dd></div>}</dl></div>
    {s.summary&&<p className="summary-note">{s.summary}</p>}
    <div className="brain-focus">{s.robots.map(r=>{const f=b?.focus?.[r.id];return <div key={r.id} style={{'--robot':colors[r.id]} as React.CSSProperties}><span className="robot-avatar">{r.id}</span><span>{f?<>Sector <b>{f.sector}</b> · {f.remaining}s · {f.source==='model'?'model':'rules'}</>:'No focus · free exploration'}</span></div>})}</div>
    <div className="brain-chat">{(b?.conversation||[]).slice(-6).map((m,i)=><p key={i} className={m.startsWith('Operator:')?'op':'ai'}>{m.replace(/^Operator: /,'')}</p>)}
      <div className="brain-input"><input aria-label="Instruction for the coordinator" placeholder={s.started?'e.g. R2 check the columns near the launch point':'Start the mission first'} value={text} disabled={!connected||!s.started} onChange={e=>setText(e.target.value)} onKeyDown={e=>{if(e.key==='Enter')submit()}}/><button aria-label="Send instruction" disabled={!connected||!s.started||!text.trim()} onClick={submit}><Send size={14}/></button></div></div>
    <div className="brain-log"><span className="overline">RECENT DECISIONS</span>{(b?.log||[]).map((d,i)=><div key={i}><time>{time(d.t)}</time><span>{d.source==='model'?'Model':'Rules'} · {d.applied.length?d.applied.join(', '):'no change'}{d.ignored?` · ${d.ignored} rejected`:''}</span></div>)}{!b?.log?.length&&<p>Decisions appear once the mission runs.</p>}</div>
    <div className="brain-report"><button className="secondary" disabled={!connected||!s.started||b?.busy} onClick={()=>send({type:'report'})}><FileText size={14}/>Write mission report</button>{s.report&&<><pre>{s.report.text}</pre><button className="text-button" onClick={()=>{const url=URL.createObjectURL(new Blob([s.report!.text],{type:'text/markdown'}));const a=document.createElement('a');a.href=url;a.download=`mission-report-${s.session.slice(0,8)}.md`;a.click();URL.revokeObjectURL(url)}}>Download report (.md)</button></>}</div>
  </div>
}

function Metric({icon,label,value,unit,detail}:{icon:React.ReactNode;label:string;value:string;unit?:string;detail:string}){return <div className="metric"><span className="metric-icon">{icon}</span><div><span className="metric-label">{label}</span><b>{value}<small>{unit}</small></b><span className="metric-detail">{detail}</span></div></div>}

const LiveCamera=memo(function LiveCamera({robot:r,session,demo,connected,streamLive,viewport,vision,quality,onQuality,onSelect,send}:{robot?:Robot;session:string;demo:boolean;connected:boolean;streamLive:boolean;viewport?:number[]|null;vision?:Snapshot['vision'];quality:string;onQuality:(q:string)=>void;onSelect:(id:string)=>void;send:(m:object)=>void}){
  const ref=useRef<HTMLElement>(null)
  const video=useRef<HTMLVideoElement>(null)
  const [visible,setVisible]=useState(!document.hidden)
  const [retry,setRetry]=useState(0)
  const [rtc,setRtc]=useState<StreamState>('connecting')
  const [stats,setStats]=useState<StreamStats|null>(null)
  useEffect(()=>{const change=()=>setVisible(!document.hidden);document.addEventListener('visibilitychange',change);return()=>document.removeEventListener('visibilitychange',change)},[])
  const online=connected&&!demo&&!!r?.online&&visible
  // WebRTC is the live path whenever Unreal is streaming; the capture stream stays as a fallback.
  const webrtc=quality==='webrtc'&&streamLive
  const mode=webrtc?'webrtc':quality==='webrtc'?'detail':quality
  useEffect(()=>{if(!online||!webrtc||!video.current)return;setRtc('connecting');setStats(null);return playStream(video.current,setRtc,setStats)},[online,webrtc,session])
  useEffect(()=>{if(r?.id&&connected)send({type:'camera',robot:r.id})},[r?.id,connected,send])
  const stale=webrtc?rtc!=='live':r?.frameAge==null||r.frameAge>3
  const fps=webrtc?stats?.fps||0:r?.cameraFps||0
  const size=webrtc?(stats?.width?`${viewport?.[0]||stats.width} × ${viewport?.[1]||stats.height}`:'—'):mode==='detail'?'1280 × 720':mode==='fast'?'480 × 270':'640 × 360'
  return <section className="live-camera" ref={ref}><header className="panel-bar"><span><Camera size={14}/>Robot vision <small>FORWARD CAMERA</small></span><div className="camera-switch">{['R1','R2','R3'].map(id=><button key={id} className={r?.id===id?'active':''} onClick={()=>onSelect(id)}>{id}</button>)}</div></header>
    <div className="video-stage">{online?webrtc?<video className="video-image rtc" style={viewport?.[1]?{aspectRatio:`${viewport[0]} / ${viewport[1]}`}:undefined} ref={video} autoPlay muted playsInline aria-label={`${r!.id} live forward camera`}/>:<img className="video-image" key={`${session}-${r!.id}-${mode}-${retry}`} src={`/stream/${r!.id}?quality=${mode}&session=${session}&retry=${retry}`} alt={`${r!.id} live forward camera`} onError={()=>setTimeout(()=>setRetry(v=>v+1),1500)}/>:<div className="video-empty"><Camera size={34}/><b>{demo?'Camera available in Unreal simulation':!connected?'Waiting for simulation connection':!visible?'Video suspended while hidden':'Waiting for robot camera'}</b><span>Live video follows the selected robot.</span></div>}
      <div className="video-hud-top"><span className={`live-badge ${online&&!stale?'fresh':''}`}><i/>{online&&!stale?'LIVE':online?'CONNECTING':'OFFLINE'}</span><span>{r?.id||'—'} / FRONT{webrtc?' · WEBRTC':''}</span></div>
      {online&&<div className="camera-reticle"><i/><i/><i/><i/></div>}
      <div className="video-hud-bottom"><span><Gauge size={13}/>{r?.v.toFixed(2)||'0.00'} m/s <span className="hud-divider"/> {fps} fps {webrtc?(stats?`· ${(stats.kbps/1000).toFixed(1)} Mbit/s${stats.decodeMs!=null?` · decode ${stats.decodeMs} ms`:''}`:'· negotiating'):stale?'· waiting for fresh frame':`· ${r?.frameAge?.toFixed(1)}s ago`}</span><span>{size}</span></div>
    </div>
    <footer className="camera-toolbar"><label>Stream <select aria-label="Camera stream quality" value={quality} onChange={e=>onQuality(e.target.value)}><option value="webrtc">{streamLive?'Live · WebRTC 60 fps':'Live · WebRTC (not offered by this world)'}</option><option value="fast">Capture · 480 × 270</option><option value="balanced">Capture · 640 × 360</option><option value="detail">Capture · 1280 × 720</option></select></label><div><button disabled={!online||!vision?.ready} title={vision?.ready?'Run the crack model on this view':'Crack model is loading'} onClick={()=>send({type:'inspect',robot:r?.id})}><ScanLine size={15}/>Analyze frame</button><button title="Fullscreen video" aria-label="Fullscreen video" onClick={()=>document.fullscreenElement?document.exitFullscreen():ref.current?.requestFullscreen()}><Maximize2 size={16}/></button></div></footer>
  </section>
})

function FindingDetail({finding:f,onClose,onReview}:{finding:any;onClose:()=>void;onReview:(r:string,n:string,l:object)=>void}) {
  const [labels,setLabels]=useState(assessment(f as Finding))
  const [editing,setEditing]=useState(false)
  const [note,setNote]=useState(f.note||'')
  const [details,setDetails]=useState(false)
  const [attention,setAttention]=useState(false)
  const [wide,setWide]=useState(false)
  const example=f.labelSource==='example'
  return <div className="dialog-backdrop" onMouseDown={e=>{if(e.target===e.currentTarget)onClose()}}><section role="dialog" aria-modal="true" aria-label="Review observation" className="observation-dialog">
    <header><div><span className="overline">{example?'Example photo':`${f.robot} · Observation`}</span><h2>Review together</h2></div><button aria-label="Close observation" onClick={onClose}><X size={21}/></button></header>
    <div className="observation-body"><figure><img src={wide&&f.context?f.context:attention&&f.attention?f.attention:f.image} alt={wide?'Wide view where the alarm was raised':attention?'Model attention over the observation':'Damage observation'}/>{(f.attention||f.context) && <figcaption>{f.context&&<button className="text-button" aria-pressed={wide} onClick={()=>{setWide(!wide);setAttention(false)}}>{wide?'Show close-up':'Show wide view'}</button>}{f.attention&&<button className="text-button" aria-pressed={attention} onClick={()=>{setAttention(!attention);setWide(false)}}>{attention?'Show photo':'Show model attention (Grad-CAM)'}</button>}</figcaption>}{example && <figcaption>Example image · not an AI prediction</figcaption>}{f.credit && <figcaption><details><summary>Photo source</summary>{f.credit}{f.license?` · ${f.license}`:''}{f.url && <> · <a href={f.url} target="_blank" rel="noreferrer">Source</a></>}</details></figcaption>}</figure>
      <div className="review-side"><h3>{example?'Add the photo labels':title(f)}</h3><div className="attribute-heading"><span>Labels</span><button className="text-button" onClick={()=>setEditing(!editing)}>{editing?'Done editing':'Edit'}</button></div>
      <dl>{(Object.keys(ATTRIBUTE_TITLES) as (keyof typeof labels)[]).map(key=><div key={key}><dt>{key==='damageRiskLevel'?'Visual damage':ATTRIBUTE_TITLES[key]}</dt><dd>{editing?<select aria-label={ATTRIBUTE_TITLES[key]} value={labels[key]} onChange={e=>setLabels({...labels,[key]:e.target.value})}>{Object.entries(TAXONOMY[key]).map(([value,text])=><option key={value} value={value}>{text}</option>)}</select>:<span>{example && f.review!=='confirmed' && labels[key]===UNKNOWN_ASSESSMENT[key]?'Not labeled':(TAXONOMY[key] as Record<string,string>)[labels[key]]}</span>}</dd></div>)}</dl>
      <textarea aria-label="Team note" placeholder="Team note (optional)" value={note} onChange={e=>setNote(e.target.value)}/>
      <div className="review-buttons"><button className="primary" onClick={()=>onReview('confirmed',note,labels)}><Check size={16}/>Confirm</button><button className="secondary" onClick={()=>onReview('rejected',note,labels)}><X size={16}/>Dismiss</button></div>
      <button className="text-button details-toggle" onClick={()=>setDetails(!details)}>Capture details <ChevronDown size={13}/></button>
      {details && <dl className="capture-details"><div><dt>Crack detected</dt><dd>{typeof f.conf==='number'?`${Math.round(f.conf*100)}%`:'Not classified'}</dd></div>{typeof f.elementConfidence==='number' && <div><dt>Element</dt><dd>{Math.round(f.elementConfidence*100)}%</dd></div>}{typeof f.riskConfidence==='number' && <div><dt>Visual level</dt><dd>{Math.round(f.riskConfidence*100)}%</dd></div>}{f.model && <div><dt>Model</dt><dd>{f.model}{typeof f.latency==='number'?` · ${Math.round(f.latency*1000)} ms`:''}</dd></div>}<div><dt>Image</dt><dd>{f.visibility||'Example'}</dd></div>{!example && <><div><dt>{f.positionType==='surface_point'?'Damage location':'Camera position'}</dt><dd>{f.x?.toFixed(1)}, {f.y?.toFixed(1)}{f.positionType==='surface_point'?`, ${f.z?.toFixed(1)}`:''} m</dd></div>{typeof f.cameraDistance==='number'&&<div><dt>Close-up distance</dt><dd>{f.cameraDistance.toFixed(1)} m</dd></div>}<div><dt>Close-up views</dt><dd>{f.views||1}{f.views>1?' (labels averaged)':''}</dd></div><div><dt>ID</dt><dd>{f.id}</dd></div></>}</dl>}
      </div></div></section></div>
}


const ObservedMap=memo(function ObservedMap({state:s,layers,selected,onSelect,waypoint,onGoal,heatmap,onEvidence}:{state:Snapshot;layers:Layer[];selected:string;onSelect:(r:string)=>void;waypoint:boolean;onGoal:(p:number[])=>void;heatmap:boolean;onEvidence:(f:any)=>void}){
  const ref=useRef<HTMLCanvasElement>(null)
  const [dimensions,setDimensions]=useState({w:1,h:1})
  const [view,setView]=useState({x:0,y:0,scale:10})
  const [autoFit,setAutoFit]=useState(true)
  const [group,setGroup]=useState<any[]|null>(null)
  const drag=useRef<{x:number;y:number;cx:number;cy:number;moved:boolean}|null>(null)
  const layerId=layers.length===1?layers[0].id:'all'
  const cells=useMemo(()=>projectedCells(layers),[s.map.revision,layerId])
  const evidenceVersion=s.findings.map(f=>`${f.id}:${f.review}:${f.damageRiskLevel}`).join('|')
  const heat=useMemo(()=>heatmap?damageHeatmap(layers,s.findings,s.map.resolution,s.map.originZ||0):[],[heatmap,s.map.revision,evidenceVersion,layerId])
  const findings=s.findings.filter(f=>f.review!=='rejected'&&findingOnLayer(f,layerId,s.map.originZ||0))
  const project=(x:number,y:number):[number,number]=>[(x-view.x)*view.scale+dimensions.w/2,dimensions.h/2-(y-view.y)*view.scale]
  const evidence=groupEvidence(findings,project)
  const robots=placeRobots(s.robots,project,dimensions.w,dimensions.h,evidence)
  const fit=()=>{
    let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity
    const include=(x:number,y:number)=>{xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y)}
    for(const p of cells)include(p[0]*s.map.resolution,p[1]*s.map.resolution)
    for(const r of s.robots)if(r.seen||r.online)include(r.x,r.y)
    if(!Number.isFinite(xmin))return
    setView({x:(xmin+xmax)/2,y:(ymin+ymax)/2,scale:Math.min(25,Math.max(.2,Math.min((dimensions.w-90)/Math.max(10,xmax-xmin),(dimensions.h-90)/Math.max(10,ymax-ymin))))})
  }
  useEffect(()=>{setAutoFit(true);setGroup(null)},[s.session,layerId])
  useEffect(()=>{if(autoFit&&cells.length&&dimensions.w>10)fit()},[autoFit,s.map.revision,layerId,dimensions.w,dimensions.h])
  useEffect(()=>{const canvas=ref.current;if(!canvas)return;const observer=new ResizeObserver(()=>{const rect=canvas.getBoundingClientRect();setDimensions({w:rect.width,h:rect.height})});observer.observe(canvas);return()=>observer.disconnect()},[])
  const base=useMemo(()=>{
    const canvas=document.createElement('canvas'),dpr=Math.min(devicePixelRatio||1,2);canvas.width=dimensions.w*dpr;canvas.height=dimensions.h*dpr
    const c=canvas.getContext('2d')!;c.scale(dpr,dpr);c.fillStyle='#dfe7e5';c.fillRect(0,0,dimensions.w,dimensions.h);c.fillStyle='#bdcbc6'
    for(let x=12;x<dimensions.w;x+=24)for(let y=12;y<dimensions.h;y+=24)c.fillRect(x,y,1,1)
    const size=s.map.resolution*view.scale
    for(const [x,y,wall]of cells){const [px,py]=project(x*s.map.resolution,(y+1)*s.map.resolution);if(px<-size||px>dimensions.w||py<-size||py>dimensions.h)continue;c.fillStyle=wall?'#425957':'#f7fbf9';c.fillRect(px,py,size+.5,size+.5)}
    if(!heat.length&&s.map.inspected?.length){const cell=s.map.inspectedCell||.4,sz=cell*view.scale;c.fillStyle='#2fb59a';c.globalAlpha=.55
      for(const [bx,by] of s.map.inspected){const [px,py]=project(bx*cell,(by+1)*cell);if(px<-sz||px>dimensions.w||py<-sz||py>dimensions.h)continue;c.fillRect(px,py,sz+.5,sz+.5)}c.globalAlpha=1}
    for(const cell of heat){const [x,y]=project(cell.x*s.map.resolution,(cell.y+1)*s.map.resolution);c.globalAlpha=.3+.4*cell.strength;c.fillStyle=riskColors[cell.risk];c.fillRect(x,y,size+.5,size+.5)}c.globalAlpha=1
    const mission=s.map.mission
    if(mission?.center){const [x,y]=project(mission.center[0],mission.center[1]);c.strokeStyle='#597f8f99';c.lineWidth=1;c.setLineDash([7,5]);c.beginPath();c.arc(x,y,mission.radius*view.scale,0,Math.PI*2);c.stroke();c.setLineDash([]);c.fillStyle='#31594f';c.fillRect(x-3,y-3,6,6)}
    return canvas
  },[s.map.revision,layerId,view,dimensions,heat,s.map.inspected?.length])
  useEffect(()=>{
    const canvas=ref.current;if(!canvas)return
    const dpr=Math.min(devicePixelRatio||1,2);if(canvas.width!==base.width||canvas.height!==base.height){canvas.width=base.width;canvas.height=base.height}
    const c=canvas.getContext('2d')!;c.setTransform(1,0,0,1,0,0);c.drawImage(base,0,0);c.scale(dpr,dpr)
    for(const [rid,f] of Object.entries(s.brain?.focus||{})){const half=4,[x0,y0]=project(f.centre[0]-half,f.centre[1]+half);c.strokeStyle=colors[rid]+'aa';c.lineWidth=1.2;c.setLineDash([3,4]);c.strokeRect(x0,y0,8*view.scale,8*view.scale);c.setLineDash([]);c.fillStyle=colors[rid];c.font='10px sans-serif';c.fillText(`${rid} focus`,x0+4,y0+12)}
    for(const {robot:r,x,y,actualX,actualY}of robots){
      c.strokeStyle=r.online?colors[r.id]+'99':'#82928a';c.lineWidth=1.5;c.setLineDash([4,4]);c.beginPath();c.moveTo(actualX,actualY);for(const p of r.path){const [px,py]=project(p[0],p[1]);c.lineTo(px,py)}c.stroke()
      if(Math.hypot(x-actualX,y-actualY)>4){c.beginPath();c.moveTo(actualX,actualY);c.lineTo(x,y);c.stroke()}c.setLineDash([])
    }
  },[base,s.robots,s.brain?.focus])
  return <><canvas className="discovered-canvas" style={{cursor:waypoint?'crosshair':'grab'}} aria-label="Sensor-discovered map; unseen geometry is hidden" ref={ref}
    onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);drag.current={x:e.clientX,y:e.clientY,cx:view.x,cy:view.y,moved:false};setGroup(null)}}
    onPointerMove={e=>{if(!drag.current)return;if(Math.hypot(e.clientX-drag.current.x,e.clientY-drag.current.y)>4)drag.current.moved=true;if(drag.current.moved){setAutoFit(false);setView({...view,x:drag.current.cx-(e.clientX-drag.current.x)/view.scale,y:drag.current.cy+(e.clientY-drag.current.y)/view.scale})}}}
    onPointerUp={e=>{if(drag.current&&!drag.current.moved&&waypoint){const rect=e.currentTarget.getBoundingClientRect();const x=view.x+(e.clientX-rect.left-dimensions.w/2)/view.scale,y=view.y-(e.clientY-rect.top-dimensions.h/2)/view.scale;const robot=s.robots.find(r=>r.id===selected);onGoal([x,y,layers.length===1?(s.map.originZ||0)+layers[0].height:robot?.z||0])}drag.current=null}}
    onPointerCancel={()=>{drag.current=null}}
    onWheel={e=>{setAutoFit(false);setView({...view,scale:Math.max(.2,Math.min(60,view.scale*(e.deltaY<0?1.15:.87)))})}}/>
    <div className="map-markers">{evidence.filter(g=>g.x>0&&g.y>0&&g.x<dimensions.w&&g.y<dimensions.h).map(g=><button key={g.findings[0].id} className="evidence-pin" aria-label={`Open ${g.findings.length===1?'evidence '+g.findings[0].id:g.findings.length+' observations'}`} title={`${g.findings.length} observation${g.findings.length>1?'s':''} · click to view photos`} style={{left:g.x,top:g.y,'--risk':riskColors[g.findings.some(f=>f.damageRiskLevel==='high')?'high':g.findings.some(f=>f.damageRiskLevel==='medium')?'medium':g.findings[0].damageRiskLevel]} as React.CSSProperties} onClick={()=>g.findings.length===1?onEvidence(g.findings[0]):setGroup(g.findings)}>{g.findings.length>1?g.findings.length:''}</button>)}
      {robots.map(({robot:r,x,y,offscreen})=><button key={r.id} className={`map-robot ${r.id===selected?'selected':''} ${r.online?'':'offline'} ${offscreen?'off-view':''}`} style={{left:x,top:y,'--robot':colors[r.id]} as React.CSSProperties} aria-label={`${r.id} ${r.online?'online':'last known position'} at ${(r.z-(s.map.originZ||0)).toFixed(1)} metres${offscreen?', outside current view':''}`} title={`${r.id} · ${r.task}${offscreen?' · click to center':''}`} onClick={()=>{onSelect(r.id);if(offscreen){setAutoFit(false);setView({...view,x:r.x,y:r.y})}}}><span>{offscreen?'↗ ':''}{r.id}</span><small>{r.online?`${(r.z-(s.map.originZ||0)).toFixed(1)} m`:'last seen'}</small></button>)}
    </div>
    {group&&<section className="map-evidence-popover" aria-label="Evidence at this location"><header><b>{group.length} observations</b><button aria-label="Close evidence list" onClick={()=>setGroup(null)}><X size={14}/></button></header><p>Recorded from this location</p>{group.map(f=><button key={f.id} onClick={()=>{onEvidence(f);setGroup(null)}}><img src={f.image} alt="Evidence thumbnail"/><span>{title(f)}<small>{f.robot} · {time(f.t)}</small></span></button>)}</section>}
    <div className="map-tools"><button aria-label="Zoom in" onClick={()=>{setAutoFit(false);setView({...view,scale:Math.min(60,view.scale*1.2)})}}><Plus size={16}/></button><button aria-label="Zoom out" onClick={()=>{setAutoFit(false);setView({...view,scale:Math.max(.2,view.scale/1.2)})}}><Minus size={16}/></button><button title="Fit map and all robots" aria-label="Fit observed map" onClick={()=>{setAutoFit(true);fit()}}><Expand size={15}/></button><button title="Center selected robot" aria-label="Center selected robot" onClick={()=>{const r=s.robots.find(r=>r.id===selected);if(r){setAutoFit(false);setView({...view,x:r.x,y:r.y})}}}><LocateFixed size={15}/></button></div>
  </>
})
