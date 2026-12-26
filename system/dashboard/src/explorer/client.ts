export interface Robot { id: string; x: number; y: number; z: number; th: number; state: string; task: string; frame: number; v:number; distance:number; speedLimit:number; effectiveSpeed:number; seen:boolean; battery:{percent:number;source:string;charging:boolean}; cameraFps:number; frameAge:number|null; findings: number; online: boolean; path: number[][] }
export interface Layer { id: string; height: number; name: string; cells: number[][] }
export interface Snapshot {
  stats?:{scans:number;frames:number;vision_calls:number;vision_ok:number;vision_errors:number;simFps:number;viewport?:number[]|null};
  settings?:{autoInspect:boolean;searchRadius:number};
  vision?:{ready:boolean;model:string|null;device?:string;latency?:number|null;error?:string|null;gate?:string;gateThreshold?:number};
  stream?:{live:boolean;players:number;streamers:string[]};view?:string;
  ai?:{configured:boolean;model:string;coordinatorBusy:boolean;coordinatorCalls:number;coordinatorFallbacks:number;visionBusy:number};
  session: string; t: number; started: boolean; connected: boolean; demo: boolean;
  map: { resolution: number; layers: Layer[]; mappedArea: number; extentKnown: false; frontiers: number; revision: number; originZ?: number;mission?:{center:number[]|null;radius:number};inspected?:number[][];inspectedCell?:number };
  robots: Robot[]; findings: any[]; activity: { id: string; text: string; t: number }[]; summary: string | null;
  inspection?:{area:{wall:number;ceiling:number;floor:number};frames:number;zooms:number;cleared:number;confirmed:number;interval:number;looks:Record<string,{pan:number;pitch:number;unseen:number;t:number}|null>};
  brain?:{provider:string;model:string;configured:boolean;busy:boolean;calls:number;fallbacks:number;applied:number;ignored:number;latency:number|null;source:string|null;
    focus:Record<string,{sector:string;centre:number[];remaining:number;source:string}>;reinspect:string[];
    log:{t:number;source:string;reason:string;applied:string[];ignored:number;error?:string|null;latency:number|null}[];conversation:string[]};
  report?:{text:string;source:string;t:number}|null;
  resources?:{ramUsedGb?:number;ramTotalGb?:number;gpuMemUsedGb?:number;gpuMemTotalGb?:number;gpuUtil?:number;stationRssMb?:number}|null;
}
export const empty: Snapshot = { session: '', t: 0, started: false, connected: false, demo: false,
  map: { resolution: .2, layers: [], mappedArea: 0, extentKnown: false, frontiers: 0, revision: 0 },
  robots: [], findings: [], activity: [], summary: null }
export const colors: Record<string, string> = { R1: '#3063d0', R2: '#087d71', R3: '#8959ba' }
export function title(f: any): string {
  if (f.labelSource === 'example') return 'Example photo'
  const text = f.label?.trim() || f.scene?.trim()
  return text ? text.slice(0, 100) : 'Damage observation'
}
export function time(seconds: number) { return `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${Math.floor(seconds % 60).toString().padStart(2, '0')}` }
