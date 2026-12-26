import type { CrackType, StructuralElement, MaterialType, DamageRiskLevel } from './taxonomy'
export type RobotId = 'R1' | 'R2' | 'R3'

export type RobotState =
  | 'standby'
  | 'exploring'
  | 'inspecting'
  | 'climbing'
  | 'returning'
  | 'goto'
  | 'paused'
  | 'stopped'
  | 'holding'
  | 'charging'
  | 'docked'

export interface RouteLeg {
  level: string
  pts: number[][]
  then?: { toLevel: string; x: number; y: number; label: string }
}

export interface Robot {
  id: RobotId
  name: string
  color: string
  level: string
  x: number
  y: number
  th: number
  v: number
  state: RobotState
  resumeState: RobotState | null
  task: string
  sector: string | null
  route: RouteLeg[]
  goal: { level: string; x: number; y: number; kind: string } | null
  battery: number
  signal: number
  linkLostUntil: number
  odo: number
  trail: { level: string; x: number; y: number }[]
  inspectUntil: number
  inspectTarget: { x: number; y: number } | null
  climbUntil: number
  climb: { toLevel: string; x: number; y: number; label: string } | null
  findings: number
  lastDetection: { label: string; conf: number; t: number; fid: string; box: number[] } | null
  cam: number
  motorTemp: number
  blacklist: Map<string, number>
  replanAt: number
  stuck: number
  lastProgress: { x: number; y: number; t: number }
  levelsVisited: Set<string>
  lidarAngle: number
  waitUntil: number
  fails: number
  progress?: { level: string; cov: number; t: number }
}

export type Severity = 'critical' | 'high' | 'medium' | 'low' | 'unknown'
export type Review = 'pending' | 'confirmed' | 'rejected' | 'escalated'

export interface Finding {
  id: string
  code: string
  kind: 'visual' | 'audio'
  label: string
  schemaVersion?: string
  crackType?: CrackType
  structuralElement?: StructuralElement
  materialType?: MaterialType
  damageRiskLevel?: DamageRiskLevel
  mediaClass: string
  severity: Severity
  conf: number
  robot: RobotId
  t: number
  wall: number
  level: string
  x: number
  y: number
  building: string | null
  floor: number
  element: string | null
  tags: string[]
  review: Review
  reviewedAt?: number
  visibility: 'usable' | 'degraded' | 'unassessable'
  audioClass?: string
  note?: string
  image?: string
  boxes?: { box: number[]; type: string; conf: number }[]
  scene?: string
  model?: string
  latency?: number
  simulated?: boolean
}

export type FeedKind = 'plan' | 'assign' | 'validator' | 'alert' | 'hazard' | 'ack' | 'fallback' | 'finding' | 'link' | 'mission'

export interface FeedItem {
  id: number
  t: number
  kind: FeedKind
  text: string
  robot?: RobotId
  findingId?: string
  meta?: string
}

export interface Summary {
  t: number
  version: number
  headline: string
  bullets: string[]
  next: string[]
  latency: number
  source: 'model' | 'fallback'
}

export interface Toast {
  id: number
  t: number
  tone: 'alert' | 'info' | 'warn'
  title: string
  body: string
  findingId?: string
  robot?: RobotId
}
