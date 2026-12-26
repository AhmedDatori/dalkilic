import type { Layer, Robot } from './client'

export const riskColors: Record<string,string> = {low:'#43a67a',medium:'#e6a138',high:'#ed6450',unknown:'#8c9ca8'}
export function findingOnLayer(f:any,layerId:string,origin:number){
  if(layerId==='all')return true
  if(f.level!=null)return Math.abs(Number(f.level)-Number(layerId))<.26
  return Math.abs(f.z-origin-Number(layerId))<.65
}
export function projectedCells(layers:Layer[]){
  const merged=new Map<string,number[]>()
  for(const layer of layers)for(const p of layer.cells){const key=`${p[0]},${p[1]}`;const old=merged.get(key);if(!old||p[2]>old[2])merged.set(key,p)}
  return [...merged.values()]
}
export function groupEvidence(findings:any[],project:(x:number,y:number)=>[number,number]){
  const groups:{x:number;y:number;findings:any[]}[]=[]
  for(const f of findings){const [x,y]=project(f.x,f.y);const group=groups.find(g=>Math.hypot(g.x-x,g.y-y)<17);if(group)group.findings.push(f);else groups.push({x,y,findings:[f]})}
  return groups
}
export function placeRobots(robots:Robot[],project:(x:number,y:number)=>[number,number],width:number,height:number,occupied:{x:number;y:number}[]=[]){
  const placed:{robot:Robot;x:number;y:number;actualX:number;actualY:number;offscreen:boolean}[]=[]
  for(const robot of robots.filter(r=>r.seen||r.online).sort((a,b)=>a.id.localeCompare(b.id))){
    const [actualX,actualY]=project(robot.x,robot.y)
    const clampX=(v:number)=>Math.max(22,Math.min(width-22,v)),clampY=(v:number)=>Math.max(22,Math.min(height-45,v))
    let x=clampX(actualX),y=clampY(actualY)
    for(let i=0;i<12&&[...placed,...occupied].some(p=>Math.hypot(p.x-x,p.y-y)<29);i++){
      const angle=i*Math.PI/3;x=clampX(actualX+34*Math.cos(angle));y=clampY(actualY+34*Math.sin(angle))
    }
    placed.push({robot,x,y,actualX,actualY,offscreen:actualX<18||actualX>width-18||actualY<18||actualY>height-18})
  }
  return placed
}

// Qualitative evidence-proximity overlay. Unknown/unobserved/rejected evidence
// contributes no score. Low observations cannot accumulate into a High region.
export function damageHeatmap(layers:Layer[],findings:any[],resolution:number,origin:number){
  const cells=new Map<string,{x:number;y:number;risk:string;strength:number}>()
  const weights:Record<string,number>={low:.25,medium:.6,high:1}
  for(const layer of layers){
    const grid=new Map(layer.cells.map(p=>[`${p[0]},${p[1]}`,p[2]]))
    for(const f of findings){
      const weight=weights[f.damageRiskLevel]
      if(!weight||f.review==='rejected'||!findingOnLayer(f,layer.id,origin))continue
      const fx=Math.floor(f.x/resolution),fy=Math.floor(f.y/resolution),radius=2.5
      const clear=(x:number,y:number)=>{
        const count=Math.max(1,Math.abs(x-fx),Math.abs(y-fy))
        for(let n=0;n<=count;n++){const key=`${Math.round(fx+(x-fx)*n/count)},${Math.round(fy+(y-fy)*n/count)}`;if(grid.get(key)!==0)return false}
        return true
      }
      for(let dx=-13;dx<=13;dx++)for(let dy=-13;dy<=13;dy++){
        const d=Math.hypot(dx,dy)*resolution;if(d>radius)continue
        const x=fx+dx,y=fy+dy;if(!clear(x,y))continue
        const key=`${x},${y}`,strength=weight*(1-d/radius*.7),previous=cells.get(key)
        if(!previous||strength>previous.strength)cells.set(key,{x,y,risk:f.damageRiskLevel,strength})
      }
    }
  }
  return [...cells.values()]
}
