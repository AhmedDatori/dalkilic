import {test} from 'node:test'
import assert from 'node:assert/strict'
import {buildSync} from 'esbuild'
import {createRequire} from 'node:module'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
const directory=mkdtempSync(join(tmpdir(),'capstone-map-'))
let model
try{const output=join(directory,'map.cjs');buildSync({entryPoints:['src/explorer/mapModel.ts'],bundle:true,platform:'node',format:'cjs',outfile:output});model=createRequire(import.meta.url)(output)}finally{rmSync(directory,{recursive:true,force:true})}
const robot=(id,z,online=true)=>({id,x:0,y:0,z,seen:true,online})
const project=(x,y)=>[x+100,y+100]
const layer={id:'0',height:0,name:'Launch',cells:Array.from({length:21},(_,i)=>[i-10,0,0])}
const finding=(id,risk,x=0,review='pending')=>({id,x,y:0,z:0,level:'0',damageRiskLevel:risk,review})
test('all robots remain distinct at the same XY across heights, including stale robots',()=>{
 const placed=model.placeRobots([robot('R1',0),robot('R2',3),robot('R3',6,false)],project,200,200)
 assert.equal(placed.length,3)
 for(let i=0;i<placed.length;i++)for(let j=i+1;j<placed.length;j++)assert.ok(Math.hypot(placed[i].x-placed[j].x,placed[i].y-placed[j].y)>=29)
})
test('robots outside a panned map retain a visible edge marker',()=>{
 const [p]=model.placeRobots([{...robot('R1',0),x:500}],project,200,200)
 assert.equal(p.offscreen,true);assert.ok(p.x<=178&&p.x>=22)
})
test('overlapping evidence keeps every photo available in a cluster',()=>{
 const groups=model.groupEvidence([finding('one','low'),finding('two','high',.2)],project)
 assert.equal(groups.length,1);assert.equal(groups[0].findings.length,2)
})
test('unknown and dismissed observations never create damage heat',()=>{
 assert.deepEqual(model.damageHeatmap([layer],[finding('one','unknown'),finding('two','high',0,'rejected')],.2,0),[])
})
test('heat cannot cross an observed wall or fill unobserved space',()=>{
 const withWall={...layer,cells:layer.cells.map(p=>p[0]===2?[p[0],p[1],1]:p)}
 const heat=model.damageHeatmap([withWall],[finding('one','high')],.2,0)
 assert.ok(heat.length>0);assert.ok(heat.every(c=>c.x<2&&c.y===0))
})
test('multiple Low findings never accumulate into High and heights remain separate',()=>{
 const heat=model.damageHeatmap([layer],[finding('one','low'),finding('two','low'),{...finding('three','high'),level:'3'}],.2,0)
 assert.ok(heat.length>0);assert.ok(heat.every(c=>c.risk==='low'))
})
test('all-height projection preserves obstacles and explicit height filters apply only to findings',()=>{
 assert.equal(model.projectedCells([layer,{...layer,id:'3',cells:[[0,0,1]]}]).find(c=>c[0]===0)[2],1)
 assert.equal(model.findingOnLayer(finding('one','low'),'all',0),true)
 assert.equal(model.findingOnLayer(finding('one','low'),'3',0),false)
})

test('robot markers do not cover clickable evidence at their capture position',()=>{
 const [r]=model.placeRobots([robot('R1',0)],project,200,200,[{x:100,y:100}])
 assert.ok(Math.hypot(r.x-100,r.y-100)>=29)
})
