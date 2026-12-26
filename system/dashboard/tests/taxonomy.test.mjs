import { test } from 'node:test'
import assert from 'node:assert/strict'
import { buildSync } from 'esbuild'
import { createRequire } from 'node:module'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const directory = mkdtempSync(join(tmpdir(), 'capstone-taxonomy-'))
let taxonomy
try {
  const output = join(directory, 'taxonomy.cjs')
  buildSync({ entryPoints: ['src/sim/taxonomy.ts'], bundle: true, platform: 'node', format: 'cjs', outfile: output })
  taxonomy = createRequire(import.meta.url)(output)
} finally { rmSync(directory, { recursive: true, force: true }) }

test('legacy visual severity and seeded element are not approved labels', () => {
  const f = taxonomy.normalizeFinding({ kind: 'visual', severity: 'critical', element: 'column', label: 'Old collapse label' })
  assert.equal(f.damageRiskLevel, 'unknown')
  assert.equal(f.structuralElement, 'unknown')
  assert.equal(f.severity, 'unknown')
  assert.equal(taxonomy.findingSeverity(f), 'unknown')
})
test('approved independent labels survive normalization and report serialization', () => {
  const f = taxonomy.normalizeFinding({ kind: 'visual', crackType: 'flexural_moment', structuralElement: 'beam', materialType: 'steel', damageRiskLevel: 'medium' })
  const exported = JSON.parse(JSON.stringify(f))
  assert.equal(exported.crackType, 'flexural_moment')
  assert.equal(exported.materialType, 'steel')
  assert.equal(exported.damageRiskLevel, 'medium')
  assert.equal(taxonomy.attributeText(f, 'crackType'), 'Flexural Crack (Moment)')
  assert.equal(taxonomy.attributeText(f, 'structuralElement'), 'Beam')
})
test('invalid risk becomes Unknown; acoustic alert is independent', () => {
  assert.equal(taxonomy.findingSeverity({ kind: 'visual', damageRiskLevel: 'critical' }), 'unknown')
  const audio = { kind: 'audio', severity: 'critical' }
  assert.equal(taxonomy.normalizeFinding(audio), audio)
  assert.equal(taxonomy.findingSeverity(audio), 'critical')
})
