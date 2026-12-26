import labels from './taxonomy.json'
import type { Finding, Severity } from './types'

export const TAXONOMY = labels
export type CrackType = keyof typeof labels.crackType
export type StructuralElement = keyof typeof labels.structuralElement
export type MaterialType = keyof typeof labels.materialType
export type DamageRiskLevel = keyof typeof labels.damageRiskLevel
export const UNKNOWN_ASSESSMENT = {
  crackType: 'other_unknown' as CrackType, structuralElement: 'unknown' as StructuralElement,
  materialType: 'unknown' as MaterialType, damageRiskLevel: 'unknown' as DamageRiskLevel,
}
export const ATTRIBUTE_TITLES = {
  crackType: 'Crack type', structuralElement: 'Structural element',
  materialType: 'Material type', damageRiskLevel: 'Preliminary damage / risk',
}
export function assessment(f: Finding) {
  const result = { ...UNKNOWN_ASSESSMENT }
  for (const key of Object.keys(result) as (keyof typeof result)[]) {
    const value = f[key]
    if (value && Object.prototype.hasOwnProperty.call(labels[key], value)) Object.assign(result, { [key]: value })
  }
  return result
}
export function findingSeverity(f: Finding): Severity {
  return f.kind === 'visual' ? assessment(f).damageRiskLevel : f.severity
}
export function normalizeFinding(f: Finding): Finding {
  if (f.kind === 'audio') return f
  const a = assessment(f)
  return { ...f, ...a, schemaVersion: labels.schemaVersion, severity: a.damageRiskLevel,
    element: a.structuralElement,
    label: `${labels.crackType[a.crackType]} · ${labels.structuralElement[a.structuralElement]} · ${labels.materialType[a.materialType]}` }
}

export function attributeText(f: Finding, key: keyof typeof ATTRIBUTE_TITLES): string {
  return (labels[key] as Record<string, string>)[assessment(f)[key]]
}
