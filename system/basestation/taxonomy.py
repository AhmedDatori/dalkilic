"""Approved civil dataset attributes shared with the dashboard."""
import json
import math
from pathlib import Path

LABELS = json.loads((Path(__file__).resolve().parents[1] / 'dashboard/src/sim/taxonomy.json').read_text())
SCHEMA_VERSION = LABELS['schemaVersion']
ATTRIBUTES = ('crackType', 'structuralElement', 'materialType', 'damageRiskLevel')

def validate_observation(value):
    if not isinstance(value, dict):
        raise ValueError('Observation must be an object')
    result = {}
    for key in ATTRIBUTES:
        item = value.get(key)
        if not isinstance(item, str) or item not in LABELS[key]:
            raise ValueError(f'Invalid or missing {key}')
        result[key] = item
    box = value.get('box')
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError('Box must contain four normalized values')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
        raise ValueError('Box must be finite numbers')
    x, y, w, h = box
    if not (0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x+w <= 1 and y+h <= 1):
        raise ValueError('Box is outside the image or empty')
    confidence = value.get('confidence')
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('Confidence must be in [0,1]')
    result.update(box=box, confidence=confidence)
    return result

def observation_label(value):
    return f"{LABELS['crackType'][value['crackType']]} · {LABELS['structuralElement'][value['structuralElement']]} · {LABELS['materialType'][value['materialType']]}"
