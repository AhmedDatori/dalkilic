"""Robot-frame crack assessment with the team's own models (no external API).

The trained classifier answers "which element, which risk level" for a photo *of a crack*.
A robot frame is a wide view that may contain no crack at all, so the frame is processed in
three steps, every one of them using networks from the team's experiments:

1. **Gate** (E9 crack / no-crack network): the frame is cut into overlapping square tiles
   and each tile gets P(crack).
2. **Regions**: neighbouring positive tiles are merged into candidate regions.
3. **Assessment** (E3 element + risk network): each region is cropped and classified; Grad-CAM
   (notebook section 6.1) gives the attention heat-map and a tighter box.

Outputs use the approved four-attribute taxonomy. The networks do not predict crack mechanism
or material, so those stay `other_unknown` / `unknown` for the team to label.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .crack_model import ELEMENTS, RISKS, WEIGHT_DIRS, CrackModel

DEFAULT_CLASSIFIER = 'SIM_real_syn_old_sim'   # E3 + robot close-ups (models/crack/README.md)
DEFAULT_GATE = 'E9_pretrain'


@dataclass
class Settings:
    gate_threshold: float = float(os.environ.get('EQ_VISION_GATE', '0.80'))      # tile P(crack) to open a region
    min_confidence: float = float(os.environ.get('EQ_VISION_MIN_CONF', '0.50'))  # reported finding confidence floor
    max_regions: int = 4
    cam_threshold: float = 0.45          # Grad-CAM level that bounds the box
    tile_fractions: tuple = (0.5, 1.0)   # tile side as a fraction of the frame's short side
    overlap: float = 0.5


class SceneGate:
    """Crack / no-crack gate for wide robot frames: a linear read-out of the assessment network's own
    features, fitted on rendered district views (tools/eval_district.py --fit). The E9 crack/no-crack
    network was trained on close-up surface patches and is not selective on scene-scale frames."""

    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.path = path
        self.weight, self.bias = data['weight'].astype(np.float32), float(data['bias'])
        self.mean, self.scale = data['mean'].astype(np.float32), data['scale'].astype(np.float32)
        self.threshold = float(data['threshold'])
        self.backbone = str(data['backbone'])
        # optional two-stage thresholds (fraction of `threshold`) fitted on paired wide/zoom renders
        self.scan_factor = float(data['scan_factor']) if 'scan_factor' in data.files else None
        self.verify_factor = float(data['verify_factor']) if 'verify_factor' in data.files else None

    @staticmethod
    def find():
        if os.environ.get('EQ_SCENE_GATE', '1') == '0':
            return None
        if os.environ.get('EQ_SCENE_GATE_FILE'):           # a specific fitted gate (e.g. for A/B evaluation)
            return Path(os.environ['EQ_SCENE_GATE_FILE'])
        for folder in WEIGHT_DIRS:
            candidate = folder / 'scene_gate.npz'
            if candidate.is_file():
                return candidate
        return None

    def score(self, features: np.ndarray) -> np.ndarray:
        z = ((features - self.mean) / self.scale) @ self.weight + self.bias
        return 1.0 / (1.0 + np.exp(-z))


@dataclass
class Region:
    box: tuple            # x0, y0, x1, y1 in pixels
    score: float
    tiles: int
    members: list = field(default_factory=list)


def _visibility(rgb: np.ndarray) -> str:
    """Exposure/blur screen. Dark, blown-out or featureless frames are not classified."""
    grey = rgb.astype(np.float32).mean(2) / 255.0
    mean = float(grey.mean())
    lap = grey[1:-1, 1:-1] * 4 - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    sharp = float(lap.var())
    clipped = float(((grey < 0.02) | (grey > 0.98)).mean())
    if mean < 0.05 or mean > 0.97 or clipped > 0.85 or sharp < 2e-6:
        return 'unassessable'
    if mean < 0.12 or mean > 0.9 or clipped > 0.4 or sharp < 1.5e-5:
        return 'degraded'
    return 'usable'


def tile_grid(width: int, height: int, fractions=(0.5, 1.0), overlap=0.5):
    """Overlapping square tiles covering the frame at each scale: (x0, y0, x1, y1)."""
    short = min(width, height)
    tiles = []
    for fraction in fractions:
        side = max(32, int(round(short * fraction)))
        step = max(1, int(round(side * (1 - overlap))))

        def starts(extent):
            if extent <= side:
                return [0]
            values = list(range(0, extent - side, step)) + [extent - side]
            return sorted(set(values))
        for y in starts(height):
            for x in starts(width):
                tiles.append((x, y, x + side, y + side))
    return tiles


def merge_regions(tiles, scores, threshold, width, height):
    """Union-find over positive tiles that overlap each other."""
    idx = [i for i, s in enumerate(scores) if s >= threshold]
    parent = {i: i for i in idx}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a_pos, a in enumerate(idx):
        ax0, ay0, ax1, ay1 = tiles[a]
        for b in idx[a_pos + 1:]:
            bx0, by0, bx1, by1 = tiles[b]
            ix, iy = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
            # merge tiles of similar scale that share a real area, not a corner
            if ix > 0 and iy > 0 and ix * iy >= 0.2 * min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)):
                parent[find(a)] = find(b)
    groups = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)
    regions = []
    for members in groups.values():
        weights = np.array([scores[i] for i in members])
        boxes = np.array([tiles[i] for i in members], dtype=float)
        # score-weighted core keeps one long crack from swallowing the whole frame
        best = boxes[weights >= weights.max() - 0.02]
        x0, y0 = best[:, 0].min(), best[:, 1].min()
        x1, y1 = best[:, 2].max(), best[:, 3].max()
        regions.append(Region((int(x0), int(y0), int(min(width, x1)), int(min(height, y1))),
                              float(weights.max()), len(members), members))
    regions.sort(key=lambda r: (-r.score, -r.tiles))
    return regions


def _square_crop(box, width, height, pad=1.15):
    x0, y0, x1, y1 = box
    side = min(max(x1 - x0, y1 - y0) * pad, min(width, height))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(0, cx - side / 2), width - side)
    top = min(max(0, cy - side / 2), height - side)
    return int(left), int(top), int(left + side), int(top + side)


def overlay_heatmap(image: Image.Image, heat: np.ndarray, alpha=0.45) -> Image.Image:
    """Blue→red attention overlay (same reading as the notebook's Grad-CAM figures)."""
    h = np.clip(heat, 0, 1)
    colour = np.stack([np.clip(1.5 - np.abs(4 * h - 3), 0, 1), np.clip(1.5 - np.abs(4 * h - 2), 0, 1),
                       np.clip(1.5 - np.abs(4 * h - 1), 0, 1)], -1)
    base = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
    weight = (alpha * np.clip(h * 1.6, 0, 1))[..., None]
    return Image.fromarray(np.uint8(255 * (base * (1 - weight) + colour * weight)))


class CrackDetector:
    def __init__(self, classifier: str | None = None, gate: str | None = None, device: str | None = None,
                 settings: Settings | None = None):
        self.settings = settings or Settings()
        self.classifier = CrackModel(classifier or os.environ.get('EQ_CRACK_MODEL', DEFAULT_CLASSIFIER), device)
        if not {'element', 'risk'} <= set(self.classifier.tasks):
            raise ValueError('The assessment checkpoint must have both element and risk heads.')
        scene = SceneGate.find() if gate is None else None
        self.scene_gate = SceneGate(scene) if scene else None
        if self.scene_gate and self.scene_gate.backbone != self.classifier.run_id:
            self.scene_gate = None                     # fitted for another network's features
        self.gate = None
        if self.scene_gate is None:
            self.gate = CrackModel(gate or os.environ.get('EQ_CRACK_GATE', DEFAULT_GATE), device)
            if 'crack' not in self.gate.tasks:
                raise ValueError('The gate checkpoint must have a crack / no-crack head.')
        elif 'EQ_VISION_GATE' not in os.environ:
            self.settings.gate_threshold = self.scene_gate.threshold
        # Two-stage inspection: the wide frame only has to nominate a region (a zoom costs one render), so its
        # gate is more permissive; the close-up must confirm. Fitted values come with the scene gate when present.
        # Close-up classifier: CrackNet v3 + retrieval memory when EQ_V3_DIR is set (the gate stays the scene gate above).
        self.v3 = None
        if os.environ.get('EQ_V3_DIR'):
            from .v3 import V3Classifier
            self.v3 = V3Classifier(os.environ['EQ_V3_DIR'], device=device)
        self.scan_factor = float(os.environ.get('EQ_SCAN_FACTOR', getattr(self.scene_gate, 'scan_factor', None) or 0.85))
        self.verify_factor = float(os.environ.get('EQ_VERIFY_FACTOR', getattr(self.scene_gate, 'verify_factor', None) or 1.0))

    def gate_scores(self, tiles) -> np.ndarray:
        """P(crack) for each image tile."""
        if self.scene_gate is not None:
            return self.scene_gate.score(self.classifier.features(tiles))
        return self.gate.predict(tiles)['crack'][:, 1]

    def describe(self) -> dict:
        return dict(provider='Local crack model', model=self.v3.variant if self.v3 else self.classifier.variant, configured=True,
                    closeup=self.v3.describe() if self.v3 else None,
                    classifier=self.classifier.describe(),
                    gate=dict(variant='Scene gate (linear read-out of the assessment network)', file=self.scene_gate.path.name)
                    if self.scene_gate else self.gate.describe(),
                    gateThreshold=self.settings.gate_threshold)

    def warm_up(self):
        blank = Image.new('RGB', (640, 360), (128, 128, 128))
        self.analyze(blank, explain=False)

    # ------------------------------------------------------------------ two-stage inspection (PTZ camera)
    def scan(self, image: Image.Image, max_regions: int = 3) -> dict:
        """Stage 1, wide frame: crack / no-crack gate only. Returns candidate regions to zoom on (no labels)."""
        t0 = time.perf_counter()
        st = self.settings
        image = image.convert('RGB')
        width, height = image.size
        visibility = _visibility(np.asarray(image.resize((320, max(1, round(320 * height / width))), Image.BILINEAR)))
        out = dict(visibility=visibility, regions=[], gateMax=0.0, tiles=0)
        if visibility != 'unassessable':
            tiles = tile_grid(width, height, st.tile_fractions, st.overlap)
            crack = self.gate_scores([image.crop(t) for t in tiles])
            regions = merge_regions(tiles, crack, st.gate_threshold * self.scan_factor, width, height)[:max_regions]

            def peak(r):      # the smallest, highest-scoring tile: where the zoom aims (a region can span a whole facade)
                small = min((tiles[i][2] - tiles[i][0]) * (tiles[i][3] - tiles[i][1]) for i in r.members)
                cand = [i for i in r.members if (tiles[i][2] - tiles[i][0]) * (tiles[i][3] - tiles[i][1]) == small]
                return list(tiles[max(cand, key=lambda i: crack[i])])
            out.update(tiles=len(tiles), gateMax=round(float(crack.max()), 3),
                       regions=[dict(box=list(r.box), peak=peak(r), score=round(r.score, 3), tiles=r.tiles) for r in regions])
        out['latency'] = time.perf_counter() - t0
        return out

    def assess(self, image: Image.Image, explain: bool = True) -> dict:
        """Stage 2, zoom frame framed like an inspection photograph: verify the crack, then classify the
        whole frame (element + visual level), the same way the network saw its training photos."""
        t0 = time.perf_counter()
        st = self.settings
        image = image.convert('RGB')
        width, height = image.size
        visibility = _visibility(np.asarray(image.resize((256, max(1, round(256 * height / width))), Image.BILINEAR)))
        result = dict(visibility=visibility, defects=[], scene='', heatmap=None, model=self.classifier.variant, gateMax=0.0)
        if visibility == 'unassessable':
            result.update(scene='Close-up too dark, blown out or featureless to assess.', latency=time.perf_counter() - t0)
            return result
        tiles = tile_grid(width, height, (0.5, 1.0), 0.5)
        crack = self.gate_scores([image.crop(t) for t in tiles])
        gate = float(crack.max())
        result['gateMax'] = round(gate, 3)
        if gate < st.gate_threshold * self.verify_factor:
            result.update(scene='Close-up shows no crack-like damage (wide-view alarm cleared).', latency=time.perf_counter() - t0)
            return result
        box = (0, 0, width, height)
        best = int(crack.argmax())
        if self.v3 is not None:
            return self._assess_v3(image, result, gate, t0, explain)
        probs = self.classifier.predict([image])
        pe, pr = probs['element'][0], probs['risk'][0]
        e = int(self.classifier.labels('element', pe[None])[0])
        r = int(self.classifier.labels('risk', pr[None])[0])
        if explain:
            cam, _ = self.classifier.gradcam(image, 'risk')
            side = min(width, height)
            cam_img = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((side, side), Image.BILINEAR), dtype=np.float32) / 255.0
            heat = np.zeros((height, width), np.float32)
            ox, oy = (width - side) // 2, (height - side) // 2
            heat[oy:oy + side, ox:ox + side] = cam_img
            ys, xs = np.where(heat >= st.cam_threshold)
            if len(xs) > 16:
                box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            buffer = io.BytesIO()
            overlay_heatmap(image, heat).save(buffer, 'JPEG', quality=88)
            result['heatmap'] = buffer.getvalue()
        else:
            box = tiles[best]
        x0, y0, x1, y1 = box
        nb = [round(min(x0 / width, 0.999), 4), round(min(y0 / height, 0.999), 4), (x1 - x0) / width, (y1 - y0) / height]
        nb[2] = max(1e-4, int(min(nb[2], 1 - nb[0]) * 1e4) / 1e4); nb[3] = max(1e-4, int(min(nb[3], 1 - nb[1]) * 1e4) / 1e4)
        result['defects'].append(dict(
            crackType='other_unknown', structuralElement=ELEMENTS[e], materialType='unknown', damageRiskLevel=RISKS[r],
            box=[round(float(v), 4) for v in nb], confidence=round(gate, 3),
            elementConfidence=round(float(pe[e]), 3), riskConfidence=round(float(pr[r]), 3),
            elementProbabilities={k: round(float(v), 3) for k, v in zip(ELEMENTS, pe)},
            riskProbabilities={k: round(float(v), 3) for k, v in zip(RISKS, pr)}))
        result['scene'] = f'Close-up: crack-like damage on a {ELEMENTS[e]}, visual level {RISKS[r]}.'
        result['latency'] = time.perf_counter() - t0
        return result

    def _assess_v3(self, image, result, gate, t0, explain):
        """Close-up classified by CrackNet v3 + memory; its risk-head attention is the overlay."""
        p = self.v3.predict(image)
        pe, pr = p['element'], p['risk']
        e, r = int(pe.argmax()), int(pr.argmax())
        width, height = image.size
        side = min(width, height)
        ox, oy = (width - side) // 2, (height - side) // 2
        heat = np.zeros((height, width), np.float32)
        heat[oy:oy + side, ox:ox + side] = np.asarray(Image.fromarray(np.uint8(p['attention'] * 255)).resize((side, side), Image.BILINEAR),
                                                     dtype=np.float32) / 255.0
        box = (0, 0, width, height)
        ys, xs = np.where(heat >= 0.5)
        if len(xs) > 16:
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        if explain:
            buffer = io.BytesIO()
            overlay_heatmap(image, heat).save(buffer, 'JPEG', quality=88)
            result['heatmap'] = buffer.getvalue()
        x0, y0, x1, y1 = box
        nb = [round(min(x0 / width, 0.999), 4), round(min(y0 / height, 0.999), 4), (x1 - x0) / width, (y1 - y0) / height]
        nb[2] = max(1e-4, int(min(nb[2], 1 - nb[0]) * 1e4) / 1e4); nb[3] = max(1e-4, int(min(nb[3], 1 - nb[1]) * 1e4) / 1e4)
        result['model'] = self.v3.variant
        result['defects'].append(dict(
            crackType='other_unknown', structuralElement=ELEMENTS[e], materialType='unknown', damageRiskLevel=RISKS[r],
            box=[round(float(v), 4) for v in nb], confidence=round(gate, 3),
            elementConfidence=round(float(pe[e]), 3), riskConfidence=round(float(pr[r]), 3),
            elementProbabilities={k: round(float(v), 3) for k, v in zip(ELEMENTS, pe)},
            riskProbabilities={k: round(float(v), 3) for k, v in zip(RISKS, pr)},
            memorySimilarity=round(p['memory_similarity'], 3)))
        result['scene'] = f'Close-up: crack-like damage on a {ELEMENTS[e]}, visual level {RISKS[r]} (CrackNet v3 + memory).'
        result['latency'] = time.perf_counter() - t0
        return result

    def analyze(self, image: Image.Image, explain: bool = True) -> dict:
        t0 = time.perf_counter()
        st = self.settings
        image = image.convert('RGB')
        width, height = image.size
        visibility = _visibility(np.asarray(image.resize((320, max(1, round(320 * height / width))), Image.BILINEAR)))
        result = dict(visibility=visibility, defects=[], regions=0, tiles=0, scene='', heatmap=None,
                      model=self.classifier.variant)
        if visibility == 'unassessable':
            result.update(scene='Frame too dark, blown out or featureless to assess.', latency=time.perf_counter() - t0)
            return result
        tiles = tile_grid(width, height, st.tile_fractions, st.overlap)
        crack = self.gate_scores([image.crop(t) for t in tiles])
        regions = merge_regions(tiles, crack, st.gate_threshold, width, height)[:st.max_regions]
        result.update(tiles=len(tiles), regions=len(regions), gateMax=round(float(crack.max()), 3))
        heat_full = np.zeros((height, width), np.float32) if explain else None
        if regions:
            crops = [_square_crop(r.box, width, height) for r in regions]
            images = [image.crop(c) for c in crops]
            probs = self.classifier.predict(images)
            for region, crop, crop_image, pe, pr in zip(regions, crops, images, probs['element'], probs['risk']):
                e = int(self.classifier.labels('element', pe[None])[0])
                r = int(self.classifier.labels('risk', pr[None])[0])
                confidence = float(region.score)
                box = region.box
                if explain:
                    cam, _ = self.classifier.gradcam(crop_image, 'risk')
                    side = crop[2] - crop[0]
                    cam_img = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((side, side), Image.BILINEAR),
                                         dtype=np.float32) / 255.0
                    # The network sees the centre crop of the square region; here the crop is already square.
                    view = heat_full[crop[1]:crop[3], crop[0]:crop[2]]
                    np.maximum(view, cam_img[:view.shape[0], :view.shape[1]], out=view)
                    ys, xs = np.where(cam_img >= st.cam_threshold)
                    if len(xs) > 16:
                        tight = (crop[0] + int(xs.min()), crop[1] + int(ys.min()),
                                 crop[0] + int(xs.max()) + 1, crop[1] + int(ys.max()) + 1)
                        # keep the attention box only when it is a real refinement inside the gate region
                        ix0, iy0 = max(tight[0], box[0]), max(tight[1], box[1])
                        ix1, iy1 = min(tight[2], box[2]), min(tight[3], box[3])
                        if ix1 - ix0 >= 0.15 * (box[2] - box[0]) and iy1 - iy0 >= 0.15 * (box[3] - box[1]):
                            box = (ix0, iy0, ix1, iy1)
                if confidence < st.min_confidence:
                    continue
                x0, y0, x1, y1 = box
                nb = [round(min(x0 / width, 0.999), 4), round(min(y0 / height, 0.999), 4), (x1 - x0) / width, (y1 - y0) / height]
                # widths are floored so that rounding can never push the box outside the image
                nb[2] = max(1e-4, int(min(nb[2], 1 - nb[0]) * 1e4) / 1e4); nb[3] = max(1e-4, int(min(nb[3], 1 - nb[1]) * 1e4) / 1e4)
                result['defects'].append(dict(
                    crackType='other_unknown', structuralElement=ELEMENTS[e], materialType='unknown',
                    damageRiskLevel=RISKS[r], box=[round(float(v), 4) for v in nb], confidence=round(confidence, 3),
                    elementConfidence=round(float(pe[e]), 3), riskConfidence=round(float(pr[r]), 3),
                    elementProbabilities={k: round(float(v), 3) for k, v in zip(ELEMENTS, pe)},
                    riskProbabilities={k: round(float(v), 3) for k, v in zip(RISKS, pr)}))
        if result['defects']:
            top = result['defects'][0]
            result['scene'] = (f"Crack-like damage on a {top['structuralElement']}; visual level {top['damageRiskLevel']} "
                               f"({len(result['defects'])} region{'s' if len(result['defects']) > 1 else ''}).")
            if explain:
                buffer = io.BytesIO()
                overlay_heatmap(image, heat_full).save(buffer, 'JPEG', quality=88)
                result['heatmap'] = buffer.getvalue()
        else:
            result['scene'] = 'No crack-like region passed the detection gate.'
        result['latency'] = time.perf_counter() - t0
        return result
