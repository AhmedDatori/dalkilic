"""Perception: robot camera frames are assessed by the team's own crack networks, on this machine.

No image leaves the computer. `vision.detector.CrackDetector` runs the crack / no-crack gate and
the element + visual-risk classifier trained in the "AI detecting Cracks" project and returns
observations in the approved four-attribute taxonomy plus the Grad-CAM attention overlay.
The networks load once in a background thread; until then `describe()` reports `ready: False`.
"""
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from taxonomy import validate_observation

EXTRA = ('elementConfidence', 'riskConfidence', 'elementProbabilities', 'riskProbabilities')


class Perception:
    def __init__(self, on_result, detector=None):
        # One worker: frames from the three robots share one GPU and are served in arrival order.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='vision')
        self.on_result = on_result
        self.busy = {}
        self.calls = 0
        self.errors = 0
        self.detector = detector
        self.error = None
        self.latency = None
        self._loading = threading.Lock()

    def start(self):
        """Load the networks in the background (called once by the station when it serves real robots)."""
        if self.detector is None:
            self.pool.submit(self._load)

    def _load(self):
        with self._loading:
            if self.detector is not None or self.error is not None:
                return
            try:
                from vision.detector import CrackDetector
                detector = CrackDetector()
                detector.warm_up()
                self.detector = detector
            except Exception as error:  # noqa - reported to the dashboard instead of crashing the station
                self.error = str(error)[:300]

    @property
    def ready(self):
        return self.detector is not None

    def describe(self):
        """Public model status for telemetry."""
        if self.detector is not None:
            info = self.detector.describe()
            return dict(provider=info['provider'], model=info['model'], configured=True, ready=True,
                        device=info['classifier']['device'], gate=info['gate']['variant'],
                        gateThreshold=info['gateThreshold'], latency=self.latency, local=True)
        return dict(provider='Local crack model', model=None, configured=self.error is None, ready=False,
                    error=self.error, local=True)

    def submit(self, robot_id, image_path, meta, stage='frame'):
        """stage: 'scan' (wide PTZ frame, gate only), 'zoom' (close-up: verify + classify) or 'frame' (single-stage)."""
        key = (robot_id, stage)
        if self.busy.get(key) or not self.ready:
            return False
        self.busy[key] = True
        self.pool.submit(self._run, robot_id, image_path, meta, stage)
        return True

    def busy_for(self, robot_id):
        return any(v for (rid, _stage), v in list(self.busy.items()) if rid == robot_id)

    def _run(self, robot_id, image_path, meta, stage='frame'):
        t0 = time.time()
        try:
            with Image.open(image_path) as source:
                image = source.convert('RGB')
            if stage == 'scan':
                result = self.detector.scan(image)
                self.calls += 1
                self.on_result(robot_id, dict(ok=True, stage=stage, regions=result['regions'], visibility=result['visibility'],
                                              gateMax=result['gateMax'], latency=result['latency'], size=image.size, meta=meta))
                return
            buffer = io.BytesIO()
            image.save(buffer, 'JPEG', quality=90)
            result = self.detector.assess(image) if stage == 'zoom' else self.detector.analyze(image, explain=True)
            defects = []
            for raw in result['defects']:
                item = validate_observation(raw)
                item.update({key: raw[key] for key in EXTRA if key in raw})
                defects.append(item)
            self.calls += 1
            self.latency = round(result['latency'], 3)
            self.on_result(robot_id, dict(ok=True, stage=stage, defects=defects, visibility=result['visibility'], scene=result['scene'],
                                          latency=result['latency'], model=result['model'], jpeg=buffer.getvalue(),
                                          heatmap=result.get('heatmap'), gateMax=result.get('gateMax'), meta=meta))
        except Exception as error:  # noqa
            self.errors += 1
            self.on_result(robot_id, dict(ok=False, stage=stage, error=str(error)[:200], latency=time.time() - t0, meta=meta))
        finally:
            self.busy[(robot_id, stage)] = False
