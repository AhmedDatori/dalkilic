"""The team's own crack-assessment network, loaded for local inference.

Architecture and preprocessing mirror `Crack_Experiments.ipynb` (section 2.3 and 2.1):
a timm backbone with one linear head per task. Checkpoints are the files the notebook
saves: ``{"state_dict": ..., "cfg": {"backbone", "img_size", "tasks", "risk_head", ...}}``.

Class order is fixed by the notebook:
    element: Wall, Beam, Slab, Column      risk: Low, Medium, High      crack: Negative, Positive
"""
from __future__ import annotations

import math
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ELEMENTS = ('wall', 'beam', 'slab', 'column')
RISKS = ('low', 'medium', 'high')
HEAD_SIZES = {'element': 4, 'risk': 3, 'crack': 2}
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

ROOT = Path(__file__).resolve().parents[2]
WEIGHT_DIRS = (ROOT / 'models' / 'crack',
               ROOT.parent / 'AI detecting Cracks' / 'data' / 'drive_v2' / 'Code' / 'results' / 'checkpoints')


class SmallCNN(nn.Module):
    """E1 baseline: plain 5-block CNN with the same interface as timm models."""

    def __init__(self, widths=(32, 64, 128, 256, 384)):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = w
        self.features, self.num_features = nn.Sequential(*layers), c

    def forward_features(self, x):
        return self.features(x)

    def forward_head(self, x, pre_logits=True):
        return x.mean((2, 3))


class CoralHead(nn.Module):
    """Ordinal head (E5): one shared score + two thresholds."""

    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, 1, bias=False)
        self.bias = nn.Parameter(torch.tensor([0.5, -0.5]))

    def forward(self, x):
        return self.fc(x) + self.bias


class CrackNet(nn.Module):
    def __init__(self, backbone, tasks=('element', 'risk'), risk_head='softmax', drop=0.2):
        super().__init__()
        self.backbone, d = backbone, backbone.num_features
        self.heads = nn.ModuleDict()
        for t in tasks:
            if t == 'risk' and risk_head == 'ordinal':
                self.heads[t] = nn.Sequential(nn.Dropout(drop), CoralHead(d))
            else:
                self.heads[t] = nn.Sequential(nn.Dropout(drop), nn.Linear(d, HEAD_SIZES[t]))

    def forward(self, x):
        f = self.backbone.forward_features(x)
        p = self.backbone.forward_head(f, pre_logits=True)
        return {t: h(p) for t, h in self.heads.items()}


def find_checkpoint(name: str) -> Path:
    """Resolve a run id (``E3_DINOv2_ViT_S_14``), file name or path to a checkpoint file."""
    direct = Path(name).expanduser()
    if direct.is_file():
        return direct
    for folder in WEIGHT_DIRS:
        for candidate in (folder / name, folder / f'{name}.pt', folder / f'{name}_fold0.pt'):
            if candidate.is_file():
                return candidate
    searched = ', '.join(str(d) for d in WEIGHT_DIRS)
    raise FileNotFoundError(f'Crack model checkpoint "{name}" not found. Looked in: {searched}. '
                            'See models/crack/README.md.')


def pick_device(preferred: str | None = None) -> str:
    preferred = (preferred or os.environ.get('EQ_VISION_DEVICE', 'auto')).lower()
    if preferred != 'auto':
        return preferred
    if torch.cuda.is_available():
        try:  # Unreal shares this GPU; fall back to CPU rather than fight it for the last VRAM.
            free, _ = torch.cuda.mem_get_info()
            if free > 900 * 2 ** 20:
                return 'cuda'
        except RuntimeError:
            pass
    return 'cpu'


class CrackModel:
    """One loaded checkpoint with batched inference and Grad-CAM (notebook section 6.1)."""

    def __init__(self, checkpoint: str, device: str | None = None):
        import timm
        self.path = find_checkpoint(checkpoint)
        ck = torch.load(self.path, map_location='cpu', weights_only=False)
        self.cfg = dict(ck['cfg'])
        self.run_id = self.cfg.get('run_id', self.path.stem)
        self.variant = self.cfg.get('variant', self.run_id)
        self.tasks = tuple(self.cfg['tasks'])
        self.size = int(self.cfg['img_size'])
        self.ordinal = self.cfg.get('risk_head') == 'ordinal'
        name = self.cfg['backbone']
        if name == 'small_cnn':
            backbone, mean, std = SmallCNN(), IMNET_MEAN, IMNET_STD
        else:
            kw = {'img_size': self.size} if 'vit' in name else {}
            backbone = timm.create_model(name, pretrained=False, num_classes=0, **kw)
            data = timm.data.resolve_model_data_config(backbone)
            mean, std = tuple(data['mean']), tuple(data['std'])
        self.net = CrackNet(backbone, self.tasks, self.cfg.get('risk_head', 'softmax'))
        self.net.load_state_dict(ck['state_dict'])
        self.device = pick_device(device)
        self.net.eval().to(self.device)
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        self.is_vit = hasattr(self.net.backbone, 'blocks') and hasattr(self.net.backbone, 'num_prefix_tokens')
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ preprocessing
    def _prepare(self, image: Image.Image) -> torch.Tensor:
        """Notebook test transform: Resize(short side = size, bilinear) + CenterCrop(size)."""
        im = image.convert('RGB')
        w, h = im.size
        s = self.size / min(w, h)
        nw, nh = max(self.size, round(w * s)), max(self.size, round(h * s))
        if (nw, nh) != (w, h):
            im = im.resize((nw, nh), Image.BILINEAR)
        left, top = (nw - self.size) // 2, (nh - self.size) // 2
        im = im.crop((left, top, left + self.size, top + self.size))
        return torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1)

    def batch(self, images) -> torch.Tensor:
        x = torch.stack([self._prepare(im) for im in images]).to(self.device, non_blocking=True)
        return (x.float() / 255.0 - self.mean) / self.std

    # ------------------------------------------------------------------ inference
    def _probabilities(self, task: str, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if task == 'risk' and self.ordinal:
            gt = torch.sigmoid(logits)                      # P(> Low), P(> Medium)
            low, high = 1 - gt[:, 0], gt[:, 1]
            return torch.stack([low, (gt[:, 0] - gt[:, 1]).clamp(min=0), high], 1)
        return logits.softmax(1)

    @torch.no_grad()
    def predict(self, images, batch_size: int = 32) -> dict[str, np.ndarray]:
        """Class probabilities per task, one row per image."""
        out = {t: [] for t in self.tasks}
        with self.lock:
            for i in range(0, len(images), batch_size):
                x = self.batch(images[i:i + batch_size])
                with torch.autocast(device_type='cuda', enabled=self.device == 'cuda'):
                    logits = self.net(x)
                for t in self.tasks:
                    out[t].append(self._probabilities(t, logits[t]).cpu().numpy())
        return {t: np.concatenate(v) if v else np.zeros((0, HEAD_SIZES[t])) for t, v in out.items()}

    @torch.no_grad()
    def features(self, images, batch_size: int = 32) -> np.ndarray:
        """Pooled backbone features (the vector the heads read), one row per image."""
        out = []
        with self.lock:
            for i in range(0, len(images), batch_size):
                x = self.batch(images[i:i + batch_size])
                with torch.autocast(device_type='cuda', enabled=self.device == 'cuda'):
                    f = self.net.backbone.forward_head(self.net.backbone.forward_features(x), pre_logits=True)
                out.append(f.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.net.backbone.num_features), np.float32)

    def gradcam(self, image: Image.Image, task: str) -> tuple[np.ndarray, int]:
        """Grad-CAM heat-map in [0, 1] at the network input size, plus the predicted class."""
        store = {}
        with self.lock, torch.enable_grad():
            x = self.batch([image])
            if self.is_vit:
                def hook(_module, _inputs, output):
                    output.retain_grad()
                    store['a'] = output
                handle = self.net.backbone.blocks[-1].norm1.register_forward_hook(hook)
                try:
                    out = self.net(x)
                finally:
                    handle.remove()
            else:
                f = self.net.backbone.forward_features(x)
                f.retain_grad()
                store['a'] = f
                out = {t: hd(self.net.backbone.forward_head(f, pre_logits=True)) for t, hd in self.net.heads.items()}
            logits = out[task]
            if task == 'risk' and self.ordinal:
                pred = int((torch.sigmoid(logits) > 0.5).sum())
                score = logits.sum()
            else:
                pred = int(logits.argmax())
                score = logits[0, pred]
            self.net.zero_grad()
            score.backward()
            a, g = store['a'].detach()[0].float(), store['a'].grad[0].float()
            if self.is_vit:
                n = self.net.backbone.num_prefix_tokens
                a, g = a[n:], g[n:]
                side = int(math.sqrt(a.shape[0]))
                cam = F.relu((a * g.mean(0)).sum(-1)).reshape(side, side)
            else:
                cam = F.relu((a * g.mean((1, 2))[:, None, None]).sum(0))
            cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode='bilinear')[0, 0]
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), pred

    def labels(self, task: str, probabilities: np.ndarray) -> np.ndarray:
        """Class index per row, using the notebook's decision rule for the ordinal risk head."""
        if task == 'risk' and self.ordinal:
            return (1 - probabilities[:, 0] > 0.5).astype(int) + (probabilities[:, 2] > 0.5).astype(int)
        return probabilities.argmax(1)

    def describe(self) -> dict:
        return dict(runId=self.run_id, variant=self.variant, backbone=self.cfg['backbone'], inputSize=self.size,
                    tasks=list(self.tasks), device=self.device, file=self.path.name)
