"""CrackNet v3 with its retrieval memory, for the robot's close-up (zoom) photos.

CrackNet v3 (AI detecting Cracks / scripts/crack_v3/v3train.py): DINOv2 ViT-L/14 with registers, frozen, adapted with
LoRA (rank 16); the element head reads a 224 px view of the whole photo, the risk head a 448 px view with
gated-attention pooling over the patch tokens (the attention map is returned as the "where it looked" overlay).
Retrieval memory: the k most similar labelled team training photos (frozen DINOv2-L embeddings) vote, blended into the
network's probabilities with the settings picked on validation (results/crack_v3/memory_settings.txt):
k=10, temperature 0.05, weight 0.35 for element and risk. One network (fold 0, seed 42); its memory holds the team
training photos outside fold 0, exactly the photos that network trained on.

Files (EQ_V3_DIR): weights/v3_L_s42_f0.pt, retrieval_feats.npz, table.csv.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ELEMENTS = ['wall', 'beam', 'slab', 'column']
RISKS = ['low', 'medium', 'high']
MEMORY = dict(k=10, temperature=0.05, a_el=0.35, a_rk=0.35)


class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def _add_lora(module, r):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRA(child, r))
        else:
            _add_lora(child, r)


class CrackNetV3(nn.Module):
    def __init__(self, backbone, r=16):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0, img_size=448, dynamic_img_size=True)
        for blk in self.backbone.blocks:
            _add_lora(blk, r)
        d, self.np_ = self.backbone.num_features, self.backbone.num_prefix_tokens
        self.el_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.0), nn.Linear(2 * d, 4))
        self.att_v, self.att_u, self.att_w = nn.Linear(d, 256), nn.Linear(d, 256), nn.Linear(256, 1)
        self.rk_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.0), nn.Linear(2 * d, 3))

    def forward(self, x224, x448):
        t = self.backbone.forward_features(x224)
        el = self.el_head(torch.cat([t[:, 0], t[:, self.np_:].mean(1)], 1))
        u = self.backbone.forward_features(x448)
        p = u[:, self.np_:]
        a = self.att_w(torch.tanh(self.att_v(p)) * torch.sigmoid(self.att_u(p))).squeeze(-1).softmax(1)
        rk = self.rk_head(torch.cat([u[:, 0], (a.unsqueeze(-1) * p).sum(1)], 1))
        return el, rk, a


class V3Classifier:
    """Element + visual risk for one close-up photo, with the memory vote and the risk attention map."""

    def __init__(self, folder: str | os.PathLike | None = None, fold: int = 0, device: str | None = None):
        import pandas as pd
        import timm
        folder = Path(folder or os.environ['EQ_V3_DIR'])
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        ck = torch.load(folder / 'weights' / f'v3_L_s42_f{fold}.pt', map_location='cpu', weights_only=False)
        self.cfg = ck['cfg']
        model = CrackNetV3(self.cfg['backbone'], self.cfg['rank'])
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in ck['state_dict'].items()}, strict=False)
        if unexpected:
            raise RuntimeError(f'unexpected v3 weights: {unexpected[:3]}')
        self.dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        self.model = model.eval().to(self.device, self.dtype)
        dc = timm.data.resolve_model_data_config(model.backbone)
        self.mean = torch.tensor(dc['mean']).view(1, 3, 1, 1).to(self.device, self.dtype)
        self.std = torch.tensor(dc['std']).view(1, 3, 1, 1).to(self.device, self.dtype)
        # memory: frozen DINOv2-L embeddings of the team training photos outside this fold
        table = pd.read_csv(folder / 'table.csv', keep_default_na=False).iloc[:6978]
        feats = np.load(folder / 'retrieval_feats.npz')['e'].astype(np.float32)
        keep = ((table.src == 'real') & (table.role == 'train') & (table.fold.astype(int) != fold)).values
        self.mem_e = torch.from_numpy(feats[keep]).to(self.device)
        self.mem_el = torch.from_numpy(table.el.values[keep].astype(int)).to(self.device)
        self.mem_rk = torch.from_numpy(table.rk.values[keep].astype(int)).to(self.device)
        self.embedder = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, num_classes=0,
                                          img_size=224).eval().to(self.device, self.dtype)
        self.variant = 'CrackNet v3 + memory (fold 0)'
        self.memory_size = int(keep.sum())

    def describe(self):
        return dict(variant=self.variant, backbone=self.cfg['backbone'], lora_rank=self.cfg['rank'], device=self.device,
                    memory=dict(photos=self.memory_size, **MEMORY))

    def _norm(self, im: Image.Image):
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device, self.dtype)
        return (x - self.mean) / self.std

    @staticmethod
    def _crop448(image: Image.Image):
        """Same as evaluation in training: shorter side to 448 (bicubic), centre crop 448."""
        w, h = image.size
        s = 448 / min(w, h)
        im = image.resize((max(448, round(w * s)), max(448, round(h * s))), Image.BICUBIC)
        l, t = (im.size[0] - 448) // 2, (im.size[1] - 448) // 2
        return im.crop((l, t, l + 448, t + 448))

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        t0 = time.perf_counter()
        crop = self._crop448(image.convert('RGB'))
        x448, x224 = self._norm(crop), self._norm(crop.resize((224, 224), Image.BICUBIC))
        el1, rk1, att = self.model(x224, x448)
        el2, rk2, _ = self.model(torch.flip(x224, dims=[3]), torch.flip(x448, dims=[3]))
        pe = ((el1.float().softmax(1) + el2.float().softmax(1)) / 2)[0]
        pr = ((rk1.float().softmax(1) + rk2.float().softmax(1)) / 2)[0]
        # memory vote (embedding: CLS at 224 px, averaged with the mirror, L2-normalised; same as retrieval_feats.py)
        e = (self.embedder(x224).float() + self.embedder(torch.flip(x224, dims=[3])).float()) / 2
        e = torch.nn.functional.normalize(e, dim=1)[0]
        sim = self.mem_e @ e
        top = sim.topk(min(MEMORY['k'], len(sim)))
        w = (top.values / MEMORY['temperature']).softmax(0)
        ve = torch.zeros(4, device=self.device).index_add_(0, self.mem_el[top.indices], w)
        vr = torch.zeros(3, device=self.device).index_add_(0, self.mem_rk[top.indices], w)
        pe_f = (1 - MEMORY['a_el']) * pe + MEMORY['a_el'] * ve
        pr_f = (1 - MEMORY['a_rk']) * pr + MEMORY['a_rk'] * vr
        n = int(math.isqrt(att.shape[1]))
        heat = att[0].float().reshape(n, n).cpu().numpy()
        heat = (heat - heat.min()) / max(1e-9, heat.max() - heat.min())
        return dict(element=pe_f.cpu().numpy(), risk=pr_f.cpu().numpy(), element_net=pe.cpu().numpy(), risk_net=pr.cpu().numpy(),
                    memory_element=ve.cpu().numpy(), memory_risk=vr.cpu().numpy(), memory_similarity=float(top.values[0]),
                    attention=heat, crop=crop, latency=time.perf_counter() - t0)
