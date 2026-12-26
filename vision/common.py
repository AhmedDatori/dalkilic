# Dalkılıç capstone, final vision round, phases 3-10: shared backbones, photo cache, GPU augmentation and metrics (runs on the Colab VM). See vision/README.md.
"""Shared pieces for the clean-start study (runs on the Colab VM): models, photo cache, GPU augmentation, metrics.

Every model gets the same treatment: the whole photo squashed to a square (no centre crop), 224 x 224 input,
the model's own mean and std, bfloat16 autocast.
"""
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ELEMENTS = ["Wall", "Beam", "Slab", "Column"]
LEVELS = ["Low", "Medium", "High"]
ROOT = Path(os.environ.get("CV_ROOT", "/content"))
DATA = ROOT / "data"                     # images/<element>/<level>/<id>.webp and labels.csv
EXP = ROOT / "exp"
CACHE_SIDE = 384
INPUT = 224

# name -> (loader, id, licence)
MODELS = {
    "dinov2_s":     ("timm", "vit_small_patch14_reg4_dinov2.lvd142m", "Apache-2.0"),
    "dinov3_s":     ("timm", "vit_small_patch16_dinov3.lvd1689m", "DINOv3 licence"),
    "dinov3_splus": ("timm", "vit_small_plus_patch16_dinov3.lvd1689m", "DINOv3 licence"),
    "dinov3_cnxt_t": ("timm", "convnext_tiny.dinov3_lvd1689m", "DINOv3 licence"),
    "eupe_t":       ("timm", "vit_tiny_patch16_dinov3_qkvb.eupe_lvd1689m", "FAIR non-commercial research"),
    "eupe_s":       ("timm", "vit_small_patch16_dinov3_qkvb.eupe_lvd1689m", "FAIR non-commercial research"),
    "eupe_cnxt_t":  ("timm", "convnext_tiny.eupe_lvd1689m", "FAIR non-commercial research"),
    "siglino_30m":  ("siglino", "tiiuae/siglino-30M", "Apache-2.0"),
    "deit_s":       ("timm", "deit_small_patch16_224.fb_in1k", "Apache-2.0"),
    "deit_t":       ("timm", "deit_tiny_patch16_224.fb_in1k", "Apache-2.0"),
    "swin_t":       ("timm", "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", "MIT"),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- backbones
class TimmBackbone(nn.Module):
    def __init__(self, name, img_size=INPUT):
        super().__init__()
        import timm
        kw = dict(pretrained=True, num_classes=0)
        try:
            self.m = timm.create_model(name, img_size=img_size, **kw)
        except TypeError:
            self.m = timm.create_model(name, **kw)
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.mean, self.std = tuple(cfg["mean"]), tuple(cfg["std"])
        self.dim = self.m.num_features

    def forward(self, x):
        return self.m(x)


class SigLinoBackbone(nn.Module):
    """SigLino-30M trunk only (no teacher adapters), returning its own 384-d CLS feature.

    The official code uses FlexAttention; here the same attention is written with plain softmax and log-sum-exp
    (needed for the 'sink' scaling), which also allows training. check_siglino() compares it with the official forward.
    """

    def __init__(self, model_id="tiiuae/siglino-30M"):
        super().__init__()
        # transformers 5 builds remote-code models on the "meta" device, which this model's rotary tables do not
        # survive; so build it on the CPU and load the published weights directly.
        from huggingface_hub import hf_hub_download, list_repo_files
        from safetensors.torch import load_file
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        cls = get_class_from_dynamic_module("modeling_siglino.SigLinoModel", model_id)
        with torch.device("cpu"):
            full = cls(cfg)
        sd = {}
        for f in list_repo_files(model_id):
            if f.endswith(".safetensors"):
                sd.update(load_file(hf_hub_download(model_id, f)))
        res = full.load_state_dict(sd, strict=False)
        self.load_report = dict(missing=list(res.missing_keys), unexpected=list(res.unexpected_keys), n_tensors=len(sd))
        full = full.float()
        self.patch = full.patch_size
        self.R = 1 + full.n_storage_tokens
        self.img_projector = full.img_projector
        self.cls_token = full.cls_token
        self.storage_tokens = full.storage_tokens
        self.layers = full.layers
        self.norm = full.norm
        self.register_buffer("freqs_cis_golden", full.freqs_cis_golden.clone())
        self.mean, self.std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        self.dim = full.config.dim
        self.n_heads = full.config.n_heads
        self.head_dim = full.config.head_dim
        self._official = [full]           # kept outside the module tree for the check only
        self._rope = None

    @staticmethod
    def patchify(x, p):
        n, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).reshape(n, h // p, p, w // p, p, c).permute(0, 1, 3, 2, 4, 5)
        return x.reshape(n, (h // p) * (w // p), p * p * c)

    def rope(self, H, W, device):
        if self._rope is None or self._rope[0] != (H, W, device):
            hc = torch.arange(H, device=device).float()
            wc = torch.arange(W, device=device).float()
            xlim, ylim = (W / H) ** 0.5, (H / W) ** 0.5
            hn = -ylim + 2 * ylim * hc / max(H - 1, 1)
            wn = -xlim + 2 * xlim * wc / max(W - 1, 1)
            hg, wg = torch.meshgrid(hn, wn, indexing="ij")
            pos = torch.stack([hg.reshape(-1), wg.reshape(-1)], -1)                 # (L, 2)
            theta = torch.einsum("tp,hfp->thf", pos, self.freqs_cis_golden.float().to(device))
            self._rope = ((H, W, device), torch.cos(theta), torch.sin(theta))   # (L, heads, F)
        return self._rope[1], self._rope[2]

    def attn(self, a, x, cos, sin):
        b, s, _ = x.shape
        q = a.wq(x).view(b, s, self.n_heads, self.head_dim)
        k = a.wk(x).view(b, s, self.n_heads, self.head_dim)
        v = a.wv(x).view(b, s, self.n_heads, self.head_dim)
        q = F.rms_norm(q, (self.head_dim,))
        k = F.rms_norm(k, (self.head_dim,))

        def rot(t):  # temporal half: position 0 -> identity; spatial half: golden 2-D rotary on patch tokens only
            t1, t2 = t.float().chunk(2, dim=-1)
            reg, pt = t2[:, :self.R], t2[:, self.R:]
            re, im = pt[..., 0::2], pt[..., 1::2]
            c, s_ = cos.unsqueeze(0), sin.unsqueeze(0)
            out = torch.stack([re * c - im * s_, re * s_ + im * c], -1).flatten(-2)
            return torch.cat([t1, torch.cat([reg, out], 1)], -1)
        q, k = rot(q).transpose(1, 2), rot(k).transpose(1, 2)
        v = v.float().transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        lse = torch.logsumexp(scores, dim=-1)
        out = torch.softmax(scores, dim=-1) @ v
        out = out * torch.sigmoid(lse - a.sinks.float().view(1, -1, 1)).unsqueeze(-1)
        out = out.transpose(1, 2).reshape(b, s, -1).to(x.dtype)
        return a.wo(out)

    def forward(self, x):
        n, _, h, w = x.shape
        H, W = h // self.patch, w // self.patch
        tok = self.img_projector(self.patchify(x, self.patch))
        t = torch.cat([self.cls_token.expand(n, -1, -1), self.storage_tokens.expand(n, -1, -1), tok], 1)
        cos, sin = self.rope(H, W, x.device)
        for layer in self.layers:
            t = t + self.attn(layer.attention, F.rms_norm(t, (t.size(-1),)), cos, sin)
            t = t + layer.feed_forward(F.rms_norm(t, (t.size(-1),)))
        return self.norm(t)[:, 0]

    @torch.no_grad()
    def check(self, x):
        """Max abs difference and cosine between this forward and the official one (FlexAttention), in float32."""
        full = self._official[0].to(x.device).float().eval()
        p = self.patchify(x, self.patch)
        shapes = torch.tensor([[x.shape[2] // self.patch, x.shape[3] // self.patch]] * x.shape[0], device=x.device)
        res = {}
        for comp in (False, True):
            try:
                ref = full(pixel_values=p, spatial_shapes=shapes, compile=comp)["summary_features"]["siglino"]
                mine = self.forward(x)
                res[f"compile={comp}"] = dict(max_abs=float((ref - mine).abs().max()),
                                              cos_min=float(F.cosine_similarity(ref, mine).min()))
            except Exception as ex:
                res[f"compile={comp}"] = f"failed: {type(ex).__name__}: {str(ex)[:200]}"
        return res


def build_backbone(key, img_size=INPUT):
    kind, mid, _ = MODELS[key]
    if kind == "timm":
        return TimmBackbone(mid, img_size)
    return SigLinoBackbone(mid)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- photos
def read_labels():
    return list(csv.DictReader(open(DATA / "labels.csv")))


def load_cache(rows, side=CACHE_SIDE, name="real"):
    """All photos decoded once and squashed to side x side, uint8 (N, 3, side, side). Cached on disk as .npy."""
    from PIL import Image
    path = EXP / "cache" / f"{name}_{side}.npy"
    ids_path = EXP / "cache" / f"{name}_{side}_ids.json"
    if path.exists():
        ids = json.load(open(ids_path))
        arr = np.load(path, mmap_mode="r")
        pos = {u: i for i, u in enumerate(ids)}
        return np.ascontiguousarray(arr[[pos[r["image_id"]] for r in rows]])
    path.parent.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        im = Image.open(DATA / r["relative_path"]).convert("RGB").resize((side, side), Image.BICUBIC)
        return np.asarray(im).transpose(2, 0, 1)
    with ThreadPoolExecutor(8) as ex:
        arr = np.stack(list(ex.map(one, rows)))
    np.save(path, arr)
    json.dump([r["image_id"] for r in rows], open(ids_path, "w"))
    return arr


def normalise(x_uint8_or_float, mean, std):
    x = x_uint8_or_float.float()
    if x.max() > 1.5:
        x = x / 255.0
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def eval_view(xb, size=INPUT):
    """Cached square photo -> size x size (default 224), no augmentation."""
    return F.interpolate(xb.float() / 255.0, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


def train_view(xb, gen=None, size=INPUT):
    """GPU augmentation: random resized crop (scale 0.5-1, ratio 3/4-4/3), horizontal flip, mild colour jitter."""
    from torchvision.ops import roi_align
    n, _, s, _ = xb.shape
    dev = xb.device
    x = xb.float() / 255.0
    area = torch.empty(n, device=dev).uniform_(0.5, 1.0, generator=gen) * s * s
    logr = torch.empty(n, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3), generator=gen)
    r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(max=s)
    h = torch.sqrt(area / r).clamp(max=s)
    x0 = torch.rand(n, device=dev, generator=gen) * (s - w)
    y0 = torch.rand(n, device=dev, generator=gen) * (s - h)
    boxes = torch.stack([torch.arange(n, device=dev).float(), x0, y0, x0 + w, y0 + h], 1)
    x = roi_align(x, boxes, output_size=(size, size), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = torch.rand(n, device=dev, generator=gen) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    b = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.85, 1.15, generator=gen)
    c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.85, 1.15, generator=gen)
    sat = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.85, 1.15, generator=gen)
    x = x * b
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * c + mean
    grey = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:]).expand_as(x)
    x = (x - grey) * sat + grey
    return x.clamp(0, 1)


# ---------------------------------------------------------------- metrics (fixed before training)
def confusion(y, p, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (np.asarray(y), np.asarray(p)), 1)
    return m


def scores(y, p, k):
    m = confusion(y, p, k)
    tp = np.diag(m).astype(float)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return dict(acc=float(tp.sum() / max(m.sum(), 1)), macro_f1=float(f1.mean()), f1=f1.round(4).tolist(),
                recall=rec.round(4).tolist(), confusion=m.tolist())
