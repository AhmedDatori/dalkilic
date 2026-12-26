# Dalkılıç capstone, final vision round, phase 10: fine-tuning arms (large backbones, distillation, the team's two architecture ideas) (Colab GPU). See vision/README.md.
"""Phase 10: fine-tuning arms for the push towards 85 / 70, in the study's five-fold rotation. Runs on the Colab VM.

With every option at its default this is exactly the study's run (p7_synth_cv.py, arm `real`): DINOv3 ViT-S/16, two
linear heads on the CLS feature, 224 px, AdamW, weight decay 0.05, batch 32, 15 epochs, cosine with 1 warm-up epoch,
label smoothing 0.1, head LR 1e-3, bfloat16 autocast, the same GPU augmentation and seeds; the first check of phase 10
is that it repeats phase 7's real__lr3e-05__r0 run.

Index space: the 1,704 study photos (study order) | the 4,008 synthetic images | the 604 reserve photos.
In rotation r: test = study photos of fold r, validation = study photos of fold r+1; training = study photos of the
other three folds, plus (options) the synthetic images of those folds and the reserve photos whose scene group has no
study photo in fold r or r+1. Reserve photos never enter validation or test. Leak checks are asserted in indices().

Per epoch the validation photos (rv) and the test photos (rt) are predicted, each also mirrored (rv_f, rt_f), and the
probabilities kept. Only validation scores are computed here; test sets are scored later, at a logged checkpoint.

    python p10_train.py --arm NAME [options] --lrs 3e-5,1e-4 --rotations 0,1,2,3,4 [--shard i/n]
"""
import argparse
import copy
import csv
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, EXP, INPUT, eval_view, load_cache, log, n_params, normalise, read_labels, scores, train_view  # noqa: E402
from p7_synth_cv import load_rows  # noqa: E402

OUT = Path(os.environ.get("P10_OUT", EXP / "10_push" / "runs"))
SPLIT = Path(os.environ.get("FT_SPLIT", EXP / "02_splits" / "split.csv"))
TIMM = {"dinov3_s": "vit_small_patch16_dinov3.lvd1689m", "dinov3_splus": "vit_small_plus_patch16_dinov3.lvd1689m",
        "dinov3_b": "vit_base_patch16_dinov3.lvd1689m", "dinov3_l": "vit_large_patch16_dinov3.lvd1689m",
        "dinov3_hplus": "vit_huge_plus_patch16_dinov3.lvd1689m", "dinov3_cnxt_t": "convnext_tiny.dinov3_lvd1689m",
        "dinov3_cnxt_b": "convnext_base.dinov3_lvd1689m", "dinov3_cnxt_l": "convnext_large.dinov3_lvd1689m"}


# ---------------------------------------------------------------- data
def load_all():
    real, synth = load_rows()
    split = {r["image_id"]: r for r in csv.DictReader(open(SPLIT))}
    gfold = {}
    for r in real:
        g = split[r["image_id"]]["group"]
        assert gfold.setdefault(g, r["fold"]) == r["fold"], "a group crosses folds"
    lab = {r["image_id"]: r for r in read_labels()}
    reserve = []
    for u, s in split.items():
        if s["role"] != "reserve":
            continue
        r = dict(lab[u])
        assert (r["element_index"], r["damage_index"]) == (s["element_index"], s["damage_index"])
        r["group"] = s["group"]
        r["gfold"] = gfold.get(s["group"], -1)       # -1: no study photo in its group, may train in every rotation
        reserve.append(r)
    assert len(reserve) == 604, len(reserve)
    for r in real:
        r["group"] = split[r["image_id"]]["group"]
    return real, synth, reserve


def indices(rot, real, synth, reserve, use_synth=False, use_reserve=False, synth_per_class=0):
    val_f, test_f = (rot + 1) % 5, rot
    nr, ns = len(real), len(synth)
    rf = np.array([r["fold"] for r in real])
    sf = np.array([r["fold"] for r in synth])
    ev = dict(rv=np.where(rf == val_f)[0], rt=np.where(rf == test_f)[0])
    tr = [np.where((rf >= 0) & (rf != val_f) & (rf != test_f))[0]]
    if use_synth:
        pool = nr + np.where((sf != val_f) & (sf != test_f))[0]
        if synth_per_class > 0:     # a class-balanced random subset of the allowed synthetic images (seeded per rotation)
            cs = np.array([int(r["element_index"]) * 3 + int(r["damage_index"]) for r in synth])[pool - nr]
            rs = np.random.default_rng(7100 + rot)
            pool = np.sort(np.concatenate([rs.choice(pool[cs == c], min(synth_per_class, int((cs == c).sum())), replace=False)
                                           for c in range(12)]))
        tr.append(pool)
    if use_reserve:
        gf = np.array([r["gfold"] for r in reserve])
        tr.append(nr + ns + np.where((gf != val_f) & (gf != test_f))[0])
    tr = np.concatenate(tr)
    # leak checks
    held = np.concatenate(list(ev.values()))
    assert len(set(held.tolist())) == len(held) and not set(held.tolist()) & set(tr.tolist()), "training image in an evaluation set"
    assert held.max() < nr, "evaluation set outside the study photos"
    fold_of = {r["image_id"]: r["fold"] for r in real}
    held_groups = {real[i]["group"] for i in held}
    for i in tr.tolist():
        if i < nr:
            assert real[i]["fold"] not in (val_f, test_f) and real[i]["group"] not in held_groups
        elif i < nr + ns:
            assert all(fold_of[u] not in (val_f, test_f) for u in synth[i - nr]["ref_ids"].split("|")), i
        else:
            assert reserve[i - nr - ns]["group"] not in held_groups, ("reserve photo shares a group with a held-out photo", i)
    return tr, ev


# ---------------------------------------------------------------- network
class AttnPool(nn.Module):
    """'Attention after DINO': one learned query attends over all output tokens (CLS, registers, patches)."""

    def __init__(self, d, heads):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.q, std=0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, t):
        o, _ = self.attn(self.q.expand(len(t), -1, -1).to(t.dtype), t, t, need_weights=False)
        return self.norm(o[:, 0])


class CNNPatch(nn.Module):
    """'CNN before DINO': a small CNN on the photo (stride 16 = one cell per patch) whose features are added to the patch
    embeddings before the first transformer block. The last projection starts at zero, so training starts from the
    pretrained DINO exactly and the CNN only adds what helps."""

    def __init__(self, d, patch=16):
        super().__init__()
        ch, layers, c0 = [32, 64, 128, 256], [], 3
        for c in ch[: int(math.log2(patch))]:
            layers += [nn.Conv2d(c0, c, 3, 2, 1), nn.BatchNorm2d(c), nn.GELU()]
            c0 = c
        self.body = nn.Sequential(*layers)
        self.proj = nn.Conv2d(c0, d, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.proj(self.body(x))           # (B, d, H/16, W/16)


class P10Net(nn.Module):
    def __init__(self, a):
        super().__init__()
        import timm
        name = TIMM.get(a.backbone, a.backbone)
        kw = dict(pretrained=True, num_classes=0)
        if a.drop_path > 0:
            kw["drop_path_rate"] = a.drop_path
        try:
            self.m = timm.create_model(name, img_size=a.size, **kw)
        except TypeError:
            self.m = timm.create_model(name, **kw)
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.mean, self.std = tuple(cfg["mean"]), tuple(cfg["std"])
        d = self.m.num_features
        self.head_kind = a.head
        self.heads = nn.ModuleDict()
        if a.head == "joint":
            self.heads["joint"] = nn.Linear(d, 12)
        else:
            fd = 2 * d if a.head == "attn" else d
            self.heads["element"] = nn.Linear(fd, 4)     # same creation order as p3_finetune.Net: element, then damage
            self.heads["damage"] = nn.Linear(fd, 3)
        self.extra = nn.ModuleDict()
        if a.head == "attn":
            self.extra["pool"] = AttnPool(d, max(1, d // 64))
        if a.cnn:
            self.extra["cnn"] = CNNPatch(d)
            self._img = None
            self.m.patch_embed.register_forward_hook(self._add_cnn)
        if a.grad_ckpt:
            self.m.set_grad_checkpointing(True)
        if a.freeze_blocks > 0:      # patch embedding and the first N transformer blocks stay as pretrained
            frozen = [self.m.patch_embed] + list(self.m.blocks[: a.freeze_blocks])
            for mod in frozen:
                for p_ in mod.parameters():
                    p_.requires_grad_(False)
            for n_, p_ in self.m.named_parameters():
                if n_.startswith(("cls_token", "reg_token", "pos_embed")):
                    p_.requires_grad_(False)

    def _add_cnn(self, mod, inp, out):
        c = self.extra["cnn"](inp[0])                                  # (B, d, h, w)
        if out.ndim == 4 and out.shape[-1] == c.shape[1]:             # (B, h, w, d)
            return out + c.permute(0, 2, 3, 1).to(out.dtype)
        if out.ndim == 3:                                              # (B, h*w, d)
            return out + c.flatten(2).transpose(1, 2).to(out.dtype)
        return out + c.to(out.dtype)                                   # (B, d, h, w)

    def forward(self, x):
        x = normalise(x, self.mean, self.std)
        if self.head_kind == "attn":
            t = self.m.forward_features(x)
            f = torch.cat([self.m.forward_head(t, pre_logits=True), self.extra["pool"](t)], 1)
        else:
            f = self.m(x)
        o = {k: h(f.float()) for k, h in self.heads.items()}
        if "joint" in o:      # marginal log-probabilities of the 12-way head (element-major: class = 3*element + level)
            lp = F.log_softmax(o["joint"], 1).view(-1, 4, 3)
            o["element"], o["damage"] = torch.logsumexp(lp, 2), torch.logsumexp(lp, 1)
        return o


def fetch(cache, idx):
    """Photos idx of the cache as a GPU tensor (the cache may live on the GPU, as in the study, or in CPU memory)."""
    if cache.is_cuda:
        return cache[idx]
    if torch.is_tensor(idx):
        idx = idx.cpu()
    return cache[idx].cuda(non_blocking=True)


def predict(net, cache, idx, flip=False, bs=128, size=INPUT):
    net.eval()
    out = {"element": [], "damage": []}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), bs):
            x = eval_view(fetch(cache, idx[i:i + bs]), size)
            o = net(x.flip(3) if flip else x)
            for k in out:
                out[k].append(torch.softmax(o[k].float(), 1).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


# ---------------------------------------------------------------- losses
def soft_targets(y, k, ls, ordinal=0.0):
    """Label smoothing, optionally ordinal: the mass `ordinal` goes to the neighbouring levels (damage only)."""
    t = torch.full((len(y), k), ls / k, device=y.device)
    t.scatter_(1, y.view(-1, 1), 1 - ls + ls / k)
    if ordinal > 0:
        o = torch.zeros_like(t)
        for d in (-1, 1):
            nb = (y + d).clamp(0, k - 1)
            ok = (y + d >= 0) & (y + d < k)
            o[ok, nb[ok]] += 1.0
        o = o / o.sum(1, keepdim=True).clamp(min=1)
        t = (1 - ordinal) * t + ordinal * o
    return t


def head_loss(logits, y, k, a, ordinal=0.0, target=None):
    if target is None:
        if a.loss == "ce" and ordinal == 0 and a.mix_alpha == 0:
            return F.cross_entropy(logits.float(), y, label_smoothing=a.ls)
        target = soft_targets(y, k, a.ls, ordinal)
    lp = F.log_softmax(logits.float(), 1)
    if a.loss == "gce":          # generalised cross-entropy (Zhang & Sabuncu 2018), robust to label noise
        p = (lp.exp() * target).sum(1).clamp(min=1e-6)
        return ((1 - p ** a.gce_q) / a.gce_q).mean()
    ce = -(target * lp).sum(1).mean()
    if a.loss == "sce":          # symmetric cross-entropy (Wang et al. 2019): CE + reverse CE
        rce = -(lp.exp() * torch.log(target.clamp(min=1e-4))).sum(1).mean()
        return ce + a.sce_beta * rce
    return ce


# ---------------------------------------------------------------- one run
def make_opt(net, a, lr):
    hp = list(net.heads.parameters()) + list(net.extra.parameters())
    if a.llrd >= 1.0:
        decay, no_decay = [], []
        for n_, p in net.m.named_parameters():
            if p.requires_grad:
                (decay if p.ndim >= 2 else no_decay).append(p)
        groups = [dict(params=decay, lr=lr, weight_decay=a.wd), dict(params=no_decay, lr=lr, weight_decay=0.0)]
    else:
        from timm.optim import param_groups_layer_decay
        nwd = net.m.no_weight_decay() if hasattr(net.m, "no_weight_decay") else ()
        groups = param_groups_layer_decay(net.m, weight_decay=a.wd, no_weight_decay_list=nwd, layer_decay=a.llrd)
        for g in groups:
            g["lr"] = lr * g.pop("lr_scale", 1.0)
            g["params"] = [p for p in g["params"] if p.requires_grad]
        groups = [g for g in groups if g["params"]]
    groups.append(dict(params=hp, lr=a.head_lr, weight_decay=a.wd))
    return torch.optim.AdamW(groups, betas=(0.9, 0.999))


def run_one(a, lr, rot, cache, y_el, y_dm, ids, tr, ev, tag, soft=None):
    seed = 1000 + 17 * rot + a.seed_offset
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = P10Net(a).cuda()
    opt = make_opt(net, a, lr)
    base = [g["lr"] for g in opt.param_groups]
    ema = copy.deepcopy(net).eval() if a.ema > 0 else None
    bs = a.bs
    epoch_len = len(tr)
    steps_per_epoch = math.ceil(epoch_len / bs)
    total = steps_per_epoch * a.epochs
    warm = steps_per_epoch * a.warmup
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    cls_tr = (y_el * 3 + y_dm)[torch.from_numpy(tr).cuda()].cpu().numpy()
    if a.sampler == "balanced":      # each of the 12 classes equally likely, photos drawn with replacement
        w = 1.0 / np.bincount(cls_tr, minlength=12)[cls_tr]
        w = w / w.sum()
    hist, probs = [], {k: [] for k in ("rv", "rv_f", "rt", "rt_f")}
    trp = []         # (option) probabilities of the training photos per epoch, as is + mirrored: teacher soft labels
    eprobs = {k: [] for k in probs} if ema is not None else None
    step, t_train, t_all = 0, 0.0, time.time()
    for ep in range(a.epochs):
        net.train()
        t0 = time.time()
        perm = rng.permutation(tr) if a.sampler == "none" else rng.choice(tr, epoch_len, replace=True, p=w)
        loss_sum = 0.0
        for i in range(0, len(perm), bs):
            bi = perm[i:i + bs]
            b = torch.from_numpy(bi).cuda()
            frac = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * frac
            x = train_view(fetch(cache, b), gen, a.size)
            te_el = te_dm = None
            if soft is not None:     # distillation: teacher probabilities mixed with the label
                pe, pd = soft
                te_el = (1 - a.distill) * soft_targets(y_el[b], 4, a.ls) + a.distill * pe[b]
                te_dm = (1 - a.distill) * soft_targets(y_dm[b], 3, a.ls, a.ordinal) + a.distill * pd[b]
            if a.mix_alpha > 0 and float(torch.rand(1, generator=gen, device="cuda")) < a.mix_prob:
                lam = float(np.random.default_rng(seed + step).beta(a.mix_alpha, a.mix_alpha))
                j = torch.randperm(len(b), device="cuda", generator=gen)
                x = lam * x + (1 - lam) * x[j]
                te_el = (te_el if te_el is not None else soft_targets(y_el[b], 4, a.ls))
                te_dm = (te_dm if te_dm is not None else soft_targets(y_dm[b], 3, a.ls, a.ordinal))
                te_el, te_dm = lam * te_el + (1 - lam) * te_el[j], lam * te_dm + (1 - lam) * te_dm[j]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)
            if a.head == "joint":
                yj = y_el[b] * 3 + y_dm[b]
                tj = None
                if te_el is not None:
                    tj = (te_el.unsqueeze(2) * te_dm.unsqueeze(1)).reshape(-1, 12)
                loss = head_loss(o["joint"], yj, 12, a, target=tj)
            else:
                loss = head_loss(o["element"], y_el[b], 4, a, target=te_el)
                loss = loss + a.dm_weight * head_loss(o["damage"], y_dm[b], 3, a, ordinal=a.ordinal, target=te_dm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for pe_, pn_ in zip(ema.parameters(), net.parameters()):
                        pe_.lerp_(pn_, 1 - a.ema)
                    for be_, bn_ in zip(ema.buffers(), net.buffers()):
                        be_.copy_(bn_)
            step += 1
            loss_sum += float(loss.detach()) * len(b)
        torch.cuda.synchronize()
        t_train += time.time() - t0
        h = dict(epoch=ep + 1, train_loss=round(loss_sum / epoch_len, 4))
        for model_, store, pre in ((net, probs, ""), (ema, eprobs, "ema_")):
            if model_ is None:
                continue
            for k in ("rv", "rt"):
                p, pf = predict(model_, cache, ev[k], size=a.size), predict(model_, cache, ev[k], True, size=a.size)
                store[k].append(p)
                store[k + "_f"].append(pf)
                if k != "rv":
                    continue                          # test sets are not scored here
                for view, pp in (("", p), ("tta_", {q: (p[q] + pf[q]) / 2 for q in p})):
                    f1 = []
                    for head, y in (("element", y_el), ("damage", y_dm)):
                        yk = y[torch.from_numpy(ev["rv"]).cuda()].cpu().numpy()
                        s = scores(yk, pp[head].argmax(1), pp[head].shape[1])
                        h[f"{pre}{view}rv_{head}_f1"] = round(s["macro_f1"], 4)
                        f1.append(s["macro_f1"])
                    h[f"{pre}{view}rv_score"] = float(np.mean(f1))
        if a.save_train_probs:
            p, pf = predict(net, cache, tr, size=a.size), predict(net, cache, tr, True, size=a.size)
            trp.append({q: (p[q] + pf[q]) / 2 for q in p})
        if not np.isfinite(h["train_loss"]):
            h["nan"] = True
        hist.append(h)
        log(f"{tag} epoch {ep + 1} loss {h['train_loss']} rv {h['rv_score']:.4f} tta {h['tta_rv_score']:.4f} "
            f"({time.time() - t0:.0f}s)")
        if a.stop_epoch and ep + 1 >= a.stop_epoch:      # final models: cosine schedule of a.epochs, stopped here
            break
    # speed of the trained net: photos per second, batch 64, bf16, one view
    x = eval_view(fetch(cache, ev["rt"][:64]), a.size)
    net.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            net(x)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(10):
            net(x)
        torch.cuda.synchronize()
    ips = 640 / (time.time() - t)
    cfg = {k: v for k, v in vars(a).items() if k not in ("lrs", "rotations", "shard")}
    res = dict(tag=tag, arm=a.arm, config=cfg, backbone_lr=lr, rotation=rot, seed=seed, n_train=len(tr),
               train_per_class=np.bincount(cls_tr, minlength=12).tolist(), steps_per_epoch=steps_per_epoch,
               n_eval={k: len(v) for k, v in ev.items()}, params_total=n_params(net), params_backbone=n_params(net.m),
               train_seconds=round(t_train, 1), run_seconds=round(time.time() - t_all, 1),
               photos_per_s_bs64_bf16=round(ips, 1), gpu=torch.cuda.get_device_name(0), history=hist)
    arrays = dict(train_ids=np.array([ids[i] for i in tr]))
    for k in ("rv", "rt"):
        arrays[f"{k}_ids"] = np.array([ids[i] for i in ev[k]])
    for store, pre in ((probs, ""), (eprobs, "ema_")):
        if store is None:
            continue
        for k, v in store.items():
            for head in ("element", "damage"):
                arrays[f"{pre}{k}_{head}"] = np.stack([e[head] for e in v]).astype(np.float16)   # (epochs, n, classes)
    if trp:
        for head in ("element", "damage"):
            arrays[f"tr_{head}"] = np.stack([e[head] for e in trp]).astype(np.float16)
    if a.save_model:
        torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, OUT / f"{tag}.pt")
    del net, opt, ema
    torch.cuda.empty_cache()
    return res, arrays


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--backbone", default="dinov3_s")
    ap.add_argument("--size", type=int, default=INPUT)
    ap.add_argument("--cache-side", type=int, default=384)
    ap.add_argument("--head", choices=("lin", "attn", "joint"), default="lin")
    ap.add_argument("--cnn", type=int, default=0)
    ap.add_argument("--lrs", default="3e-5,1e-4")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--llrd", type=float, default=1.0, help="layer-wise LR decay; 1 = off")
    ap.add_argument("--drop-path", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--ls", type=float, default=0.1)
    ap.add_argument("--loss", choices=("ce", "gce", "sce"), default="ce")
    ap.add_argument("--gce-q", type=float, default=0.7)
    ap.add_argument("--sce-beta", type=float, default=1.0)
    ap.add_argument("--ordinal", type=float, default=0.0)
    ap.add_argument("--dm-weight", type=float, default=1.0)
    ap.add_argument("--mix-alpha", type=float, default=0.0)
    ap.add_argument("--mix-prob", type=float, default=0.5)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--synth", type=int, default=0)
    ap.add_argument("--reserve", type=int, default=0)
    ap.add_argument("--synth-per-class", type=int, default=0)
    ap.add_argument("--sampler", choices=("none", "balanced"), default="none")
    ap.add_argument("--grad-ckpt", type=int, default=0)
    ap.add_argument("--cpu-cache", type=int, default=0, help="keep the photo cache in CPU memory (saves GPU memory)")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--teacher", default="", help="distillation: folder of teacher soft labels per rotation (soft_r{rot}.npz)")
    ap.add_argument("--distill", type=float, default=0.0)
    ap.add_argument("--save-model", type=int, default=0)
    ap.add_argument("--save-train-probs", type=int, default=0)
    ap.add_argument("--freeze-blocks", type=int, default=0)
    ap.add_argument("--stop-epoch", type=int, default=0)
    ap.add_argument("--rotations", default="0,1,2,3,4")
    ap.add_argument("--shard", default="0/1")
    return ap


def main():
    a = parser().parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    real, synth, reserve = load_all()
    t = time.time()
    parts = [load_cache(real, side=a.cache_side, name="p7_real")]
    parts.append(load_cache(synth, side=a.cache_side, name="p7_synth") if a.synth else
                 np.zeros((len(synth), 3, 1, 1), np.uint8))
    parts.append(load_cache(reserve, side=a.cache_side, name="p10_reserve") if a.reserve else
                 np.zeros((len(reserve), 3, 1, 1), np.uint8))
    if not (a.synth and a.reserve):          # unused parts are left out of the GPU copy (index space unchanged)
        side = parts[0].shape[-1]
        parts = [p if p.shape[-1] == side else None for p in parts]
    log("caches", [None if p is None else p.shape for p in parts], f"{time.time() - t:.0f}s")
    rows = real + synth + reserve
    ids = [r["image_id"] for r in rows]
    assert len(set(ids)) == len(ids)
    n_all = len(rows)
    side = parts[0].shape[-1]
    dev = "cpu" if a.cpu_cache else "cuda"
    cache = torch.zeros((n_all, 3, side, side), dtype=torch.uint8, device=dev) if (a.synth or a.reserve) else None
    if cache is None:
        cache = torch.from_numpy(parts[0]).to(dev)       # study photos only: same tensor as the study's runs
    else:
        o = 0
        for p, n in zip(parts, (len(real), len(synth), len(reserve))):
            if p is not None:
                cache[o:o + n] = torch.from_numpy(p).to(dev)
            o += n
    y_el = torch.tensor([int(r["element_index"]) for r in rows], device="cuda")
    y_dm = torch.tensor([int(r["damage_index"]) for r in rows], device="cuda")
    si, sn = (int(v) for v in a.shard.split("/"))
    todo = [(rot, lr) for rot in [int(v) for v in a.rotations.split(",")] for lr in [float(v) for v in a.lrs.split(",")]]
    todo = [t_ for k, t_ in enumerate(todo) if k % sn == si]
    log("arm", a.arm, "runs for this shard", len(todo))
    for rot, lr in todo:
        tag = f"{a.arm}__lr{lr:g}__r{rot}"
        if (OUT / f"{tag}.json").exists():
            continue
        try:
            t = time.time()
            tr, ev = indices(rot, real, synth, reserve, bool(a.synth), bool(a.reserve), a.synth_per_class)
            soft = None
            if a.teacher:
                z = np.load(Path(a.teacher) / f"soft_r{rot}.npz")
                pos = {u: i for i, u in enumerate(ids)}
                pe = torch.zeros((n_all, 4), device="cuda")
                pd = torch.zeros((n_all, 3), device="cuda")
                tid = [str(u) for u in z["ids"]]
                assert set(ids[i] for i in tr) <= set(tid), "teacher has no soft label for a training photo"
                held = {ids[i] for k in ev for i in ev[k]}
                assert not held & set(tid), "teacher soft labels include a held-out photo"
                ix = torch.tensor([pos[u] for u in tid], device="cuda")
                pe[ix] = torch.from_numpy(z["element"].astype(np.float32)).cuda()
                pd[ix] = torch.from_numpy(z["damage"].astype(np.float32)).cuda()
                soft = (pe, pd)
            res, arrays = run_one(a, lr, rot, cache, y_el, y_dm, ids, tr, ev, tag, soft)
            np.savez_compressed(OUT / f"{tag}.npz", **arrays)
            json.dump(res, open(OUT / f"{tag}.json.tmp", "w"), indent=1)
            os.replace(OUT / f"{tag}.json.tmp", OUT / f"{tag}.json")
            best = max(res["history"], key=lambda h: h["rv_score"])
            log(tag, f"{time.time() - t:.0f}s", "n_train", len(tr), "best rv", round(best["rv_score"], 4), "at epoch",
                best["epoch"], "loss", res["history"][0]["train_loss"], "->", res["history"][-1]["train_loss"])
        except Exception:
            log("FAILED", tag, traceback.format_exc()[-1500:])
            json.dump(dict(tag=tag, error=traceback.format_exc()[-3000:]), open(OUT / f"{tag}.failed.json", "w"))
            torch.cuda.empty_cache()
    log("P10_DONE", a.arm, a.shard)


if __name__ == "__main__":
    main()
