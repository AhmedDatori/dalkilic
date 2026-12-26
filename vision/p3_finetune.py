# Dalkılıç capstone, final vision round, phase 3 (reused in phases 6-8): full fine-tuning, one run = model x heads x LR x rotation (Colab GPU). See vision/README.md.
"""Phase 3, regime C: full fine-tuning. One run = model x heads x backbone LR x rotation. Resumable (finished runs skipped).

Recipe (identical for every model): AdamW, weight decay 0.05, batch 32, 15 epochs, cosine schedule with 1 warm-up epoch,
label smoothing 0.1, head LR 1e-3, backbone LR 3e-5 or 1e-4, bfloat16 autocast, GPU augmentation (common.train_view).
After every epoch the validation and test folds are predicted and kept; the choice of LR and epoch is made later from the
validation score only (p4), and only then is the matching test prediction read.

    python p3_finetune.py --models a,b --heads element,both --lrs 3e-5,1e-4 --rotations 0,1,2,3,4 [--epochs 15] [--sync]
    [--input-size 224 --cache-side 384]   (phase 6 used --input-size 448 --cache-side 768 with FT_OUT set elsewhere)
"""
import argparse
import os
import csv
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE_SIDE, EXP, INPUT, build_backbone, eval_view, load_cache, log, n_params, normalise, read_labels, scores, train_view  # noqa: E402

OUT = Path(os.environ.get("FT_OUT", EXP / "04_finetune" / "runs"))
SPLIT = Path(os.environ.get("FT_SPLIT", EXP / "02_splits" / "split.csv"))
DRIVE = "gdrive:Projects/Crack Robot Test Bench/runs/clean_cv_v1/04_finetune/runs"


class Net(nn.Module):
    def __init__(self, key, heads, img_size=INPUT):
        super().__init__()
        self.bb = build_backbone(key, img_size)
        if hasattr(self.bb, "_official"):
            self.bb._official = []
        self.mean, self.std = self.bb.mean, self.bb.std
        self.heads = nn.ModuleDict()
        if heads in ("element", "both"):
            self.heads["element"] = nn.Linear(self.bb.dim, 4)
        if heads in ("damage", "both"):
            self.heads["damage"] = nn.Linear(self.bb.dim, 3)

    def forward(self, x):
        f = self.bb(normalise(x, self.mean, self.std))
        return {k: h(f.float()) for k, h in self.heads.items()}


def predict(net, cache, idx, bs=128, size=INPUT):
    net.eval()
    out = {k: [] for k in net.heads}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), bs):
            o = net(eval_view(cache[idx[i:i + bs]], size))
            for k in out:
                out[k].append(torch.softmax(o[k].float(), 1).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def run_one(key, heads, lr, rot, epochs, cache, rows, split, tag, size=INPUT):
    fold = np.array([split[r["image_id"]]["fold"] for r in rows])
    val_f, test_f = (rot + 1) % 5, rot
    tr = np.where((fold >= 0) & (fold != val_f) & (fold != test_f))[0]
    va = np.where(fold == val_f)[0]
    te = np.where(fold == test_f)[0]
    y_el = torch.tensor([int(r["element_index"]) for r in rows], device="cuda")
    y_dm = torch.tensor([int(r["damage_index"]) for r in rows], device="cuda")
    seed = 1000 + 17 * rot
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(key, heads, size).cuda()
    decay, no_decay = [], []
    for n_, p in net.bb.named_parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    hp = list(net.heads.parameters())
    opt = torch.optim.AdamW([dict(params=decay, lr=lr, weight_decay=0.05), dict(params=no_decay, lr=lr, weight_decay=0.0),
                             dict(params=hp, lr=1e-3, weight_decay=0.05)], betas=(0.9, 0.999))
    base = [g["lr"] for g in opt.param_groups]
    bs = 32
    steps_per_epoch = math.ceil(len(tr) / bs)
    total = steps_per_epoch * epochs
    warm = steps_per_epoch
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    hist = []
    val_probs, test_probs = [], []
    step = 0
    t_train = 0.0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        perm = rng.permutation(tr)
        loss_sum = 0.0
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i:i + bs]).cuda()
            frac = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * frac
            x = train_view(cache[b], gen, size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)
            loss = 0.0
            if "element" in o:
                loss = loss + F.cross_entropy(o["element"].float(), y_el[b], label_smoothing=0.1)
            if "damage" in o:
                loss = loss + F.cross_entropy(o["damage"].float(), y_dm[b], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += float(loss) * len(b)
        torch.cuda.synchronize()
        t_train += time.time() - t0
        pv, pt = predict(net, cache, va, size=size), predict(net, cache, te, size=size)
        h = dict(epoch=ep + 1, train_loss=round(loss_sum / len(tr), 4))
        for k in pv:
            yk = (y_el if k == "element" else y_dm)[torch.from_numpy(va).cuda()].cpu().numpy()
            s = scores(yk, pv[k].argmax(1), pv[k].shape[1])
            h[f"val_{k}_acc"], h[f"val_{k}_f1"] = round(s["acc"], 4), round(s["macro_f1"], 4)
        h["val_score"] = float(np.mean([h[f"val_{k}_f1"] for k in pv]))
        if not np.isfinite(h["train_loss"]):
            h["nan"] = True
        hist.append(h)
        val_probs.append(pv)
        test_probs.append(pt)
    # inference speed of the trained net
    x = eval_view(cache[te[:64]], size)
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
    res = dict(tag=tag, model=key, heads=heads, backbone_lr=lr, head_lr=1e-3, rotation=rot, epochs=epochs, seed=seed,
               n_train=len(tr), n_val=len(va), n_test=len(te), params_total=n_params(net), params_backbone=n_params(net.bb),
               train_seconds=round(t_train, 1), images_per_s_bs64_bf16=round(ips, 1), history=hist)
    if size != INPUT or cache.shape[-1] != CACHE_SIDE:   # extra fields only for non-default sizes (study files unchanged)
        res.update(input_size=size, cache_side=int(cache.shape[-1]))
    arrays = dict(val_idx=va, test_idx=te, val_ids=np.array([rows[i]["image_id"] for i in va]),
                  test_ids=np.array([rows[i]["image_id"] for i in te]))
    for k in val_probs[0]:
        arrays[f"val_{k}"] = np.stack([v[k] for v in val_probs]).astype(np.float16)    # (epochs, n_val, classes)
        arrays[f"test_{k}"] = np.stack([v[k] for v in test_probs]).astype(np.float16)
    del net, opt
    torch.cuda.empty_cache()
    return res, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--heads", default="element,both")
    ap.add_argument("--lrs", default="3e-5,1e-4")
    ap.add_argument("--rotations", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--sync", action="store_true", help="copy each finished model's runs to Drive (single tar file)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--input-size", type=int, default=INPUT)
    ap.add_argument("--cache-side", type=int, default=CACHE_SIDE)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    split = {r["image_id"]: dict(fold=int(r["fold"]), role=r["role"]) for r in csv.DictReader(open(SPLIT))}
    rows = [r for r in read_labels() if split[r["image_id"]]["role"] == "subset"]
    cache = torch.from_numpy(load_cache(rows, side=a.cache_side)).cuda()
    log("subset", len(rows), "cache", tuple(cache.shape))
    for key in a.models.split(","):
        for heads in a.heads.split(","):
            for lr in [float(v) for v in a.lrs.split(",")]:
                for rot in [int(v) for v in a.rotations.split(",")]:
                    tag = f"{key}__{heads}__lr{lr:g}__r{rot}{a.suffix}"
                    if (OUT / f"{tag}.json").exists():
                        continue
                    try:
                        t = time.time()
                        res, arrays = run_one(key, heads, lr, rot, a.epochs, cache, rows, split, tag, a.input_size)
                        np.savez_compressed(OUT / f"{tag}.npz", **arrays)
                        json.dump(res, open(OUT / f"{tag}.json", "w"), indent=1)
                        best = max(res["history"], key=lambda h: h["val_score"])
                        log(tag, f"{time.time() - t:.0f}s", "best val", round(best["val_score"], 4), "at epoch", best["epoch"])
                    except Exception:
                        log("FAILED", tag, traceback.format_exc()[-1500:])
                        json.dump(dict(tag=tag, error=traceback.format_exc()[-3000:]), open(OUT / f"{tag}.failed.json", "w"))
                        torch.cuda.empty_cache()
        if a.sync:
            tarf = f"/content/ft_{key}{a.suffix}.tar"
            subprocess.run(f"tar cf {tarf} -C {OUT} $(cd {OUT} && ls | grep '^{key}__') && "
                           f"rclone copy {tarf} '{DRIVE}/../tars/' -q", shell=True)
            log("synced", key)
    log("FINETUNE_DONE", a.models)


if __name__ == "__main__":
    main()
