# Dalkılıç capstone, final vision round, phase 10: linear probes on the frozen features (validation only). See vision/README.md.
"""Phase 10, stage 1: linear probes on frozen features (p10_features.py), in the study's rotation. Runs on the VM GPU.

Per feature file (backbone x view) and variant (pool / mean of patch tokens / both concatenated, each block L2-normed):
for rotation r, training = study photos of the three training folds (optionally + allowed reserve photos), each photo
twice (as is and mirrored); features standardised on the training rows; multinomial logistic regression with an L2
penalty (sklearn's parametrisation: C * sum of losses + |W|^2 / 2), fitted by L-BFGS on the GPU for every C of the
grid; C chosen per head on the validation fold (macro F1 of the mean of the two views; ties to the smaller C).
Only validation scores are computed. The test-fold probabilities at the chosen C are saved for a later, logged
checkpoint and are not scored here.

    python p10_probe.py FEATURE_DIR OUT_DIR [--reserve 0|1] [--only substr,substr]
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import EXP, scores  # noqa: E402
from p10_train import load_all  # noqa: E402

DEV = "cuda"
CS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def fit_lr(X, y, k, Cs, iters=500):
    """All C values at once: the problems are independent, so their sum is minimised jointly (each scaled by 1/C so
    that the terms have the same size: sum of losses + |W|^2 / (2C), the same minimiser as sklearn's form)."""
    n, d = X.shape
    c = torch.tensor(Cs, device=X.device, dtype=X.dtype).view(-1, 1, 1)
    W = torch.zeros(len(Cs), d, k, device=X.device, requires_grad=True)
    b = torch.zeros(len(Cs), 1, k, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-6,
                            tolerance_change=1e-9, history_size=30)
    yy = y.repeat(len(Cs))

    def closure():
        opt.zero_grad()
        z = torch.einsum("nd,cdk->cnk", X, W) + b
        loss = (F.cross_entropy(z.reshape(-1, k), yy, reduction="sum") + (0.5 * (W * W) / c).sum()) / n
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def l2n(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fdir")
    ap.add_argument("out")
    ap.add_argument("--reserve", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", default="pool,pm")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--concat", default="", help="name=fileA:variant+fileB:variant (a feature concatenation to probe)")
    a = ap.parse_args()
    global DEV
    DEV = a.device
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real, synth, reserve = load_all()
    rows = real + reserve
    nr = len(real)
    ids = [r["image_id"] for r in rows]
    fold = np.array([r["fold"] for r in real] + [-9] * len(reserve))
    gfold = np.array([-9] * nr + [r["gfold"] for r in reserve])
    Y = dict(element=np.array([int(r["element_index"]) for r in rows]),
             damage=np.array([int(r["damage_index"]) for r in rows]))
    K = dict(element=4, damage=3)

    def variants(path):
        z = np.load(path)
        pos = {u: i for i, u in enumerate(z["ids"])}
        sel = [pos[u] for u in ids]
        v = {"pool": (z["pool"][sel], z["pool_f"][sel])}
        if "mean" in z:
            v["mean"] = (z["mean"][sel], z["mean_f"][sel])
            v["pm"] = (np.concatenate([l2n(z["pool"][sel].astype(np.float32)), l2n(z["mean"][sel].astype(np.float32))], 1),
                       np.concatenate([l2n(z["pool_f"][sel].astype(np.float32)), l2n(z["mean_f"][sel].astype(np.float32))], 1))
        if "cls1" in z:          # RADIO summary = both CLS tokens
            v["cls01"] = (np.concatenate([l2n(z["pool"][sel].astype(np.float32)), l2n(z["cls1"][sel].astype(np.float32))], 1),
                          np.concatenate([l2n(z["pool_f"][sel].astype(np.float32)), l2n(z["cls1_f"][sel].astype(np.float32))], 1))
        return v

    jobs = []
    if a.concat:
        name, spec = a.concat.split("=")
        blocks = []
        for part in spec.split("+"):
            f, var = part.split(":")
            blocks.append(variants(Path(a.fdir) / f"{f}.npz")[var])
        jobs.append((name, "cat", (np.concatenate([l2n(b[0].astype(np.float32)) for b in blocks], 1),
                                   np.concatenate([l2n(b[1].astype(np.float32)) for b in blocks], 1))))
    else:
        for f in sorted(Path(a.fdir).glob("*.npz")):
            if a.only and not any(s in f.stem for s in a.only.split(",")):
                continue
            for var, xy in variants(f).items():
                if var not in a.variants.split(","):
                    continue
                jobs.append((f.stem, var, xy))
    suffix = "__res" if a.reserve else ""
    for stem, var, (X0, X1) in jobs:
        tag = f"{stem}__{var}{suffix}"
        if (out / f"{tag}.json").exists():
            continue
        t0 = time.time()
        X0 = torch.from_numpy(l2n(X0.astype(np.float32))).to(DEV)
        X1 = torch.from_numpy(l2n(X1.astype(np.float32))).to(DEV)
        res = dict(tag=tag, features=stem, variant=var, reserve=a.reserve, dim=int(X0.shape[1]), rotations=[])
        arrays = {}
        for r in range(5):
            vf, tf = (r + 1) % 5, r
            tr = np.where((fold >= 0) & (fold != vf) & (fold != tf))[0]
            if a.reserve:
                tr = np.concatenate([tr, np.where((gfold != -9) & (gfold != vf) & (gfold != tf))[0]])
            va, te = np.where(fold == vf)[0], np.where(fold == tf)[0]
            assert not set(tr) & (set(va) | set(te))
            held_groups = {real[i]["group"] for i in np.concatenate([va, te])}
            assert all(rows[i]["group"] not in held_groups for i in tr), "training photo shares a group with a held-out photo"
            ti = torch.from_numpy(tr).to(DEV)
            Xtr = torch.cat([X0[ti], X1[ti]])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            Xtr = (Xtr - mu) / sd
            Xv = [((X[torch.from_numpy(va).to(DEV)] - mu) / sd) for X in (X0, X1)]
            Xt = [((X[torch.from_numpy(te).to(DEV)] - mu) / sd) for X in (X0, X1)]
            rot = dict(rotation=r, n_train=len(tr), heads={})
            for h in ("element", "damage"):
                ytr = torch.from_numpy(np.concatenate([Y[h][tr], Y[h][tr]])).to(DEV)
                best, per_c = None, {}
                Ws, bs_ = fit_lr(Xtr, ytr, K[h], CS)
                for ci, C in enumerate(CS):
                    W, b = Ws[ci], bs_[ci]
                    pv = (torch.softmax(Xv[0] @ W + b, 1) + torch.softmax(Xv[1] @ W + b, 1)) / 2
                    s = scores(Y[h][va], pv.argmax(1).cpu().numpy(), K[h])["macro_f1"]
                    per_c[str(C)] = round(s, 4)
                    if best is None or s > best[0] + 1e-12:
                        pt = (torch.softmax(Xt[0] @ W + b, 1) + torch.softmax(Xt[1] @ W + b, 1)) / 2
                        best = (s, C, pv.cpu().numpy(), pt.cpu().numpy())
                rot["heads"][h] = dict(C=best[1], val_f1=round(best[0], 4), val_f1_per_C=per_c)
                arrays[f"r{r}_rv_{h}"] = best[2].astype(np.float32)
                arrays[f"r{r}_rt_{h}"] = best[3].astype(np.float32)
            arrays[f"r{r}_rv_ids"] = np.array([ids[i] for i in va])
            arrays[f"r{r}_rt_ids"] = np.array([ids[i] for i in te])
            rot["val_score"] = float(np.mean([rot["heads"][h]["val_f1"] for h in rot["heads"]]))
            res["rotations"].append(rot)
        for h in ("element", "damage"):
            v = [x["heads"][h]["val_f1"] for x in res["rotations"]]
            res[f"val_{h}_f1_mean"], res[f"val_{h}_f1_sd"] = float(np.mean(v)), float(np.std(v, ddof=1))
        res["val_score_mean"] = float(np.mean([x["val_score"] for x in res["rotations"]]))
        res["seconds"] = round(time.time() - t0, 1)
        np.savez_compressed(out / f"{tag}.npz", **arrays)
        json.dump(res, open(out / f"{tag}.json", "w"), indent=1)
        print(f"{tag:70s} val element {res['val_element_f1_mean']:.3f} damage {res['val_damage_f1_mean']:.3f} "
              f"({res['seconds']}s)", flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
