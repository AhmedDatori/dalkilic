# Dalkılıç capstone, final vision round, phase 7 (reused in phase 8): five-fold runs on synthetic / real / mixed training sets (Colab GPU). See vision/README.md.
"""Phase 7: models trained on the synthetic images alone, in the study's five-fold rotation. Runs on the Colab VM.

One run = arm x backbone LR x rotation, with the study's recipe unchanged (p3_finetune.run_one: DINOv3 ViT-S/16, both
heads, 224 px, AdamW, weight decay 0.05, batch 32, 15 epochs, cosine schedule with 1 warm-up epoch, label smoothing
0.1, head LR 1e-3, bfloat16 autocast, the same GPU augmentation, seed 1000 + 17 x rotation). Only the training images
change:

  synth   all synthetic images whose reference photos lie in the three training folds
  synthm  the same pool, cut at random to the number of real training photos per class (same amount of data as real)
  real    the real photos of the three training folds: the study's own runs, repeated here so that the script is
          checked against the study and a real-trained model can be tested on the synthetic images too
  mix     phase 8 (not among the default arms): the real photos and the synthetic images of the three training folds
          together, as one training set

A synthetic image belongs to the fold of the four real photos it was made from, so in rotation r no training image,
real or synthetic, comes from a scene of the test fold r or of the validation fold r+1 (asserted below).

After every epoch four sets are predicted and kept: rv real validation, sv synthetic validation, rt real test,
st synthetic test. Only the validation scores go into the run's history. The choice of LR and epoch is made later
from validation only (p7_analyze.py), and only then is the matching test prediction read.

    python p7_synth_cv.py --build-cache
    python p7_synth_cv.py [--arms synth,synthm,real] [--lrs 3e-5,1e-4] [--rotations 0,1,2,3,4] [--shard 0/2]
"""
import argparse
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, EXP, INPUT, load_cache, log, n_params, read_labels, scores, train_view  # noqa: E402
from p3_finetune import Net, predict  # noqa: E402

KEY, HEADS = "dinov3_s", "both"
OUT = Path(os.environ.get("P7_OUT", EXP / "07_synth_only" / "runs"))
SPLIT = Path(os.environ.get("FT_SPLIT", EXP / "02_splits" / "split.csv"))
SYNTH = Path(os.environ.get("P7_SYNTH", DATA / "synth_labels.csv"))
ARMS = ("synth", "synthm", "real")
VAL_SETS = ("rv", "sv")


def load_rows():
    """Real study photos (in the study's own order) and synthetic images, each with its fold."""
    split = {r["image_id"]: r for r in csv.DictReader(open(SPLIT))}
    real = [dict(r, fold=int(split[r["image_id"]]["fold"])) for r in read_labels()
            if split[r["image_id"]]["role"] == "subset"]
    synth = [dict(r, fold=int(r["fold"])) for r in csv.DictReader(open(SYNTH))]
    assert len(real) == 1704 and len(synth) == 4008, (len(real), len(synth))
    for r in real:   # the label table and the split table agree
        s = split[r["image_id"]]
        assert (s["element_index"], s["damage_index"]) == (r["element_index"], r["damage_index"]), r["image_id"]
    for r in synth:  # every reference is a study photo of the image's own fold and class
        for u in r["ref_ids"].split("|"):
            s = split[u]
            assert s["role"] == "subset" and int(s["fold"]) == r["fold"], (r["image_id"], u)
            assert (s["element_index"], s["damage_index"]) == (r["element_index"], r["damage_index"]), (r["image_id"], u)
    return real, synth


def cls12(r):
    return int(r["element_index"]) * 3 + int(r["damage_index"])


def indices(rot, arm, real, synth):
    """Training indices of the arm and the four evaluation sets, in one index space: real rows first, then synthetic."""
    val_f, test_f = (rot + 1) % 5, rot
    nr = len(real)
    rf = np.array([r["fold"] for r in real])
    sf = np.array([r["fold"] for r in synth])
    ev = dict(rv=np.where(rf == val_f)[0], sv=nr + np.where(sf == val_f)[0],
              rt=np.where(rf == test_f)[0], st=nr + np.where(sf == test_f)[0])
    real_tr = np.where((rf >= 0) & (rf != val_f) & (rf != test_f))[0]          # as p3_finetune.run_one
    synth_tr = nr + np.where((sf != val_f) & (sf != test_f))[0]
    if arm == "real":
        tr = real_tr
    elif arm == "synth":
        tr = synth_tr
    elif arm == "synthm":
        cr = np.array([cls12(r) for r in real])[real_tr]
        cs = np.array([cls12(r) for r in synth])[synth_tr - nr]
        rs = np.random.default_rng(7000 + rot)
        pick = []
        for c in range(12):
            pool, n = synth_tr[cs == c], int((cr == c).sum())
            assert 0 < n <= len(pool), (rot, c, n, len(pool))
            pick.append(rs.choice(pool, n, replace=False))
        tr = np.sort(np.concatenate(pick))
    elif arm == "mix":      # phase 8: the real photos and the synthetic images of the three training folds together
        tr = np.concatenate([real_tr, synth_tr])
    else:
        raise ValueError(arm)
    held = set(np.concatenate(list(ev.values())).tolist())
    assert len(held) == sum(len(v) for v in ev.values()) and not held & set(tr.tolist()), "training image in an evaluation set"
    if arm != "real":   # no synthetic training image was made from a photo of the validation or test fold
        fold_of = {r["image_id"]: r["fold"] for r in real}
        for i in tr[tr >= nr].tolist():
            assert all(fold_of[u] not in (val_f, test_f) for u in synth[i - nr]["ref_ids"].split("|")), i
    return tr, ev


def run_one(arm, lr, rot, epochs, cache, y_el, y_dm, ids, tr, ev, tag):
    """The training loop of p3_finetune.run_one, with the training indices given and four sets predicted per epoch."""
    seed = 1000 + 17 * rot
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(KEY, HEADS, INPUT).cuda()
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
    probs = {k: [] for k in ev}
    step = 0
    t_train = 0.0
    t_all = time.time()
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
            x = train_view(cache[b], gen, INPUT)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)
            loss = 0.0
            loss = loss + F.cross_entropy(o["element"].float(), y_el[b], label_smoothing=0.1)
            loss = loss + F.cross_entropy(o["damage"].float(), y_dm[b], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += float(loss) * len(b)
        torch.cuda.synchronize()
        t_train += time.time() - t0
        h = dict(epoch=ep + 1, train_loss=round(loss_sum / len(tr), 4))
        for k, idx in ev.items():
            p = predict(net, cache, idx)
            probs[k].append(p)
            if k not in VAL_SETS:
                continue                      # test scores are not computed here: the test sets are read in p7_analyze
            f1 = []
            for head, y in (("element", y_el), ("damage", y_dm)):
                yk = y[torch.from_numpy(idx).cuda()].cpu().numpy()
                s = scores(yk, p[head].argmax(1), p[head].shape[1])
                h[f"{k}_{head}_acc"], h[f"{k}_{head}_f1"] = round(s["acc"], 4), round(s["macro_f1"], 4)
                f1.append(h[f"{k}_{head}_f1"])
            h[f"{k}_score"] = float(np.mean(f1))
        if not np.isfinite(h["train_loss"]):
            h["nan"] = True
        hist.append(h)
    cls_tr = np.bincount(y_el[torch.from_numpy(tr).cuda()].cpu().numpy() * 3 + y_dm[torch.from_numpy(tr).cuda()].cpu().numpy(),
                         minlength=12)
    res = dict(tag=tag, arm=arm, model=KEY, heads=HEADS, backbone_lr=lr, head_lr=1e-3, rotation=rot, epochs=epochs,
               seed=seed, n_train=len(tr), train_per_class=cls_tr.tolist(), steps_per_epoch=steps_per_epoch,
               n_eval={k: len(v) for k, v in ev.items()}, params_total=n_params(net),
               train_seconds=round(t_train, 1), run_seconds=round(time.time() - t_all, 1),
               gpu=torch.cuda.get_device_name(0), history=hist)
    arrays = dict(train_ids=np.array([ids[i] for i in tr]))
    for k, idx in ev.items():
        arrays[f"{k}_ids"] = np.array([ids[i] for i in idx])
        for head in ("element", "damage"):
            arrays[f"{k}_{head}"] = np.stack([v[head] for v in probs[k]]).astype(np.float16)   # (epochs, n, classes)
    del net, opt
    torch.cuda.empty_cache()
    return res, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--lrs", default="3e-5,1e-4")
    ap.add_argument("--rotations", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th run, starting at i")
    ap.add_argument("--build-cache", action="store_true", help="decode all photos once, then stop")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    real, synth = load_rows()
    t = time.time()
    c_real = load_cache(real, name="p7_real")
    c_synth = load_cache(synth, name="p7_synth")
    log("cache real", c_real.shape, "synthetic", c_synth.shape, f"{time.time() - t:.0f}s")
    if a.build_cache:
        log("CACHE_DONE")
        return
    cache = torch.cat([torch.from_numpy(c_real), torch.from_numpy(c_synth)]).cuda()
    del c_real, c_synth
    rows = real + synth
    ids = [r["image_id"] for r in rows]
    assert len(set(ids)) == len(ids)
    y_el = torch.tensor([int(r["element_index"]) for r in rows], device="cuda")
    y_dm = torch.tensor([int(r["damage_index"]) for r in rows], device="cuda")
    si, sn = (int(v) for v in a.shard.split("/"))
    todo = [(rot, arm, lr) for rot in [int(v) for v in a.rotations.split(",")] for arm in a.arms.split(",")
            for lr in [float(v) for v in a.lrs.split(",")]]
    todo = [t_ for k, t_ in enumerate(todo) if k % sn == si]
    log("runs for this shard", len(todo), "cache on GPU", tuple(cache.shape))
    for rot, arm, lr in todo:
        tag = f"{arm}__lr{lr:g}__r{rot}"
        if (OUT / f"{tag}.json").exists():
            continue
        try:
            t = time.time()
            tr, ev = indices(rot, arm, real, synth)
            res, arrays = run_one(arm, lr, rot, a.epochs, cache, y_el, y_dm, ids, tr, ev, tag)
            np.savez_compressed(OUT / f"{tag}.npz", **arrays)
            json.dump(res, open(OUT / f"{tag}.json.tmp", "w"), indent=1)
            os.replace(OUT / f"{tag}.json.tmp", OUT / f"{tag}.json")       # the .json marks a finished run
            own = "sv" if arm in ("synth", "synthm") else "rv"
            best = max(res["history"], key=lambda h: h[f"{own}_score"])
            log(tag, f"{time.time() - t:.0f}s", "n_train", len(tr), "best", own, round(best[f"{own}_score"], 4),
                "at epoch", best["epoch"], "loss", res["history"][0]["train_loss"], "->", res["history"][-1]["train_loss"])
        except Exception:
            log("FAILED", tag, traceback.format_exc()[-1500:])
            json.dump(dict(tag=tag, error=traceback.format_exc()[-3000:]), open(OUT / f"{tag}.failed.json", "w"))
            torch.cuda.empty_cache()
    log("P7_DONE", a.shard)


if __name__ == "__main__":
    main()
