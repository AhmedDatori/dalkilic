# Dalkılıç capstone, final vision round, phase 10: final models on all 1,704 study photos (3 large members and the distilled student). See vision/README.md.
"""Phase 10: a final model, trained once on everything its arm may train on, then saved and checked. Runs on the VM.

The recipe is the arm's (same options as p10_train.py); the LR and the stopping epoch come from the arm's five-fold
runs (best mean validation score over the five rotations: the rule of the earlier final models). Training set: all
1,704 study photos, plus all reserve photos (--reserve 1) and/or synthetic images (--synth 1 with
--synth-per-class N, drawn from all five folds), plus teacher soft labels for a distilled student (--teacher DIR with
soft_final.npz). The schedule is cosine over --epochs and training stops after --stop-epoch, as in the runs.

Writes to --final-out: model.safetensors (names of predict.py), config.json, predict.py, train_ids.csv,
train_log.json, checks.json, soft_final.npz (this model's probabilities on its own training photos at the stop epoch:
the soft labels for a student), reserve_check.json when the reserve photos were not used for training.

    python p10_final.py --arm NAME [recipe options] --lrs LR --stop-epoch E --final-out DIR --name NAME --choice-note "..."
"""
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import p10_train as T  # noqa: E402
from common import DATA, ELEMENTS, LEVELS, load_cache, log, n_params, scores  # noqa: E402
import predict as standalone  # noqa: E402

TIMM_OF = T.TIMM


def main():
    ap = T.parser()
    ap.add_argument("--final-out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--choice-note", required=True)
    ap.add_argument("--final-seed", type=int, default=20261221)
    a = ap.parse_args()
    out = Path(a.final_out)
    out.mkdir(parents=True, exist_ok=True)
    T.OUT = out
    t0 = time.time()
    real, synth, reserve = T.load_all()
    nr, ns = len(real), len(synth)
    rows = real + synth + reserve
    ids = [r["image_id"] for r in rows]
    tr = [np.arange(nr)]
    if a.synth:
        cs = np.array([int(r["element_index"]) * 3 + int(r["damage_index"]) for r in synth])
        rs = np.random.default_rng(7199)
        k = a.synth_per_class
        tr.append(nr + np.sort(np.concatenate([rs.choice(np.where(cs == c)[0], k, replace=False) if k else
                                               np.where(cs == c)[0] for c in range(12)])))
    if a.reserve:
        tr.append(nr + ns + np.arange(len(reserve)))
    tr = np.concatenate(tr)
    # caches (CPU), index space as in p10_train
    side = a.cache_side
    cache = torch.zeros((len(rows), 3, side, side), dtype=torch.uint8)
    cache[:nr] = torch.from_numpy(load_cache(real, side=side, name="p7_real"))
    if a.synth:
        cache[nr:nr + ns] = torch.from_numpy(load_cache(synth, side=side, name="p7_synth"))
    cache[nr + ns:] = torch.from_numpy(load_cache(reserve, side=side, name="p10_reserve"))   # also for the reserve check
    y_el = torch.tensor([int(r["element_index"]) for r in rows], device="cuda")
    y_dm = torch.tensor([int(r["damage_index"]) for r in rows], device="cuda")
    soft = None
    if a.teacher:
        z = np.load(Path(a.teacher) / "soft_final.npz")
        tid = [str(u) for u in z["ids"]]
        assert set(ids[i] for i in tr) <= set(tid), "teacher has no soft label for a training photo"
        pos = {u: i for i, u in enumerate(ids)}
        pe = torch.zeros((len(rows), 4), device="cuda")
        pd = torch.zeros((len(rows), 3), device="cuda")
        ix = torch.tensor([pos[u] for u in tid], device="cuda")
        pe[ix] = torch.from_numpy(z["element"].astype(np.float32)).cuda()
        pd[ix] = torch.from_numpy(z["damage"].astype(np.float32)).cuda()
        soft = (pe, pd)
    ev = dict(rv=np.arange(64), rt=np.arange(64))       # placeholders: the run function wants two evaluation sets
    a.save_model, a.save_train_probs = 1, 1
    a.seed_offset = a.final_seed - 1000
    lr = float(a.lrs)
    t_tr = time.time()
    res, arrays = T.run_one(a, lr, 0, cache, y_el, y_dm, ids, tr, ev, "final", soft)
    t_tr = time.time() - t_tr
    hist = res["history"]
    loss_ok = dict(finite=all(np.isfinite(h["train_loss"]) for h in hist), first=hist[0]["train_loss"],
                   last=hist[-1]["train_loss"], falls=hist[-1]["train_loss"] < hist[0]["train_loss"])
    log("loss check", loss_ok, "epochs run", len(hist))
    # ------------------------------------------------------------ soft labels of this model (for a student)
    np.savez(out / "soft_final.npz", ids=np.array([ids[i] for i in tr]),
             element=arrays["tr_element"][-1].astype(np.float32), damage=arrays["tr_damage"][-1].astype(np.float32))
    # ------------------------------------------------------------ save in predict.py's names
    from safetensors.torch import save_file
    sd = torch.load(out / "final.pt")
    clean = {}
    for k, v in sd.items():
        if k.startswith("m."):
            clean["backbone." + k[2:]] = v.float().contiguous()
        elif k.startswith("heads."):
            clean[k[len("heads."):]] = v.float().contiguous()
        else:
            raise KeyError(f"{k}: this network has parts predict.py does not know (attention head / CNN branch)")
    save_file(clean, str(out / "model.safetensors"))
    os.remove(out / "final.pt")
    net_tmp = T.P10Net(a)
    cfg = dict(name=a.name, timm_model=TIMM_OF.get(a.backbone, a.backbone), input_size=a.size, cache_side=side,
               mean=list(net_tmp.mean), std=list(net_tmp.std), elements=ELEMENTS, levels=LEVELS,
               preprocessing="PIL RGB, squash whole photo to cache_side x cache_side BICUBIC, bilinear antialiased "
                             "resize to input_size, /255, normalise with mean and std",
               recipe={k: v for k, v in vars(a).items() if k not in ("final_out", "choice_note", "rotations", "shard")},
               backbone_lr=lr, schedule_epochs=a.epochs, stop_epoch=a.stop_epoch, choice_note=a.choice_note,
               n_train=int(len(tr)), params=n_params(net_tmp))
    del net_tmp
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    shutil.copy(Path(__file__).parent / "predict.py", out / "predict.py")
    with open(out / "train_ids.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "kind"])
        for i in tr:
            w.writerow([ids[i], "study" if i < nr else ("synthetic" if i < nr + ns else "reserve")])
    # ------------------------------------------------------------ check: round trip through predict.py
    fresh, cfg2 = standalone.load_model(out, "cuda")
    tr_t = torch.from_numpy(tr[tr < nr])
    pe32, pd32 = standalone.predict_tensors(fresh, cache[tr_t], "cuda")
    mem_e = arrays["tr_element"][-1][: len(tr_t)].astype(np.float32)      # bf16, mean with mirror (from the run)
    agree_e = float((pe32.argmax(1) == mem_e.argmax(1)).mean())
    fit = dict(note="training photos: says nothing about new photos",
               element_acc=float((pe32.argmax(1) == y_el[tr_t.cuda()].cpu().numpy()).mean()),
               damage_acc=float((pd32.argmax(1) == y_dm[tr_t.cuda()].cpu().numpy()).mean()))
    roundtrip = dict(agreement_saved_fp32_vs_inmemory_bf16_tta_element=agree_e)
    log("round trip", roundtrip, "training fit", fit)
    # ------------------------------------------------------------ check: predict.py on original files
    pick = []
    for c in range(12):
        pick += [i for i in range(nr) if int(real[i]["element_index"]) * 3 + int(real[i]["damage_index"]) == c][:2]
    files = [str(DATA / real[i]["relative_path"]) for i in pick]
    t = time.time()
    res_files = standalone.predict_files(fresh, cfg2, files, "cuda")
    pa = standalone.predict_tensors(fresh, cache[torch.tensor(pick)], "cuda")
    same = sum(r["element"] == ELEMENTS[int(e.argmax())] and r["damage"] == LEVELS[int(d.argmax())]
               for r, e, d in zip(res_files, pa[0], pa[1]))
    files_check = dict(n_files=len(files), agree_with_cache_path=int(same), seconds=round(time.time() - t, 1))
    log("predict.py check", files_check)
    # ------------------------------------------------------------ speed (photos per second, L4, batch 64, bf16)
    x = torch.from_numpy(np.zeros((64, 3, side, side), np.uint8))
    standalone.predict_tensors(fresh, x, "cuda", bf16=True)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(5):
        standalone.predict_tensors(fresh, x, "cuda", bf16=True)
    torch.cuda.synchronize()
    speed = round(5 * 64 / (time.time() - t), 1)
    # ------------------------------------------------------------ reserve check (only if reserve not trained on)
    reserve_check = None
    if not a.reserve:
        rc = cache[nr + ns:]
        re_, rd_ = standalone.predict_tensors(fresh, rc, "cuda")
        ye = np.array([int(r["element_index"]) for r in reserve])
        yd = np.array([int(r["damage_index"]) for r in reserve])
        reserve_check = dict(n=len(reserve), element_acc=float((re_.argmax(1) == ye).mean()),
                             damage_acc=float((rd_.argmax(1) == yd).mean()),
                             both_right=float(((re_.argmax(1) == ye) & (rd_.argmax(1) == yd)).mean()))
        json.dump(reserve_check, open(out / "reserve_check.json", "w"), indent=1)
        log("reserve", reserve_check)
    checks = dict(loss=loss_ok, round_trip=roundtrip, training_fit=fit, predict_py_files=files_check,
                  photos_per_s_l4_bs64_bf16=speed, params=cfg["params"], reserve=reserve_check)
    json.dump(checks, open(out / "checks.json", "w"), indent=1)
    json.dump(dict(history=hist, train_seconds=round(t_tr, 1), total_seconds=round(time.time() - t0, 1),
                   train_per_class=res["train_per_class"], gpu=res["gpu"]), open(out / "train_log.json", "w"), indent=1)
    log("FINAL_DONE", a.name, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
