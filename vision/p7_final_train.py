# Dalkılıç capstone, final vision round, phase 7 (reused in phase 8): final synthetic-only model (and the real + synthetic final model). See vision/README.md.
"""Phase 7: the final synthetic-only model. DINOv3 ViT-S/16, both heads, trained once on all 4,008 synthetic images
(334 per class) and on no real photo, then saved and checked. Runs on the Colab VM.

This is p5_final_train.py with the training set changed: the same network, recipe, saving and checks. The LR and the
stopping epoch come from the phase 7 cross-validation (p7_analyze.py: best mean synthetic-validation score over the
five rotations), so no real photo is used for any choice either.

    python p7_final_train.py --out /content/final_synth --lr <lr> --stop-epoch <ep> --choice-note "<text>" --commit <sha>

Phase 8 uses the same script with --train-set mix: all 1,704 real photos of the study and all 4,008 synthetic images
together (476 per class), with the LR and the stopping epoch from the phase 8 cross-validation (p8_analyze.py).

Writes to --out: model.safetensors, config.json, train_ids.csv, train_log.json, checks.json, reserve_check.json,
reserve_predictions.csv (predict.py is copied in by the caller).
"""
import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, ELEMENTS, EXP, LEVELS, MODELS, CACHE_SIDE, INPUT, load_cache, log, n_params, read_labels, scores, train_view  # noqa: E402
from p3_finetune import Net, predict as study_predict  # noqa: E402
from p5_final_train import to_clean_state  # noqa: E402
from p7_synth_cv import load_rows  # noqa: E402
import predict as standalone  # noqa: E402

KEY = "dinov3_s"
SPLIT = EXP / "02_splits" / "split.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/final_synth")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--schedule-epochs", type=int, default=15)
    ap.add_argument("--stop-epoch", type=int, required=True)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--name", default=None)
    ap.add_argument("--train-set", choices=("synth", "mix"), default="synth",
                    help="synth: the synthetic images alone (phase 7); mix: real photos and synthetic images (phase 8)")
    ap.add_argument("--choice-note", required=True)
    a = ap.parse_args()
    mix = a.train_set == "mix"
    a.name = a.name or ("clean_cv_v1_dinov3_vits_real_plus_synth_final" if mix else "clean_cv_v1_dinov3_vits_synth_only_final")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    size, side = INPUT, CACHE_SIDE

    # ------------------------------------------------------------ data: every synthetic image, no real photo
    split = {r["image_id"]: r for r in csv.DictReader(open(SPLIT))}
    labels = read_labels()
    real, synth = load_rows()                    # also re-checks every reference's fold and class
    cls = Counter((r["element"], r["damage_level"]) for r in synth)
    assert len(synth) == 4008 and len(cls) == 12 and set(cls.values()) == {334}, cls
    assert all(r["image_id"].startswith("syn_") and r["relative_path"].startswith("synth/") for r in synth)
    rows = real + synth if mix else synth        # mix: real photos first, then the synthetic images
    cls = Counter((r["element"], r["damage_level"]) for r in rows)
    per_class = 476 if mix else 334
    assert len(rows) == (5712 if mix else 4008) and len(cls) == 12 and set(cls.values()) == {per_class}, cls
    assert len({r["image_id"] for r in rows}) == len(rows)
    assert not mix or all(split[r["image_id"]]["role"] == "subset" for r in real)
    log("training set", a.train_set, "images", len(rows), "classes", len(cls), "per class", sorted(set(cls.values())))

    t = time.time()
    if mix:
        cache = torch.cat([torch.from_numpy(load_cache(real, side=side, name="p7_real")),
                           torch.from_numpy(load_cache(synth, side=side, name="p7_synth"))]).cuda()
    else:
        cache = torch.from_numpy(load_cache(rows, side=side, name="p7_synth")).cuda()
    assert len(cache) == len(rows)
    t_cache = time.time() - t
    log("cache", tuple(cache.shape), f"{t_cache:.0f}s")
    y_el = torch.tensor([int(r["element_index"]) for r in rows], device="cuda")
    y_dm = torch.tensor([int(r["damage_index"]) for r in rows], device="cuda")

    # ------------------------------------------------------------ training (as p5_final_train / p3_finetune.run_one)
    seed = a.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(KEY, "both", size).cuda()
    decay, no_decay = [], []
    for n_, p in net.bb.named_parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    hp = list(net.heads.parameters())
    opt = torch.optim.AdamW([dict(params=decay, lr=a.lr, weight_decay=0.05),
                             dict(params=no_decay, lr=a.lr, weight_decay=0.0),
                             dict(params=hp, lr=1e-3, weight_decay=0.05)], betas=(0.9, 0.999))
    base = [g["lr"] for g in opt.param_groups]
    bs = 32
    tr = np.arange(len(rows))
    steps_per_epoch = math.ceil(len(tr) / bs)
    total = steps_per_epoch * a.schedule_epochs
    warm = steps_per_epoch
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    hist = []
    step = 0
    for ep in range(a.stop_epoch):
        net.train()
        t0 = time.time()
        perm = rng.permutation(tr)
        loss_sum = el_sum = dm_sum = 0.0
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i:i + bs]).cuda()
            frac = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * frac
            x = train_view(cache[b], gen, size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)
            l_el = F.cross_entropy(o["element"].float(), y_el[b], label_smoothing=0.1)
            l_dm = F.cross_entropy(o["damage"].float(), y_dm[b], label_smoothing=0.1)
            loss = l_el + l_dm
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += float(loss) * len(b)
            el_sum += float(l_el) * len(b)
            dm_sum += float(l_dm) * len(b)
        torch.cuda.synchronize()
        h = dict(epoch=ep + 1, train_loss=round(loss_sum / len(tr), 4), element_loss=round(el_sum / len(tr), 4),
                 damage_loss=round(dm_sum / len(tr), 4), steps_done=step,
                 backbone_lr_last_step=float(f"{opt.param_groups[0]['lr']:.4g}"),
                 head_lr_last_step=float(f"{opt.param_groups[2]['lr']:.4g}"), seconds=round(time.time() - t0, 1))
        hist.append(h)
        log("epoch", h)
    t_train = sum(h["seconds"] for h in hist)
    losses = [h["train_loss"] for h in hist]
    loss_ok = dict(all_finite=bool(all(np.isfinite(losses))),
                   falls_every_epoch=bool(all(b < a_ for a_, b in zip(losses, losses[1:]))))
    log("loss check", loss_ok)

    # ------------------------------------------------------------ save
    from safetensors.torch import save_file, load_file
    sd = to_clean_state(net)
    save_file(sd, str(out / "model.safetensors"), metadata=dict(format="pt", model="DINOv3 ViT-S/16 + element/damage heads"))
    import timm
    import torchvision
    import PIL
    import safetensors
    cfg = dict(
        name=a.name,
        description="Crack photo classifier: building element (4 classes) and damage level (3 classes), two heads on one "
                    "DINOv3 ViT-S/16 backbone, fully fine-tuned on " + (
                        "real crack photos and AI-generated (synthetic) crack images together." if mix else
                        "AI-generated (synthetic) crack images only. No real photo was used for training or for any "
                        "choice."),
        timm_model=MODELS[KEY][1], study_key=KEY, backbone_licence="DINOv3 License (Meta)",
        input_size=size, cache_side=side, mean=list(net.mean), std=list(net.std),
        preprocessing=["PIL.Image.open(path).convert('RGB')",
                       f"resize to {side} x {side} with Image.BICUBIC (whole photo squashed, no crop, aspect ratio not kept, "
                       "EXIF orientation not applied)",
                       "uint8 array -> torch, CHW",
                       f"torch.nn.functional.interpolate(x.float() / 255, size=({size}, {size}), mode='bilinear', "
                       "antialias=True, align_corners=False)",
                       "(x - mean) / std per channel"],
        outputs=dict(element="softmax over 4 logits", damage="softmax over 3 logits"),
        elements=ELEMENTS, levels=LEVELS,
        state_dict_layout=f"backbone.* = timm.create_model(timm_model, pretrained=False, num_classes=0, img_size={size}); "
                          "element.weight/bias = Linear(384, 4); damage.weight/bias = Linear(384, 3); see predict.py",
        recipe=dict(regime="full fine-tuning, both heads (study regime 'C fine-tune, both heads')",
                    optimizer="AdamW betas (0.9, 0.999)", weight_decay="0.05 (backbone weights and heads); 0 for "
                    "backbone biases and norm/1-D parameters", batch_size=bs, backbone_lr=a.lr, head_lr=1e-3,
                    schedule=f"linear warm-up for 1 epoch ({warm} steps), then cosine to 0 over the rest of a "
                             f"{a.schedule_epochs}-epoch schedule ({total} steps in all)",
                    stopped_after_epoch=a.stop_epoch, steps_done=step, steps_per_epoch=steps_per_epoch,
                    loss="cross-entropy element + cross-entropy damage, label smoothing 0.1 each",
                    precision="bfloat16 autocast for forward passes, float32 weights and optimizer",
                    augmentation=f"common.train_view on the GPU: random resized crop of the {side} px cached image "
                                 f"(scale 0.5-1, ratio 3/4-4/3) to {size}, horizontal flip p=0.5, brightness, contrast "
                                 "and saturation each x U(0.85, 1.15)",
                    choice_of_lr_and_epoch=a.choice_note),
        seed=seed, n_train_images=len(rows), train_images_per_class=per_class,
        training_data=("The study's balanced subset of real photos (1,704, 142 per class) together with "
                       "clean_synthetic_20261219_v1: all 4,008 synthetic images (images/, WebP), 334 per class, each "
                       "generated from four real photos of that subset. 5,712 images, 476 per class. Not used: the "
                       "reserve photos (604) and the set-aside photos.") if mix else (
                      "clean_synthetic_20261219_v1: all 4,008 synthetic images (images/, WebP), 334 per class. Each was "
                      "generated from four real photos of the study's balanced subset. Not used: any real photo "
                      "(study subset, reserve or set-aside)."),
        code_commit=a.commit, code="clean_cv/p7_final_train.py, clean_cv/p3_finetune.py (Net), clean_cv/common.py",
        versions=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                      timm=timm.__version__, torchvision=torchvision.__version__, numpy=np.__version__,
                      pillow=PIL.__version__, safetensors=safetensors.__version__,
                      gpu=torch.cuda.get_device_name(0)),
        params_total=n_params(net), params_backbone=n_params(net.bb),
        trained_on=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
    )
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    with open(out / "train_ids.csv", "w", newline="") as f:
        w = csv.writer(f)
        if mix:      # one more column: real photo or synthetic image; "fold" is the photo's own fold or its references'
            w.writerow(["image_id", "kind", "relative_path", "element", "damage_level", "element_index", "damage_index",
                        "fold", "ref_ids"])
            for k, r in enumerate(rows):
                w.writerow([r["image_id"], "real" if k < len(real) else "synthetic", r["relative_path"], r["element"],
                            r["damage_level"], r["element_index"], r["damage_index"], r["fold"], r.get("ref_ids", "")])
        else:
            w.writerow(["image_id", "relative_path", "element", "damage_level", "element_index", "damage_index",
                        "fold_of_references", "ref_ids"])
            for r in rows:
                w.writerow([r["image_id"], r["relative_path"], r["element"], r["damage_level"], r["element_index"],
                            r["damage_index"], r["fold"], r["ref_ids"]])
    log("saved model and config")

    # ------------------------------------------------------------ check 2: round trip
    net.eval()
    p_mem_bf16 = study_predict(net, cache, np.arange(len(rows)), size=size)     # the study's evaluation path
    with torch.inference_mode():                                                  # same network, float32
        pe, pd = [], []
        for i in range(0, len(rows), 128):
            o = net(F.interpolate(cache[i:i + 128].float() / 255.0, size=(size, size), mode="bilinear",
                                  antialias=True, align_corners=False))
            pe.append(torch.softmax(o["element"].float(), 1).cpu())
            pd.append(torch.softmax(o["damage"].float(), 1).cpu())
    p_mem32 = dict(element=torch.cat(pe).numpy(), damage=torch.cat(pd).numpy())
    fresh, fcfg = standalone.load_model(out, "cuda")
    e32, d32 = standalone.predict_tensors(fresh, cache, "cuda")
    e16, d16 = standalone.predict_tensors(fresh, cache, "cuda", bf16=True)
    raw = load_file(str(out / "model.safetensors"))
    roundtrip = dict(
        tensors=len(raw), all_float32=all(v.dtype == torch.float32 for v in raw.values()),
        weights_identical=all(torch.equal(raw[k], sd[k]) for k in sd),
        float32_max_abs_prob_diff=dict(element=float(np.abs(e32 - p_mem32["element"]).max()),
                                       damage=float(np.abs(d32 - p_mem32["damage"]).max())),
        float32_argmax_agree=dict(element=int((e32.argmax(1) == p_mem32["element"].argmax(1)).sum()),
                                  damage=int((d32.argmax(1) == p_mem32["damage"].argmax(1)).sum())),
        bf16_max_abs_prob_diff=dict(element=float(np.abs(e16 - p_mem_bf16["element"]).max()),
                                    damage=float(np.abs(d16 - p_mem_bf16["damage"]).max())),
        bf16_argmax_agree=dict(element=int((e16.argmax(1) == p_mem_bf16["element"].argmax(1)).sum()),
                               damage=int((d16.argmax(1) == p_mem_bf16["damage"].argmax(1)).sum())),
        float32_vs_bf16_argmax_agree=dict(element=int((e32.argmax(1) == e16.argmax(1)).sum()),
                                          damage=int((d32.argmax(1) == d16.argmax(1)).sum())),
        n=len(rows))
    log("round trip", roundtrip)

    # ------------------------------------------------------------ check 4: training-set fit (float32, saved model)
    ye, yd = y_el.cpu().numpy(), y_dm.cpu().numpy()
    fit = dict(note="fit check only: these images were used for training; says nothing about new photos",
               float32=dict(element_acc=float((e32.argmax(1) == ye).mean()), damage_acc=float((d32.argmax(1) == yd).mean()),
                            both_right=float(((e32.argmax(1) == ye) & (d32.argmax(1) == yd)).mean())),
               bf16=dict(element_acc=float((e16.argmax(1) == ye).mean()), damage_acc=float((d16.argmax(1) == yd).mean())))
    if mix:          # the same fit, separately for the real photos and the synthetic images
        for kind, sl in (("real", slice(0, len(real))), ("synthetic", slice(len(real), None))):
            ok_e, ok_d = e32[sl].argmax(1) == ye[sl], d32[sl].argmax(1) == yd[sl]
            fit[f"float32_{kind}"] = dict(n=int(len(ok_e)), element_acc=float(ok_e.mean()), damage_acc=float(ok_d.mean()),
                                          both_right=float((ok_e & ok_d).mean()))
    log("training fit", fit)

    # ------------------------------------------------------------ check 3: predict.py on original files
    pick = []
    rs = np.random.default_rng(seed)
    for el in ELEMENTS:
        for lv in LEVELS:
            idx = [i for i, r in enumerate(rows) if r["element"] == el and r["damage_level"] == lv]
            pick += sorted(rs.choice(idx, 2, replace=False).tolist())
    files = [str(DATA / rows[i]["relative_path"]) for i in pick]
    t = time.time()
    res = subprocess.run([sys.executable, str(Path(standalone.__file__)), "--model-dir", str(out), "--device", "cuda",
                          "--json", *files], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-3000:])
    pj = json.loads(res.stdout)
    t_pred = time.time() - t
    sp_e = np.array([[p["element_probs"][k] for k in ELEMENTS] for p in pj])
    sp_d = np.array([[p["damage_probs"][k] for k in LEVELS] for p in pj])
    files_check = dict(
        n_files=len(files), per_class=2, seconds_incl_model_load=round(t_pred, 1),
        max_abs_prob_diff_vs_cached_float32=dict(element=float(np.abs(sp_e - e32[pick]).max()),
                                                 damage=float(np.abs(sp_d - d32[pick]).max())),
        same_answers_as_cached_float32=dict(element=int((sp_e.argmax(1) == e32[pick].argmax(1)).sum()),
                                            damage=int((sp_d.argmax(1) == d32[pick].argmax(1)).sum())),
        same_answers_as_study_bf16_path=dict(element=int((sp_e.argmax(1) == p_mem_bf16["element"][pick].argmax(1)).sum()),
                                             damage=int((sp_d.argmax(1) == p_mem_bf16["damage"][pick].argmax(1)).sum())),
        rows=[dict(image_id=rows[i]["image_id"], label=f"{rows[i]['element']}/{rows[i]['damage_level']}",
                   predict_py=f"{p['element']}/{p['damage']}",
                   cached=f"{ELEMENTS[int(e32[i].argmax())]}/{LEVELS[int(d32[i].argmax())]}")
              for i, p in zip(pick, pj)])
    xf = torch.stack([standalone.load_photo(f, side) for f in files])
    files_check["pixel_identical_to_training_cache"] = int(sum(torch.equal(xf[k], cache[i].cpu()) for k, i in enumerate(pick)))
    tf = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    pa = standalone.predict_tensors(fresh, cache[torch.tensor(pick, device="cuda")], "cuda")
    pb = standalone.predict_tensors(fresh, xf, "cuda")
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf
    files_check["max_abs_prob_diff_tf32_off"] = float(max(np.abs(pa[0] - pb[0]).max(), np.abs(pa[1] - pb[1]).max()))
    log("predict.py check", {k: v for k, v in files_check.items() if k != "rows"})

    # ------------------------------------------------------------ check 5: reserve photos (real, never used)
    res_rows = [r for r in labels if split[r["image_id"]]["role"] == "reserve"]
    subset_groups = {split[r["image_id"]]["group"] for r in real}
    rc = torch.from_numpy(load_cache(res_rows, side=side, name="reserve")).cuda()
    re32, rd32 = standalone.predict_tensors(fresh, rc, "cuda")
    re16, rd16 = standalone.predict_tensors(fresh, rc, "cuda", bf16=True)
    rye = np.array([int(r["element_index"]) for r in res_rows])
    ryd = np.array([int(r["damage_index"]) for r in res_rows])
    new_scene = np.array([split[r["image_id"]]["group"] not in subset_groups for r in res_rows])

    def block(mask, pe_, pd_):
        se, sdm = scores(rye[mask], pe_[mask].argmax(1), 4), scores(ryd[mask], pd_[mask].argmax(1), 3)
        ne, nd = np.bincount(rye[mask], minlength=4), np.bincount(ryd[mask], minlength=3)
        return dict(
            n=int(mask.sum()),
            element=dict(acc=round(se["acc"], 4), macro_f1_over_present_classes=round(float(np.mean(
                [f for f, c in zip(se["f1"], ne) if c > 0])), 4),
                recall={k: (round(v, 4) if c else None) for k, v, c in zip(ELEMENTS, se["recall"], ne)},
                n_per_class=dict(zip(ELEMENTS, ne.tolist())), confusion_rows_true_cols_pred=se["confusion"]),
            damage=dict(acc=round(sdm["acc"], 4), macro_f1_over_present_classes=round(float(np.mean(
                [f for f, c in zip(sdm["f1"], nd) if c > 0])), 4),
                recall={k: (round(v, 4) if c else None) for k, v, c in zip(LEVELS, sdm["recall"], nd)},
                n_per_class=dict(zip(LEVELS, nd.tolist())), confusion_rows_true_cols_pred=sdm["confusion"]),
            both_right=round(float(((pe_[mask].argmax(1) == rye[mask]) & (pd_[mask].argmax(1) == ryd[mask])).mean()), 4),
            n_per_element_level={f"{e}/{l}": int(((rye[mask] == i) & (ryd[mask] == j)).sum())
                                 for i, e in enumerate(ELEMENTS) for j, l in enumerate(LEVELS)})

    allm = np.ones(len(res_rows), bool)
    reserve = dict(
        note="Sanity check, not the headline number. The 604 reserve photos are real photos left over after drawing "
             "142 per class for the study; they were not used to train this model or to choose its settings, and no synthetic image "
             "was made from them. Their classes are unequal (Slab/High has none, Beam/Low has 2). 'new_scenes' keeps "
             "only reserve photos whose scene (group) has no photo in the study subset, i.e. no photo that served as a "
             "reference for a synthetic image (the same 381 photos as for the two real final models). Macro F1 is "
             "averaged over the classes present. Main numbers: float32 (as predict.py runs by default).",
        float32=dict(all=block(allm, re32, rd32), new_scenes=block(new_scene, re32, rd32)),
        bf16_study_path=dict(all=block(allm, re16, rd16), new_scenes=block(new_scene, re16, rd16)))
    json.dump(reserve, open(out / "reserve_check.json", "w"), indent=1)
    with open(out / "reserve_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "element", "damage_level", "new_scene", "pred_element", "pred_damage",
                    *[f"p_{e}" for e in ELEMENTS], *[f"p_{l}" for l in LEVELS]])
        for r, e_, d_, ns in zip(res_rows, re32, rd32, new_scene):
            w.writerow([r["image_id"], r["element"], r["damage_level"], int(ns), ELEMENTS[int(e_.argmax())],
                        LEVELS[int(d_.argmax())], *[f"{v:.4f}" for v in e_], *[f"{v:.4f}" for v in d_]])
    log("reserve all", reserve["float32"]["all"]["element"]["acc"], reserve["float32"]["all"]["damage"]["acc"],
        "new scenes", reserve["float32"]["new_scenes"]["n"], reserve["float32"]["new_scenes"]["element"]["acc"],
        reserve["float32"]["new_scenes"]["damage"]["acc"])

    json.dump(dict(model=KEY, seed=seed, n_train=len(rows), steps_per_epoch=steps_per_epoch,
                   schedule_steps=total, warmup_steps=warm, steps_done=step, epochs=hist, loss_check=loss_ok,
                   seconds=dict(cache=round(t_cache, 1), train=round(t_train, 1),
                                total_script=round(time.time() - t_start, 1)),
                   gpu=torch.cuda.get_device_name(0)), open(out / "train_log.json", "w"), indent=1)
    json.dump(dict(loss=loss_ok, round_trip=roundtrip, training_fit=fit, predict_py_files=files_check),
              open(out / "checks.json", "w"), indent=1)
    log("FINAL_DONE", f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
