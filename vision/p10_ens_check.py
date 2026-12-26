# Dalkılıç capstone, final vision round, phase 10: checks that the ensemble folder equals the mean of its members. See vision/README.md.
"""Phase 10: build and check the 3-network ensemble folder from three final model folders. Runs on the VM.

    python p10_ens_check.py OUT_DIR NAME MEMBER_DIR1 MEMBER_DIR2 MEMBER_DIR3

Copies each member's config.json and model.safetensors into OUT_DIR/<member folder name>/, writes ensemble.json, copies
predict.py and predict_ensemble.py, then checks that predict_ensemble.py on 24 original files (two per class) gives the
mean of the members' own predict.py probabilities, and measures the ensemble's speed (L4, batch 64, bf16).
Writes OUT_DIR/ensemble_checks.json.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import p10_train as T  # noqa: E402
from common import DATA, log  # noqa: E402
import predict as P  # noqa: E402
import predict_ensemble as E  # noqa: E402


def main():
    out, name, members = Path(sys.argv[1]), sys.argv[2], [Path(m) for m in sys.argv[3:6]]
    out.mkdir(parents=True, exist_ok=True)
    for m in members:
        (out / m.name).mkdir(exist_ok=True)
        for f in ("config.json", "model.safetensors"):
            shutil.copy(m / f, out / m.name / f)
    params = [json.load(open(m / "config.json"))["params"] for m in members]
    json.dump(dict(name=name, members=[m.name for m in members], combine="equal-weight mean of softmax probabilities, "
                   "plain view, argmax per head", params_per_member=params), open(out / "ensemble.json", "w"), indent=1)
    here = Path(__file__).parent
    shutil.copy(here / "predict.py", out / "predict.py")
    shutil.copy(here / "predict_ensemble.py", out / "predict_ensemble.py")
    real, _, _ = T.load_all()
    pick = []
    for c in range(12):
        pick += [i for i in range(len(real)) if int(real[i]["element_index"]) * 3 + int(real[i]["damage_index"]) == c][:2]
    files = [str(DATA / real[i]["relative_path"]) for i in pick]
    # reference: each member alone through predict.py, then the mean
    ref_e, ref_d = 0, 0
    for m in members:
        net, cfg = P.load_model(m, "cuda")
        r = P.predict_files(net, cfg, files, "cuda")
        ref_e = ref_e + np.array([[x["element_probs"][k] for k in cfg["elements"]] for x in r])
        ref_d = ref_d + np.array([[x["damage_probs"][k] for k in cfg["levels"]] for x in r])
        del net
        torch.cuda.empty_cache()
    ref_e, ref_d = ref_e / 3, ref_d / 3
    spec, mem = E.load_ensemble(out, "cuda")
    res = E.predict_files(spec, mem, files, "cuda")
    got_e = np.array([[x["element_probs"][k] for k in mem[0][2]["elements"]] for x in res])
    got_d = np.array([[x["damage_probs"][k] for k in mem[0][2]["levels"]] for x in res])
    x = torch.from_numpy(np.zeros((64, 3, 384, 384), np.uint8))
    for _, net, cfg in mem:
        P.predict_tensors(net, x, "cuda", bf16=True)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(3):
        for _, net, cfg in mem:
            P.predict_tensors(net, x, "cuda", bf16=True)
    torch.cuda.synchronize()
    speed = round(3 * 64 / (time.time() - t), 1)
    checks = dict(n_files=len(files), max_prob_diff=float(max(np.abs(got_e - ref_e).max(), np.abs(got_d - ref_d).max())),
                  same_answers=int(((got_e.argmax(1) == ref_e.argmax(1)) & (got_d.argmax(1) == ref_d.argmax(1))).sum()),
                  photos_per_s_l4_bs64_bf16=speed, params_total=int(sum(params)))
    json.dump(checks, open(out / "ensemble_checks.json", "w"), indent=1)
    log("ENS_DONE", checks)


if __name__ == "__main__":
    main()
