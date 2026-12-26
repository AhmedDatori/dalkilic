# Dalkılıç capstone, final vision round, phase 10: speed of the final models on an idle L4. See vision/README.md.
"""Phase 10: speed of the final models on an otherwise idle L4 (the speeds in checks.json were measured while another
training shared the GPU). Runs on the VM after all training has ended.

    python p10_speed.py OUT_JSON MODEL_DIR [MODEL_DIR ...] [--ensemble ENS_DIR]

Per model: photos per second at batch 64 in bfloat16 (preprocessed 384 px uint8 photos in GPU memory, resize + network),
and the peak GPU memory. The ensemble's speed is that of its members run one after the other on the same batch.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import predict as P  # noqa: E402


def bench(nets, reps=10):
    x = torch.from_numpy(np.zeros((64, 3, 384, 384), np.uint8))
    for net in nets:
        P.predict_tensors(net, x, "cuda", bf16=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    for _ in range(reps):
        for net in nets:
            P.predict_tensors(net, x, "cuda", bf16=True)
    torch.cuda.synchronize()
    return round(reps * 64 / (time.time() - t), 1), round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)


def main():
    args = sys.argv[1:]
    out = Path(args.pop(0))
    ens = None
    if "--ensemble" in args:
        i = args.index("--ensemble")
        ens = Path(args[i + 1])
        del args[i:i + 2]
    res = dict(gpu=torch.cuda.get_device_name(0), note="batch 64, bfloat16, idle GPU, preprocessing from the 384 px cache")
    for d in args:
        net, cfg = P.load_model(d, "cuda")
        sp, mem = bench([net])
        res[Path(d).name] = dict(photos_per_s=sp, peak_gb=mem, params=cfg.get("params"))
        print(Path(d).name, sp, mem, flush=True)
        del net
        torch.cuda.empty_cache()
    if ens:
        spec = json.load(open(ens / "ensemble.json"))
        nets = [P.load_model(ens / m, "cuda")[0] for m in spec["members"]]
        sp, mem = bench(nets, 5)
        res[ens.name] = dict(photos_per_s=sp, peak_gb=mem, members=spec["members"])
        print(ens.name, sp, mem, flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("SPEED_DONE")


if __name__ == "__main__":
    main()
