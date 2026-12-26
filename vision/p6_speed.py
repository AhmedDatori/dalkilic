# Dalkılıç capstone, final vision round, phase 6: inference speed and training memory at 224 and 448 px (Colab GPU). See vision/README.md.
"""Phase 6: inference speed and training-step memory of DINOv3-S (both heads) at 224 and 448 px, on an otherwise idle GPU.
Same timing as p3_finetune.run_one: batch 64, bfloat16 autocast, 3 warm-up passes, then timed passes. Runs on the Colab VM.

    python p6_speed.py OUT_JSON
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import eval_view, train_view  # noqa: E402
from p3_finetune import Net  # noqa: E402

res = {}
for size, side in ((224, 384), (448, 768)):
    torch.manual_seed(0)
    net = Net("dinov3_s", "both", size).cuda()
    cache = torch.randint(0, 256, (64, 3, side, side), dtype=torch.uint8, device="cuda")
    x = eval_view(cache, size)
    net.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            net(x)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(20):
            net(x)
        torch.cuda.synchronize()
    ips = 64 * 20 / (time.time() - t)
    net.train()
    torch.cuda.reset_peak_memory_stats()
    xb = train_view(cache[:32], None, size)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = net(xb)
    loss = sum(F.cross_entropy(v.float(), torch.zeros(32, dtype=torch.long, device="cuda")) for v in o.values())
    loss.backward()
    torch.cuda.synchronize()
    res[str(size)] = dict(input=size, cache_side=side, images_per_s_bs64_bf16=round(ips, 1),
                          train_step_peak_gb_bs32=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    del net, cache, x, xb, o, loss
    torch.cuda.empty_cache()
res["gpu"] = torch.cuda.get_device_name(0)
res["note"] = "random pixels (speed does not depend on content); GPU otherwise idle"
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(json.dumps(res))
