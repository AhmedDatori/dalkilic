# Dalkılıç capstone, final vision round, phases 1-4: prepare a fresh Colab VM (Drive access, local copy of the real dataset). See vision/README.md.
"""Prepare a fresh Colab VM: Drive access (rclone) and a local copy of the clean real dataset.

Run on the VM after uploading rclone.conf to /content/rclone.conf.
"""
import os, subprocess, time, pathlib

DRIVE = "gdrive:Projects/Crack Robot Test Bench"
DATASET = "clean_real_dataset_20261218_v1"
DATA = pathlib.Path("/content/data") / DATASET


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        print(out[-1500:], flush=True)
    return r.returncode


if sh("which rclone") != 0:
    sh("curl -s https://rclone.org/install.sh | bash > /dev/null 2>&1; rclone version | head -1")
os.makedirs("/root/.config/rclone", exist_ok=True)
sh("cp /content/rclone.conf /root/.config/rclone/rclone.conf && chmod 600 /root/.config/rclone/rclone.conf")
os.makedirs("/content/logs", exist_ok=True)

t = time.time()
if os.environ.get("FROM_TAR"):
    # one file is much faster than 2,373 small ones
    sh(f'rclone copy "{DRIVE}/runs/clean_cv_v1/cache/images.tar" /content/data/ -q')
    DATA.mkdir(parents=True, exist_ok=True)
    sh(f"tar xf /content/data/images.tar -C {DATA}")
    sh(f'rclone copy "{DRIVE}/data/{DATASET}/metadata" {DATA}/metadata -q')
else:
    sh(f'rclone copy "{DRIVE}/data/{DATASET}" {DATA} --transfers 24 --checkers 24 --fast-list -q')
n = sum(1 for _ in (DATA / "images").rglob("*.*"))
print(f"dataset files: {n} in {time.time() - t:.0f}s", flush=True)
sh("nproc; free -g | head -2; python -c \"import torch, timm; print('torch', torch.__version__, 'timm', timm.__version__, 'cuda', torch.cuda.is_available())\"")
