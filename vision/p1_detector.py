# Dalkılıç capstone, final vision round, phase 1: AI-image detector scores with Community Forensics (Colab). See vision/README.md.
"""Phase 1c (rule of 18 Dec): score every real photo and the generated test images with the
Community Forensics detector (OwensLab/commfor-model-384, Park & Owens CVPR 2025), using the authors'
own model class and their own test preprocessing (Resize 440 short side, CenterCrop 384, ImageNet norm).
Also scores the generated test images with the five comparison detectors from p1_gpu.py (real photos
were already scored there). Runs on Colab.
env: CF_CODE (authors' repo), CV_DATA, POS_DIR, DET_OUT"""
import csv, json, os, sys, time
import torch
from PIL import Image

CF = os.environ.get('CF_CODE', '/content/cf'); sys.path.insert(0, CF)
DATA = os.environ.get('CV_DATA', '/content/data'); POS = os.environ.get('POS_DIR', '/content/pos')
OUT = os.environ.get('DET_OUT', '/content/exp/01_audit/detector'); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)

import argparse, models, dataloader as dl
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

dev = 'cuda'
cfg = json.load(open(hf_hub_download('OwensLab/commfor-model-384', 'config.json')))
log('config', cfg)
m = models.ViTClassifier(model_size=cfg['model_size'], input_size=cfg['input_size'], patch_size=cfg['patch_size'], device=dev)
sd = load_file(hf_hub_download('OwensLab/commfor-model-384', 'model.safetensors'))
res = m.load_state_dict(sd, strict=False)
report = dict(missing=list(res.missing_keys), unexpected=list(res.unexpected_keys), n_tensors=len(sd),
              params=sum(p.numel() for p in m.parameters()))
log('load report', report)
assert not res.missing_keys and not res.unexpected_keys, 'weights did not load cleanly'
m.eval()
args = argparse.Namespace(input_size=cfg['input_size'])
tf = dl.get_transform(args, mode='test')

# sanity: the authors' DALL-E 2 test images should score high
tests = sorted(f for f in os.listdir(os.path.join(CF, 'test_images')) if f.endswith('.png'))
with torch.no_grad():
    x = torch.stack([tf(Image.open(os.path.join(CF, 'test_images', f)).convert('RGB')) for f in tests]).to(dev)
    report['authors_test_images'] = dict(zip(tests, torch.sigmoid(m(x)).squeeze(1).tolist()))
log('authors test images', report['authors_test_images'])

items = [('real', r['image_id'], os.path.join(DATA, r['relative_path'])) for r in csv.DictReader(open(os.path.join(DATA, 'labels.csv')))]
items += [('generated', r['pos_id'], os.path.join(POS, 'img', r['pos_id'] + '.webp')) for r in csv.DictReader(open(os.path.join(POS, 'positives.csv')))]
from concurrent.futures import ThreadPoolExecutor
def load(it): return tf(Image.open(it[2]).convert('RGB'))
scores = []
t0 = time.time()
with ThreadPoolExecutor(8) as ex, torch.no_grad():
    for i in range(0, len(items), 64):
        b = items[i:i + 64]
        x = torch.stack(list(ex.map(load, b))).to(dev)
        p = torch.sigmoid(m(x).float()).squeeze(1).tolist()
        scores += [(s, iid, pp) for (s, iid, _), pp in zip(b, p)]
report['seconds'] = round(time.time() - t0, 1)
with open(os.path.join(OUT, 'commfor_scores.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['set', 'id', 'p_ai']); w.writerows(scores)
json.dump(report, open(os.path.join(OUT, 'commfor_load.json'), 'w'), indent=1)
log('commfor scored', len(scores))

# comparison detectors on the generated test images (the real photos were scored by p1_gpu.py)
from transformers import pipeline
DET = ['Organika/sdxl-detector', 'umm-maybe/AI-image-detector', 'Ateeqq/ai-vs-human-image-detector',
       'haywoodsloan/ai-image-detector-deploy', 'dima806/ai_vs_real_image_detection']
FAKE_WORDS = ("artificial", "ai", "fake", "generated", "sd", "synthetic")  # same as p1_gpu.py
pos = [it for it in items if it[0] == 'generated']
with open(os.path.join(OUT, 'others_generated.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['detector', 'id', 'p_ai'])
    for d in DET:
        try:
            pipe = pipeline('image-classification', model=d, device=0)
            labels = list(pipe.model.config.id2label.values())
            ail = [l for l in labels if any(wd == l.lower() or l.lower().startswith(wd) for wd in FAKE_WORDS)]
            for i in range(0, len(pos), 32):
                ims = [Image.open(p).convert('RGB') for _, _, p in pos[i:i + 32]]
                for (_, iid, _), out in zip(pos[i:i + 32], pipe(ims, top_k=None)):
                    w.writerow([d, iid, sum(o['score'] for o in out if o['label'] in ail)])
            log(d, 'done', ail); del pipe; torch.cuda.empty_cache()
        except Exception as e:
            log(d, 'FAILED', repr(e))
log('DETECTOR_DONE')
