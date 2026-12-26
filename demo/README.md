# Crack-photo demo: the Dalkılıç vision model in the browser

A one-page static website for the capstone project **Dalkılıç: Earthquake Emergency Response Robots** (Bahçeşehir
University, AI Engineering and Civil Engineering). You drop in a photo of a cracked concrete element, or tap one of six
example photos. The page then lists the structural elements it finds likely (Wall, Beam, Slab, Column) and rates the
visible damage of the photo (Low, Medium, High).

The model runs **inside the browser**, with ONNX Runtime Web on WebAssembly. The photo never leaves the device, and the
site needs no server code: any static host can serve the `site/` folder as it is.

- **Live page:** https://dalkilic-72-61-186-244.sslip.io
- **Code:** https://github.com/AhmedDatori/dalkilic
- **Shared folder (Google Drive):** https://drive.google.com/drive/folders/1CV7aIsEPIaDFk_fnosudnagn1BVN9ZDX

**This model is not in the robots yet.** The recorded missions on the project site use an earlier DINOv2 model. That
site's 0.90 element score was measured on 55 of the team's photos, not on the five-fold test reported here.

**Git and Drive.** In the repository this is the `demo/` folder. It holds everything except the two big files,
`site/model/crack_vits16_int8b16.onnx` (25 MB) and `site/ort/ort-wasm-simd-threaded.wasm` (15 MB). The complete copy,
with both files, is `Dalkilic_Vision_Demo_site.zip` in the shared folder under `08_Demo/`. To try it on a computer, unzip it, run `python3 -m http.server 8000` inside `site/`, and open
http://localhost:8000 (opening `index.html` directly from the disk does not work, because browsers block the model's
worker and WebAssembly files there).

![Desktop, light theme, with a result](screenshots/desktop.png)

## What is in this folder

```
demo/                                     44.1 MB in all
├── README.md                             this file
├── screenshots/                          desktop.png (light) and mobile.png (dark), with results  2.9 MB
├── site/                                 THE WEBSITE: upload this folder as it is              41.1 MB
│   ├── index.html                        the page                                              13 KB
│   ├── .nojekyll                         tells GitHub Pages to serve the files as they are
│   ├── assets/css/site.css               light and dark themes                                 21 KB
│   ├── assets/js/app.js                  the page logic; CONFIG (links, model file) at the top  16 KB
│   ├── assets/js/worker.js               the model's own thread: downloads, checks and runs it   4 KB
│   ├── assets/js/imaging.js              photo -> model input, bit-exact with predict.py         10 KB
│   ├── assets/fonts/                     Inter (2 files) + its licence (SIL OFL 1.1)           133 KB
│   ├── assets/img/favicon.svg
│   ├── examples/                         6 CC BY 4.0 photos the model never trained on + JSON  581 KB
│   ├── model/crack_vits16_int8b16.onnx   the model                                           25.04 MB
│   ├── model/LICENSE-DINOv3.md           the DINOv3 License, which covers the model file
│   ├── model/NOTICE.md                   what the file is, where it comes from, its licences
│   └── ort/                              ONNX Runtime Web 1.31.1, WebAssembly build only      15.27 MB
│       ├── ort.wasm.min.mjs, ort-wasm-simd-threaded.mjs, ort-wasm-simd-threaded.wasm (14.85 MB)
│       └── LICENSE (MIT), ThirdPartyNotices.txt
└── tools/                                the scripts that made and checked everything (Python)    49 KB
    ├── export_onnx.py                    PyTorch model -> ONNX, plus the smaller copies
    ├── parity.py                         ONNX files vs PyTorch on real photos
    ├── browser_test.py                   the real page in headless Chromium vs Python, + screenshots
    ├── decode_check.py                   JPEG and PNG decoding in the browser vs Pillow
    ├── make_examples.py                  picks and copies the example photos
    └── requirements.txt                  exact versions used
```

**Download size of a first visit:** 40 MB as stored, about 27 MB if the host compresses `.wasm` and `.onnx` (gzip:
wasm 3.8 MB, model 23.5 MB). After that the browser cache serves the files.

## How a photo is handled

1. **Decode (the page).** `createImageBitmap` with no colour-profile conversion, like Pillow, which ignores embedded
   profiles. Photos over 16 megapixels are first shrunk by the browser, because iOS Safari refuses bigger canvases.
2. **Prepare (`imaging.js`, in the worker).** These are the two steps of `predict.py`:
   - The whole photo is squashed to 384 × 384 with **Pillow's BICUBIC resize, reproduced bit for bit**: Pillow's
     filter coefficients, its 22-bit fixed-point sums, its pass order, and 8-bit rounding after each pass. Pillow 13
     runs the vertical pass first when the height shrinks by more than twice as many pixels as the width. That
     happens for narrow portrait photos: 141 of the 2,373 project photos, and 24 of the 360 test photos. Before
     `imaging.js` followed this rule, exactly those 24 came out up to 5 levels off on some pixels. Training on Colab
     and `predict.py` here both used Pillow 13.0.0.
   - Then it is divided by 255 and resized to 224 × 224 like torch
     `F.interpolate(mode='bilinear', antialias=True, align_corners=False)`, in floating point.
   - The ImageNet mean/std normalisation is inside the ONNX model.
3. **Run (`worker.js`).** ONNX Runtime Web runs in a module Web Worker, so the page stays responsive.
   - The WebAssembly engine (SIMD) and the model are downloaded with progress, and the model is checked against its
     SHA-256.
   - It uses 1 thread, or up to 4 threads if the page is cross-origin isolated (see Hosting).
4. **Show (`app.js`).**
   - **Elements in this photo:** every element at 14% or more, sorted, with bars. The first choice is always listed,
     and the others are greyed out. The 14% is the mean of the five validation thresholds (0.12 to 0.155, mean 0.137).
   - **Damage level of the photo:** Low, Medium and High with their probabilities. The top one is highlighted, and
     each listed element is marked with that one photo level, because the model has a single damage output.

## The model file

- **Source:** the project's final distilled small model, `s_kd2` (`model.safetensors`, SHA-256 `42fb40f7…`).
  It is timm `vit_small_patch16_dinov3.lvd1689m`, 21.6 M parameters, with two linear heads.
- **The site uses `site/model/crack_vits16_int8b16.onnx`, 25.0 MB** (SHA-256 `fe765f0d…`). It is ONNX opset 17 with a
  dynamic batch size.
- **Weights:** the MatMul weights are stored as int8 with one float16 scale per block of 16 input weights. The patch
  embedding and the two heads are stored as float16.
- **Speed:** ONNX Runtime turns all weights back into float32 when the model loads, so **all the maths is float32**
  and the file runs as fast as the 87 MB float32 export. After optimisation all the versions below become the
  same float32 graph.

**Scores of the model** (real photos):

| reading | element | damage level |
|---|---|---|
| five-fold test, macro F1 (the number on the page) | 72.9 ± 2.1 | 60.0 ± 2.1 |
| five-fold test, strict reading for the small models | 72.2 ± 2.9 | 59.7 ± 1.8 |
| 604 reserve photos, accuracy: this model | 69.5% | 63.1% |
| 604 reserve photos, accuracy: the same network trained on real photos only | 75.0% | 57.5% |

The model was picked by its mean validation score over all five rounds. That choice partly sees test labels, because a
validation photo of one round is a test photo of another. In the strict reading, each round picks its small model on
its own validation photos only. On the reserve photos this model is better on the damage level and worse on the element.
The reserve has unequal classes, and 223 of its 604 photos share a scene group with study photos.

**Versions tried.** Each was tested on 360 real photos: 240 study photos (20 per element × damage class, seed 0),
which are in the final model's training set, and 120 reserve photos it never trained on. So this checks the conversion
of the model, not its accuracy. Every version got the same 224 px input from `predict.py`'s own
preprocessing and was compared with the float32 PyTorch model. The rule was: keep the smallest file whose element
**and** damage first choices both agree on at least 99.5% of the photos.

| file | size | element first choice | damage first choice | same element list (14%) | largest \|Δp\| element / damage | rule |
|---|---|---|---|---|---|---|
| float32 | 86.7 MB | 360/360 | 360/360 | 100% | 0.000002 / 0.000006 | passes |
| float16 weights | 43.6 MB | 360/360 | 360/360 | 100% | 0.0007 / 0.0009 | passes |
| **int8, blocks of 16 (used)** | **25.0 MB** | **359/360 (99.72%)** | **359/360 (99.72%)** | **99.44%** | **0.015 / 0.016** | **passes: smallest** |
| int8, blocks of 32 | 23.7 MB | 359/360 (99.72%) | 357/360 (99.17%) | 98.89% | 0.018 / 0.021 | fails (damage) |
| int8, blocks of 64 | 23.0 MB | 359/360 (99.72%) | 357/360 (99.17%) | 99.44% | 0.021 / 0.026 | fails (damage) |
| int8, one scale per channel | 22.3 MB | 357/360 (99.17%) | 356/360 (98.89%) | 97.78% | 0.032 / 0.032 | fails |
| int8 dynamic (int8 maths too) | 23.4 MB | 315/360 (87.5%) | 257/360 (71.4%) | 58.3% | 0.65 / 0.70 | fails |

For the chosen file, split by photo set: on the study photos it agrees on 240/240 for the element and 239/240 for the
damage level; on the reserve photos, 119/120 and 120/120. If the extra download does not matter, the float16-weights
file (43.6 MB) agrees on all 360. To use it, change `CONFIG.model` in `app.js` (its url, bytes and sha256).

## Measured in a real browser

`tools/browser_test.py` opens the real page in headless Chromium 160 (Playwright), serving it with
`python3 -m http.server` on 127.0.0.1. It runs the same 360 photos (WebP files) through
`window.crackDemo.classify`, which is the page's own decoding, preparation and model.

| measured on the 360 photos | result |
|---|---|
| 384 × 384 image the same as Pillow's (`predict.py`) | **360/360, byte for byte** |
| 224 × 224 input, largest difference to torch | 0.000007 (float rounding) |
| same answers as the same ONNX file in Python | element 360/360, damage 360/360, same element list 360/360; largest \|Δp\| 0.00001 / 0.00002 |
| same first choice as PyTorch float32 | **element 359/360 (99.72%), damage 359/360 (99.72%)**, both 358/360 (99.44%); same element list 99.44% |
| the same, by photo set | study: element 240/240, damage 239/240; reserve: element 119/120, damage 120/120 |
| speed: headless Chrome, one thread, a busy 4-core machine | page and model ready in 7.9 s; per photo, median 58 ms to prepare and 639 ms for the model |
| other checks | the file input and the example buttons work; no console errors or warnings |

So the browser adds nothing to the small gap to PyTorch: that gap is the int8 file's, measured above.

**JPEG and PNG** (`tools/decode_check.py`): 20 of the photos were saved as JPEG (quality 90) and as PNG. Chrome's
384 px images match Pillow's for 20/20 JPEG and 20/20 PNG files, and so do the answers.

**The example photos** were picked by a rule fixed before the model saw them (`tools/make_examples.py`), not by the
model's answers. They come only from the project's openly licensed (CC BY 4.0) research datasets, because many of the
other photos may not be re-shared. They are reserve photos the model never trained on, with no photo of the same scene
in its training set, and with no people, watermark, writing or inspection marks. One was drawn with seed 0 for each of
six element × damage cells, which hold all four elements and each damage level twice. Some cells had
few candidates: one each for Beam · High and Slab · Low, five each for Slab · Medium and Column · High. The EPFL
lap-splice set was allowed too, but every candidate from it carries crack marks in red pen.

The labels are the project's, not the dataset authors', and some are debatable. The model's first element matches the
label on 3 of 6 (Beam · High is a near tie: Column 44.5%, Beam 44.2%), and the label is in the list on 5 of 6. Its
damage level matches on 3 of 6. So the examples show misses as well as hits, as the real model makes them.

| example | project label | the model says |
|---|---|---|
| da_9545bac0f815 | Wall, Low | Wall 90%; Low 59% |
| da_8249c04d3e1c | Wall, Medium | Column 60%, Wall 24%; Low 83% |
| da_37e7956f0511 | Beam, High | Column 44%, Beam 44%; Medium 67% |
| da_22d05cacc089 | Slab, Low | Slab 89%; Low 64% |
| da_e2b484e33a6a | Slab, Medium | Slab 89%; Low 76% |
| da_94e0c5452b77 | Column, High | Beam 67%, Slab 20%; High 80% |

## Rebuilding the model file and the checks

Everything runs on a CPU, with no GPU and no Colab. The longest steps are the parity run and the 360-photo browser
test, about 5 to 10 minutes each on a busy 4-core machine.

```bash
cd demo
# 1. Python 3.12 with CPU-only torch (the default torch wheel pulls 5 GB of CUDA)
uv venv -p 3.12 work/venv
uv pip install -p work/venv --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
uv pip install -p work/venv -r tools/requirements.txt
work/venv/bin/playwright install chromium          # or pass --chrome /path/to/chrome to the browser tools

# 2. The inputs, from the shared folder: the final distilled small model -> work/model, split.csv -> work/
#    The real photos are not shared, because many come from sources that forbid re-sharing or state no licence.
#    Graders can ask the team for access: put them in work/photos/images/<element>/<level>/<id>.webp

# 3. Export, and make the smaller copies
work/venv/bin/python tools/export_onnx.py --model-dir work/model --out work/onnx

# 4. Parity on 360 real photos; also writes work/ref (inputs and answers) for the browser test
work/venv/bin/python tools/parity.py --model-dir work/model --images work/photos --split work/split.csv \
    --onnx work/onnx/*.onnx --ref-dir work/ref --ref-onnx work/onnx/crack_int8b16.onnx --out work/parity.json

# 5. Put the chosen file in the site; if it changed, update bytes and sha256 in CONFIG.model (app.js) and NOTICE.md
cp work/onnx/crack_int8b16.onnx site/model/crack_vits16_int8b16.onnx
work/venv/bin/python tools/parity.py --from-ref work/ref --onnx site/model/crack_vits16_int8b16.onnx \
    --ref-onnx site/model/crack_vits16_int8b16.onnx --out work/parity_site.json

# 6. The browser checks, and new screenshots
work/venv/bin/python tools/browser_test.py --site site --ref work/ref --images work/photos \
    --out work/browser.json --screenshots screenshots
work/venv/bin/python tools/decode_check.py --site site --ref work/ref --images work/photos --out work/decode.json

# 7. (only to pick the example photos again)
work/venv/bin/python tools/make_examples.py --split work/split.csv --images work/photos \
    --train-ids work/model/train_ids.csv --out site/examples
```

`work/` holds big data only. Do not put it in git, and delete it when done.

## Hosting

The `site/` folder is the whole website. There is no build step: upload it as it is.

- **Try it locally:** run `python3 -m http.server 8000 --bind 127.0.0.1 -d site`, then open http://127.0.0.1:8000/.
  Opening `index.html` straight from the disk does not work, because module workers need http.
- **GitHub Pages:**
  1. Put the *contents* of `site/` at the root of a repository, or in a `docs/` folder.
  2. In Settings → Pages, choose that branch and folder.
  - `.nojekyll` is already there.
  - Every file is under GitHub's 100 MB limit; the biggest is the 25 MB model. Do **not** use Git LFS for the model:
    Pages serves the LFS pointer, not the file.
  - Pages cannot set the headers that allow threads, so the model runs on one thread there. That works: in our
    one-thread test a photo took about 0.7 s.
- **Netlify, Cloudflare Pages, an S3 bucket, nginx, Caddy:** upload or serve the folder as it is.
- **What the host must do:**
  - **HTTPS** (or localhost): the browser computes the model's SHA-256 only in a secure context. Over plain http the
    check is skipped, and the page still works.
  - **`.mjs` served as JavaScript.** Python's server, GitHub Pages and the usual hosts already do this. A server that
    sends `.mjs` as `application/octet-stream` breaks the page: add `mjs` to its JavaScript type (for nginx, in
    `mime.types`).
  - **Optional, for up to 4 threads:** send `Cross-Origin-Opener-Policy: same-origin` and
    `Cross-Origin-Embedder-Policy: require-corp`. Every file is same-origin, so nothing breaks.
  - **Optional:** compress `.wasm` and `.onnx` with gzip or brotli, about a third less to download.
- **The links** to Drive, GitHub and the main site are in **one CONFIG object at the top of
  `site/assets/js/app.js`**. A link that is still a placeholder (it starts
  with `#` or `@@`) shows a "soon" badge and does nothing when clicked. The same addresses stand in `index.html` for
  visitors without JavaScript, so change them in both files.

## Licences and notices

- **The model** is a fine-tuned derivative of Meta's DINOv3 ViT-S/16 and is distributed under the **DINOv3 License**.
  A copy sits next to the file (`site/model/LICENSE-DINOv3.md`, the official text, last updated 19 August 2025),
  together with `NOTICE.md`.
  - The licence asks for three things: give a copy of the licence with any copy of the model, acknowledge DINOv3 in
    publications, and keep within its use limits. The limits rule out military, warfare, nuclear and weapons uses,
    among others (section 1.b.v).
  - The licence has **no fixed attribution wording**. The footer says "Built with DINOv3", as asked, and links to the
    licence.
- **The teacher model** NVIDIA C-RADIOv4 is under the NVIDIA Open Model License (linked in the footer and in
  `NOTICE.md`). The site holds no RADIO weights.
- **ONNX Runtime Web:** MIT licence; `site/ort/LICENSE` and `ThirdPartyNotices.txt`.
- **Inter font:** SIL Open Font License 1.1 (`site/assets/fonts/OFL-Inter.txt`).
- **Example photos:** six photos from two research datasets under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), resized and converted to WebP. The credits are on the page
  and in `site/examples/examples.json`:
  - Pengwei Guo, Yi Bao (2025), "MDMCS: A Benchmark Dataset for Multi-Damage Monitoring of Concrete Structures",
    Mendeley Data, https://doi.org/10.17632/6x4dzzrs2h.2 (five photos);
  - Jiehui Wang (2026), "Reinforced concrete structure segmentation dataset 1841", Mendeley Data,
    https://doi.org/10.17632/yfhwfcrfmk.1 (the Column · High photo).
- **The project's code:** No open-source licence has been chosen yet; all rights reserved by the team.
- **Privacy:** the photo is processed in the browser and never uploaded. The page makes no request to any other site:
  no analytics, no CDN, no web fonts from elsewhere.

## Limits and known differences

- **The page shows the model as it is.** It knows four elements and three damage levels, and anything else is forced
  into these classes. The damage level is for the whole photo and describes visible cracking. It is not a safety
  verdict: an engineer decides. A damage level per element is future work.
- **Phone photos taken sideways:** the browser turns them upright from their EXIF tag, so the model sees what the user
  sees. `predict.py` reads the stored pixels as they are, so for such photos the two can differ. This is on purpose.
- **Photos over 16 megapixels** are shrunk by the browser first, so they are no longer bit-exact with Pillow.
- **Colour profiles:** the page asks the browser not to convert colours, as Pillow does not. A browser that converts
  anyway, for example a wide-gamut iPhone photo in some browsers, gives slightly different pixels.
- **Transparent PNGs:** the browser canvas can lose or change the colour under transparent pixels, while Pillow
  keeps it, so such files may differ. Photos are not transparent.
- **Pillow version:** the 384 px step matches Pillow 13.0.0, the version used for training. Another Pillow version
  with a different pass rule could round a few pixels differently.
- **Browsers:** the page needs module Web Workers and WebAssembly SIMD, which current Chrome, Edge, Firefox and Safari
  have. If they are missing, the page says that the model could not start. It was tested only in Chrome 160 (headless).
- **Speed** depends on the device. It was measured only in headless Chrome on a busy 4-core machine, at about 0.7 s per
  photo on one thread. Phones were not tested.
