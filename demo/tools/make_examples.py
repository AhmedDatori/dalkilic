#!/usr/bin/env python3
"""Pick the demo's example photos and copy them into site/examples/.

The rule, fixed before the model saw any of the photos (its answers play no part in the choice):
  1. Openly licensed: only the three CC BY 4.0 research sets in SOURCES. The project's other photos have licences that
     forbid or do not state re-sharing, so none of them is on the page.
  2. Never trained on: reserve photos, with no study photo in the same scene group, and not in the model's train_ids.csv.
  3. Clean pictures: no people, no watermark, no writing, signs or painted inspection marks. All 52 photos that pass 1
     and 2 were looked at; the ones left out are in LEFT_OUT with the reason. The lap-splice photos from EPFL that pass
     1 and 2 all carry crack marks in red pen, so none of them remains.
  4. One photo per element x damage cell in CELLS, drawn with a fixed seed from the sorted candidates. The six cells
     hold the four elements and each damage level twice. Some cells have a single candidate.
Files are copied byte for byte from the project's photo set (already resized and converted to WebP there, no metadata).

    python tools/make_examples.py --split split.csv --images IMAGES_DIR --train-ids MODEL_DIR/train_ids.csv \
        --out site/examples
"""
import argparse
import collections
import csv
import json
import random
import shutil
from pathlib import Path

SOURCES = {     # the name in split.csv -> the credit shown on the page (titles, authors and licences as on the DOI pages)
    'Mendeley Data 6x4dzzrs2h (MDMCS, formerly HRCDS)': dict(
        key='mdmcs', short='Guo & Bao, 2025',
        title='MDMCS: A Benchmark Dataset for Multi-Damage Monitoring of Concrete Structures',
        authors='Pengwei Guo, Yi Bao', year=2025, publisher='Mendeley Data', doi='10.17632/6x4dzzrs2h.2'),
    'Mendeley Data yfhwfcrfmk': dict(
        key='rc1841', short='Wang, 2026',
        title='Reinforced concrete structure segmentation dataset 1841',
        authors='Jiehui Wang', year=2026, publisher='Mendeley Data', doi='10.17632/yfhwfcrfmk.1'),
    'EPFL EESD lap-splice tests via Zenodo': dict(
        key='epfl', short='Tarquini et al., 2018',
        title='Uniaxial Cyclic Tests on Reinforced Concrete Members with Lap Splices',
        authors='Danilo Tarquini, João Pacheco Almeida, Katrin Beyer', year=2018, publisher='Zenodo',
        doi='10.5281/zenodo.1205887'),
}
LICENCE = dict(licence='CC BY 4.0', licence_url='https://creativecommons.org/licenses/by/4.0/',
               changes='resized and converted to WebP')

LEFT_OUT = {
    'da_02903fab36f4': 'handwriting on the concrete',
    'da_1957fe866505': 'painted inspection line',
    'da_25c920af961a': 'painted inspection marks',
    'da_55bb4163f186': 'handwriting on the concrete',
    'da_a183460ce04f': 'crack marks in red pen (EPFL)',
    'da_cf3f5969df37': 'crack marks in red pen (EPFL)',
    'da_cf4960b40e8c': 'coloured crack marks drawn on the member',
    'da_f5996c071d36': 'crack marks in red pen (EPFL)',
    'da_fc83accb5906': 'signs with writing on the column',
}

CELLS = [('Wall', 'Low'), ('Wall', 'Medium'), ('Beam', 'High'), ('Slab', 'Low'), ('Slab', 'Medium'), ('Column', 'High')]

# Alt text: what the photo shows, written after looking at the drawn photos (it does not judge the labels).
ALT = {
    'da_9545bac0f815': 'A grey wall with a large patch where the plaster has come off, just above the ground.',
    'da_8249c04d3e1c': 'A concrete surface with a shallow broken patch that shows the stones in the concrete, crossed by a dark crack.',
    'da_37e7956f0511': 'A weathered concrete beam resting on a post, with a rusty bar showing where the concrete has broken off.',
    'da_22d05cacc089': 'A pale concrete surface with a small broken patch and one rusty bar showing.',
    'da_e2b484e33a6a': 'A rough concrete surface seen at a low angle, with several places where the top layer has flaked off.',
    'da_94e0c5452b77': 'The edge of a concrete member that has lost its cover, with rows of rusty bars showing.',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--split', required=True, type=Path, help='split.csv (results/02_splits in the repository)')
    ap.add_argument('--images', required=True, type=Path, help='folder with images/<element>/<level>/<id>.webp')
    ap.add_argument('--train-ids', required=True, type=Path, help="the final model's train_ids.csv")
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    from PIL import Image

    rows = list(csv.DictReader(open(a.split, encoding='utf-8')))
    roles = collections.defaultdict(set)
    for r in rows:
        roles[r['group']].add(r['role'])
    train = {r['image_id'] for r in csv.DictReader(open(a.train_ids, encoding='utf-8'))}
    unseen = [r for r in rows if r['role'] == 'reserve' and r['source'] in SOURCES
              and 'subset' not in roles[r['group']] and r['image_id'] not in train]
    cand = [r for r in unseen if r['image_id'] not in LEFT_OUT]
    print(f'{len(unseen)} openly licensed photos the model never saw, {len(cand)} after the visual check')
    rng = random.Random(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob('*.webp'):
        old.unlink()
    items = []
    for el, lv in CELLS:
        pool = sorted((r for r in cand if r['element'] == el and r['damage_level'] == lv), key=lambda r: r['image_id'])
        r = rng.choice(pool)
        dst = a.out / f"{r['image_id']}.webp"
        shutil.copyfile(a.images / r['relative_path'], dst)
        w, h = Image.open(dst).size
        items.append(dict(id=r['image_id'], file=f'examples/{dst.name}', element=el, damage=lv, width=w, height=h,
                          bytes=dst.stat().st_size, pool=len(pool), source=SOURCES[r['source']]['key'],
                          alt=ALT.get(r['image_id'], f'A photo of a damaged {el.lower()}.')))
        print(f"{el:7s} {lv:7s} {r['image_id']}  {items[-1]['source']}  ({len(pool)} candidates)  {w}x{h}")
    used = {i['source'] for i in items}
    credit = {s['key']: dict({k: v for k, v in s.items() if k != 'key'}, url=f"https://doi.org/{s['doi']}", **LICENCE)
              for s in SOURCES.values() if s['key'] in used}
    note = (f'Reserve photos from CC BY 4.0 research datasets: never used to train the model, and no photo of the same '
            f'scene in its training set. One per element x damage cell, drawn with seed {a.seed}, not by the model\'s '
            f'answers (rule: tools/make_examples.py). Labels are the project\'s, not the dataset authors\'.')
    (a.out / 'examples.json').write_text(json.dumps(dict(note=note, sources=credit, items=items), indent=1,
                                                    ensure_ascii=False), encoding='utf-8')
    print(f'{len(items)} examples -> {a.out}')


if __name__ == '__main__':
    main()
