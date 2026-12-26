# Dalkılıç capstone, final vision round, phase 1: exclusion decisions (duplicates, not photographs, detector) -> exclusions.csv, group_pairs.csv. See vision/README.md.
"""Phase 1 decisions -> exclusions.csv and group_pairs.csv (light work).
Inputs: image_table.csv, pairs.csv (+ optional rotation pairs), pair_review.csv (image_a,image_b,verdict S/G/N,sheet,pos),
        not_photo.csv (image_id,reason), detector_decisions.csv (image_id,score,cutoff,source,vouch,decision,evidence)
Rules: S = same photo -> keep the copy with most pixels (prefer one not already excluded), set the others aside;
       S and G pairs both go to group_pairs.csv so that copies/scenes stay in one fold group.
usage: python p1_decide.py OUT_DIR IMAGE_TABLE PAIR_REVIEW NOT_PHOTO DETECTOR_DECISIONS"""
import csv, os, sys
from collections import defaultdict

out, table, review, notphoto, detdec = sys.argv[1:6]
tab = {r['image_id']: r for r in csv.DictReader(open(table))}
px = {i: int(r['width']) * int(r['height']) for i, r in tab.items()}
excl = {}  # image_id -> (reason, evidence, confidence)
for r in csv.DictReader(open(notphoto)):
    excl[r['image_id']] = ('not a photograph', r['reason'], 'high')
for r in csv.DictReader(open(detdec)):
    if r['decision'] == 'set aside':
        excl.setdefault(r['image_id'], ('possibly AI-generated (detector flag, origin cannot vouch)',
                                         f"{r['detector']} score {float(r['score']):.3f} >= cut-off {float(r['cutoff']):.4f}; source {r['source']}; {r['evidence']}", 'low'))
rev = list(csv.DictReader(open(review)))
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
for r in rev:
    if r['verdict'] == 'S': parent[find(r['image_a'])] = find(r['image_b'])
comp = defaultdict(list)
for x in list(parent): comp[find(x)].append(x)
dup_rows = []
for members in comp.values():
    if len(members) < 2: continue
    keep = max(members, key=lambda i: (i not in excl, px[i], i))
    labels = sorted({tab[m]['label_id'] for m in members})
    for m in members:
        if m == keep: continue
        ev = f"same photo as {keep} ({tab[keep]['width']}x{tab[keep]['height']}, kept: larger); this copy {tab[m]['width']}x{tab[m]['height']}"
        if len(labels) > 1: ev += f"; copies carry different labels {labels}"
        if m in excl: excl[m] = (excl[m][0] + ' + duplicate', excl[m][1] + ' | ' + ev, excl[m][2])
        else: excl[m] = ('duplicate (same photo)', ev, 'high')
        dup_rows.append((m, keep, len(members), '|'.join(labels)))
with open(os.path.join(out, 'exclusions.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['image_id', 'reason', 'evidence', 'confidence', 'label_id', 'source'])
    for i in sorted(excl): w.writerow([i, *excl[i], tab[i]['label_id'], tab[i]['source']])
with open(os.path.join(out, 'group_pairs.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['image_a', 'image_b', 'why'])
    for r in rev:
        if r['verdict'] in 'SG': w.writerow([r['image_a'], r['image_b'], 'same photo' if r['verdict'] == 'S' else 'same scene'])
with open(os.path.join(out, 'duplicate_sets.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['set_aside', 'kept', 'set_size', 'labels_in_set']); w.writerows(dup_rows)
from collections import Counter
cnt = Counter(tab[i]['label_id'] for i in tab); ex = Counter(tab[i]['label_id'] for i in excl)
print('excluded', len(excl), Counter(v[0] for v in excl.values()))
print('per class left:', {int(k): cnt[k] - ex[k] for k in sorted(cnt, key=int)}, 'min', min(cnt[k] - ex[k] for k in cnt))
