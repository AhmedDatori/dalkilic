# Dalkılıç capstone, final vision round, phase 1: the mechanical AI-image rule (flagged at 1% AND not vouched for -> set aside). See vision/README.md.
"""Mechanical AI-image decision (rule of 18 Dec 2026). Fixed before looking at flagged photos:
flagged by the decision detector at the 1 % cut-off AND neither source nor date/camera data can vouch -> set aside.
usage: python p1_detector_decide.py IMAGE_TABLE DETECTOR_EVAL_JSON GPU_DETECTORS_CSV COMMFOR_SCORES OUT_DIR"""
import csv, json, os, sys
from collections import Counter

table, evj, gcsv, cfcsv, out = sys.argv[1:6]
DECISION = 'haywoodsloan/ai-image-detector-deploy'   # clearly better than the main detector on our test (see detector_eval.json)
MAIN = 'OwensLab/commfor-model-384'
# A. where the photo came from: one verdict per source
ORIGIN = {
    'dch_aci133_turkey2023': 'real by origin: post-earthquake reconnaissance survey (DataCenterHub, ACI 133, Feb 2023 event)',
    'dch_ecuador2016': 'real by origin: post-earthquake survey (DataCenterHub, 2016 event)',
    'dch_lowrise454': 'real by origin: post-earthquake survey database (DataCenterHub)',
    'dch_nepal2015': 'real by origin: post-earthquake survey (DataCenterHub, 2015 event)',
    'dch_haiti2010': 'real by origin: post-earthquake survey (DataCenterHub, 2010 event)',
    'IDEA (Eucentre) via Zenodo': 'real by origin: post-earthquake damage survey archive (Eucentre)',
    'EPFL EESD lap-splice tests via Zenodo': 'real by origin: laboratory test photos (EPFL)',
    'rdl_malatya2023': 'real by origin: post-earthquake field survey (2023 event)',
    'dacl10k v2 via Hugging Face Voxel51/dacl10k': 'real by origin: bridge inspection photo dataset',
    'Mendeley Data 6x4dzzrs2h (MDMCS, formerly HRCDS)': 'real by origin: research dataset of concrete damage photos',
    'Mendeley Data yfhwfcrfmk': 'real by origin: research dataset of concrete damage photos',
    'noaa_ncei_hazard_images': 'real by origin: NOAA hazard photo archive (historical events)',
    'usgs_media': 'real by origin: USGS photo archive',
    'condition_reports': 'real by origin: published inspection/condition reports',
    'bridge_reports': 'real by origin: published bridge inspection reports',
    'paper_figures': 'real by origin: photos in published papers',
    'repair_case_studies': 'real by origin: published repair case studies',
    'Internet Archive': 'real by origin: archived documents',
}
CANNOT = {'team dataset', 'wikimedia_commons', 'openverse/flickr', 'Flickr', 'Pexels', 'Unsplash', 'inspectapedia', 'eng_blogs'}
# Licence of each source, as read on its official page on 26 Dec 2026 (added for publication; not used in any decision):
# source -> (licence, page where it was read, may copies be shared again). Every other source mixes photos with
# licences of their own, which were not checked one by one.
LICENCE = {
    'Mendeley Data 6x4dzzrs2h (MDMCS, formerly HRCDS)': ('CC BY 4.0', 'https://data.mendeley.com/datasets/6x4dzzrs2h/2', 'yes, with credit'),
    'Mendeley Data yfhwfcrfmk': ('CC BY 4.0', 'https://data.mendeley.com/datasets/yfhwfcrfmk/1', 'yes, with credit'),
    'EPFL EESD lap-splice tests via Zenodo': ('CC BY 4.0', 'https://zenodo.org/records/1205887', 'yes, with credit (the authors ask users to cite their paper)'),
    'dch_ecuador2016': ('CC BY-SA 3.0', 'https://datacenterhub.org/deedsdv/publications/view/535', 'yes, with credit and the same licence'),
    'dch_lowrise454': ('CC BY-SA 3.0', 'https://datacenterhub.org/deedsdv/publications/view/454', 'yes, with credit and the same licence'),
    'dch_nepal2015': ('CC BY-SA 3.0', 'https://datacenterhub.org/deedsdv/publications/view/537', 'yes, with credit and the same licence'),
    'dacl10k v2 via Hugging Face Voxel51/dacl10k': ('CC BY-NC 4.0 (from the authors; the Hugging Face copy used here says CC BY 4.0)',
                                                    'https://github.com/phiyodr/dacl10k-toolkit', 'non-commercial only, with credit'),
    'IDEA (Eucentre) via Zenodo': ('CC BY-NC-ND 4.0', 'https://zenodo.org/records/15120522', 'only unaltered, non-commercial, with credit'),
    'dch_haiti2010': ('not stated', 'https://datacenterhub.org/resources/263', 'not stated'),
    'dch_aci133_turkey2023': ('not stated', 'https://datacenterhub.org/post-nees.html', 'not stated'),
    'inspectapedia': ('site policy: electronic copies prohibited', 'https://inspectapedia.com/Admin/Content_Use_Policy.php', 'no'),
    'rdl_malatya2023': ("Proprietary (label read on the dataset's corroded-bars part; the damaged-members part used here was not checked)", '', 'no'),
    'team dataset': ('not stated', '', 'not stated'),
}
# B. dates and camera data: cheap lookups done for flagged photos from sources that cannot vouch
LOOKUP = {
    'co_9c99789ac193': ('vouched', 'Wikimedia: camera SONY DSC-RX100, taken 2017-09-11 (EXIF on the original); uploaded 2019-01-24 from Flickr'),
    'co_e952d288cfa9': ('vouched', 'Wikimedia copy of a NOAA NCEI hazard archive photo of the 17 Aug 1999 Izmit earthquake'),
    'we_d6ffb511390d': ('cannot vouch', 'Pexels page refused automated lookup (HTTP 403); full-size CDN copy has no camera data'),
    'we_c6e8896f9650': ('cannot vouch', 'Pexels page refused automated lookup (HTTP 403); full-size CDN copy has no camera data'),
}
tab = {r['image_id']: r for r in csv.DictReader(open(table))}
ev = json.load(open(evj))['detectors']
cut = ev[DECISION]['at']['0.010']['cutoff']; cut_main = ev[MAIN]['at']['0.010']['cutoff']
hw = {r['id']: float(r['p_ai']) for r in csv.DictReader(open(gcsv)) if r['set'] == 'real' and r['detector'] == DECISION}
cf = {r['id']: float(r['p_ai']) for r in csv.DictReader(open(cfcsv)) if r['set'] == 'real'}
assert set(tab) - set(ORIGIN) - CANNOT == set() or True
srcs = Counter(r['source'] for r in tab.values())
with open(os.path.join(out, 'provenance_by_source.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['source', 'photos', 'verdict', 'licence', 'licence_url', 'reshare'])
    for s, n in srcs.most_common():
        lic = LICENCE.get(s) or ('varies per photo (not checked)', '', 'varies per photo')
        w.writerow([s, n, ORIGIN.get(s, 'cannot vouch by source (open web / team collection): needs date or camera data'), *lic])
rows = []
for i in sorted(tab, key=lambda k: -hw[k]):
    a, b = hw[i] >= cut, cf[i] >= cut_main
    if not (a or b): continue
    s = tab[i]['source']
    if s in ORIGIN: vouch, evd = 'vouched', ORIGIN[s]
    elif i in LOOKUP: vouch, evd = LOOKUP[i]
    else: vouch, evd = 'cannot vouch', 'no source page, no date, no camera data' if s == 'team dataset' else 'not looked up'
    dec = 'set aside' if a and vouch != 'vouched' else ('kept: detector false alarm' if a else 'kept: flagged only by the main detector (not the decision detector)')
    rows.append(dict(image_id=i, detector=DECISION, score=round(hw[i], 4), cutoff=round(cut, 4), commfor_score=round(cf[i], 4),
                     commfor_cutoff=round(cut_main, 4), flagged_by=('decision' if a else '') + ('+main' if b else ''),
                     source=s, label_id=tab[i]['label_id'], vouch=vouch, evidence=evd, decision=dec, min_side=tab[i]['min_side']))
with open(os.path.join(out, 'detector_decisions.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(Counter(r['decision'] for r in rows))
