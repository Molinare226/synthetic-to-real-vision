"""Freeze a reproducible grouped pilot split, after label review and before training."""
from pathlib import Path
import collections
import hashlib
import json
import random
import re
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)
records = json.loads((ROOT / "reports/audit/raw_records.json").read_text())
review = json.loads((ROOT / "data/reading_review.json").read_text())
assert {r['id'] for r in records} == set(review['readings']) | set(review['exclusions'])
retained, excluded, pixel_seen = [], dict(review["exclusions"]), {}
for r in records:
    if r['id'] in excluded:
        continue
    r['reading'] = review['readings'][r['id']]
    assert re.fullmatch(r"\d{1,8}\.\d{1,2}", r['reading'])
    assert r['reading'].replace('.', '') == r['digit_labels'], r
    im = Image.open(ROOT / r['path']).convert('RGB')
    pixel_hash = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
    if pixel_hash in pixel_seen:
        excluded[r['id']] = f"Exact decoded-pixel duplicate of {pixel_seen[pixel_hash]}"
        continue
    pixel_seen[pixel_hash] = r['id']
    r['pixel_sha256'] = pixel_hash
    small = np.asarray(im.convert('L').resize((32,32)), dtype=np.float64)
    dct = np.cos(np.pi / 32 * (np.arange(32)[None,:] + .5) * np.arange(8)[:,None])
    freq = (dct @ small @ dct.T).flatten()[1:]
    r['phash'] = ''.join('1' if x else '0' for x in (freq > np.median(freq)))
    r['domain_id'] = 'yuva_eb_lcd_unknown_device'
    retained.append(r)
parents = {r['id']:r['id'] for r in retained}
def find(k):
    while parents[k] != k:
        parents[k] = parents[parents[k]]
        k = parents[k]
    return k
def union(a,b):
    parents[find(b)] = find(a)
pairs=[]
for i,a in enumerate(retained):
    for b in retained[i+1:]:
        distance = sum(x!=y for x,y in zip(a['phash'],b['phash']))
        if a['reading'] == b['reading'] or distance <= 6:
            union(a['id'],b['id'])
            pairs.append({'a':a['id'],'b':b['id'],'phash_hamming':distance,'equal_reading':a['reading']==b['reading']})
for group in review['conservative_related_groups']:
    available = [i for i in group if i in parents]
    for i in available[1:]:
        union(available[0],i)
groups = collections.defaultdict(list)
for r in retained:
    groups[find(r['id'])].append(r['id'])
ordered = sorted(groups, key=int)
random.Random(20261215).shuffle(ordered)
nt = round(len(ordered)*.7)
nv = round(len(ordered)*.15)
assignment = {g: ('train' if i<nt else 'val' if i<nt+nv else 'test') for i,g in enumerate(ordered)}
for r in retained:
    r['group_id'] = 'capture_proxy_' + find(r['id'])
    r['split'] = assignment[find(r['id'])]
manifest = {'schema':1,'seed':20261215,'protocol':'grouped capture/reading-proxy pilot; physical device identity unavailable; NOT device-disjoint DG',
            'review_file':'data/reading_review.json','records':retained}
payload = json.dumps(manifest,indent=2,ensure_ascii=False)
(OUT/'manifest.json').write_text(payload,encoding='utf-8')
summary={'raw_photos':169,'annotated_photos':168,'retained':len(retained),'exclusions':excluded,
         'missing_annotation':['97'],'groups':len(groups),'group_sizes':sorted([len(v) for v in groups.values()],reverse=True),
         'splits':dict(collections.Counter(r['split'] for r in retained)),
         'split_groups':dict(collections.Counter(assignment.values())),
         'manifest_sha256':hashlib.sha256((OUT/'manifest.json').read_bytes()).hexdigest(),
         'near_or_equal_pairs':pairs,'group_members':groups,
         'important_limitations':['Mostly display-centric photos, not necessarily full instrument housings.',
          'Electric-meter LCD photos do not validate glucose meters or emissive LED screens.',
          'Decimal labels are assistant visual annotations, requiring independent review before publication.',
          'No verified device identities; same-device leakage cannot be ruled out by proxy grouping.']}
(ROOT/'reports/data_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['near_or_equal_pairs','group_members']},indent=2))
