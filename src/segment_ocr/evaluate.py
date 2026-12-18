"""Evaluate frozen checkpoints once on the same grouped holdout."""
import json
import hashlib
import statistics
from pathlib import Path
from PIL import Image
from .data import load_records,reading_crop
from .models import ROOT
from .metrics import string_metrics,box_iou
from .predict import Pipeline,overlay

def main():
    output=ROOT/'reports/holdout_results.json'
    if output.exists():raise RuntimeError('Holdout report already exists; preserve the original evaluation.')
    records=load_records('test');pipeline=Pipeline()
    manifest_hash=hashlib.sha256((ROOT/'data/processed/manifest.json').read_bytes()).hexdigest()
    if manifest_hash!=pipeline.manifest_sha256:raise ValueError('Current split differs from the trained split')
    # Warm-up on TRAIN images only, before timing any holdout example.
    train=load_records('train')[0]
    for kind in ['cnn','vit']:
        image=Image.open(ROOT/train['path']).convert('RGB')
        for _ in range(3):pipeline.predict(image,kind)
    rows=[]
    for r in records:
        image=Image.open(ROOT/r['path']).convert('RGB')
        row={'id':r['id'],'group_id':r['group_id'],'path':r['path'],'target':r['reading'],'target_box':r['box'],'models':{}}
        for kind in ['cnn','vit']:
            result=pipeline.predict(image,kind)
            oracle=pipeline.read_crop(reading_crop(image,r['box']),kind)
            result['oracle_prediction']=oracle
            result['iou']=box_iou(result['box_xyxy'],r['box']) if result['box_xyxy'] else 0.
            row['models'][kind]=result
            preview=ROOT/f'artifacts/holdout/{kind}_{r["id"]}.jpg'
            preview.parent.mkdir(parents=True,exist_ok=True)
            overlay(image,result).save(preview,quality=90)
        rows.append(row)
    summaries={}
    for kind in ['cnn','vit']:
        summaries[kind]={
            'oracle_crop':string_metrics([{'target':r['target'],'prediction':r['models'][kind]['oracle_prediction']} for r in rows]),
            'end_to_end':string_metrics([{'target':r['target'],'prediction':r['models'][kind]['reading'] or ''} for r in rows]),
            'latency_ms_median':statistics.median(r['models'][kind]['latency_ms'] for r in rows),
            'latency_ms_mean':statistics.mean(r['models'][kind]['latency_ms'] for r in rows),
            'failed_ids':[r['id'] for r in rows if r['target']!=r['models'][kind]['reading']]}
    ious=[r['models']['cnn']['iou'] for r in rows]
    result={'protocol':'Frozen grouped capture/reading-proxy holdout, not verified device-disjoint DG',
            'manifest_sha256':hashlib.sha256((ROOT/'data/processed/manifest.json').read_bytes()).hexdigest(),
            'checkpoints':{name:hashlib.sha256((ROOT/f'artifacts/{name}/best.pt').read_bytes()).hexdigest() for name in ['detector','cnn','vit']},
            'test_images':len(records),'test_groups':len(set(r['group_id'] for r in records)),
            'detector':{'top1_recall_iou50':sum(i>=.5 for i in ious)/len(ious),'mean_iou':statistics.mean(ious),'score_threshold':pipeline.threshold},
            'models':summaries,'samples':rows}
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))

if __name__=='__main__':main()
