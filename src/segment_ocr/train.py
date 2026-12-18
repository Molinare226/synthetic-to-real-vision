"""Measured real-only ERM pilot. Test data are never loaded by this module."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .models import Recognizer, detector, freeze_bn, decode, ROOT
from .data import OCRDataset, DetectorDataset, load_records, ocr_collate, detector_collate
from .metrics import string_metrics, box_iou

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False

def sync(device):
    if device.type=='cuda':torch.cuda.synchronize()

@torch.inference_mode()
def validate_ocr(model, loader, device):
    model.eval(); records=[]
    for images,lengths,_,_,texts,ids in loader:
        predictions=decode(model(images.to(device),lengths.to(device)),lengths)
        records.extend({'id':i,'target':t,'prediction':p} for i,t,p in zip(ids,texts,predictions))
    return string_metrics(records),records

@torch.inference_mode()
def validate_detector(model, loader, device, threshold=.3):
    model.eval();records=[]
    for images,targets,ids in loader:
        predictions=model([im.to(device) for im in images])
        for p,t,i in zip(predictions,targets,ids):
            found=len(p['boxes'])>0 and float(p['scores'][0])>=threshold
            iou=box_iou(p['boxes'][0].cpu().tolist(),t['boxes'][0].tolist()) if found else 0.
            records.append({'id':i,'iou':iou,'score':float(p['scores'][0]) if len(p['boxes']) else 0.})
    return {'count':len(records),'top1_recall_iou50':sum(r['iou']>=.5 for r in records)/len(records),
            'mean_iou':sum(r['iou'] for r in records)/len(records),'score_threshold':threshold},records

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['detector','cnn','vit'],required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--seed',type=int,default=20261215)
    p.add_argument('--validate-every',type=int,default=100)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--name',default=None)
    args=p.parse_args();seed_all(args.seed);device=torch.device(args.device)
    output=ROOT/'artifacts'/(args.name or args.model);output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():raise RuntimeError('Completed run exists. Choose a new --name to preserve history.')
    setup_start=time.perf_counter()
    train_records=load_records('train');val_records=load_records('val')
    isdet=args.model=='detector'
    cls=DetectorDataset if isdet else OCRDataset
    collate=detector_collate if isdet else ocr_collate
    train_ds=cls(train_records,augment=True);val_ds=cls(val_records)
    generator=torch.Generator().manual_seed(args.seed)
    loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,generator=generator,num_workers=0,collate_fn=collate)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,num_workers=0,collate_fn=collate)
    model=(detector(True) if isdet else Recognizer(args.model,True)).to(device)
    if isdet:
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
    else:
        backbone_ids={id(t) for t in model.backbone.parameters()}
        optimizer=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':.0001},
            {'params':[t for t in model.parameters() if id(t) not in backbone_ids],'lr':.001}],weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.steps,eta_min=.00001)
    criterion=torch.nn.CTCLoss(blank=0,zero_infinity=False)
    manifest_hash=hashlib.sha256((ROOT/'data/processed/manifest.json').read_bytes()).hexdigest()
    config=vars(args)|{'manifest_sha256':manifest_hash,'train_images':len(train_ds),'val_images':len(val_ds),
        'parameters':sum(t.numel() for t in model.parameters()),'pretraining':'COCO SSDLite' if isdet else 'ImageNet-1K',
        'optimizer':'AdamW','backbone_lr':.0001,'head_lr':.0001 if isdet else .001,'weight_decay':.0001,
        'precision':'float32','ocr_preprocess':'fixed 64x384 resize; 24 CTC steps; proposal aspect-fit changed after alignment audit',
        'augmentation':'brightness 0.8-1.2, contrast 0.8-1.2, OCR saturation 0.7-1.3',
        'bn':'running statistics frozen','selection':'validation recall@IoU.5 then mean IoU' if isdet else 'validation exact then lower CER',
        'synthetic_images':0,'device_name':torch.cuda.get_device_name() if device.type=='cuda' else 'CPU',
        'torch':str(torch.__version__),'setup_seconds':time.perf_counter()-setup_start}
    (output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    sync(device);start=time.perf_counter();iterator=iter(loader);best=(-1.,-1.);best_step=0;total_forward_backward=0.;losses=[];history=[];examples_seen=0
    for step in range(1,args.steps+1):
        model.train();freeze_bn(model)
        try:batch=next(iterator)
        except StopIteration:iterator=iter(loader);batch=next(iterator)
        examples_seen+=len(batch[0])
        optimizer.zero_grad(set_to_none=True)
        sync(device);step_start=time.perf_counter()
        if isdet:
            images,targets,_=batch
            components=model([im.to(device) for im in images],[{k:v.to(device) for k,v in t.items()} for t in targets])
            loss=sum(components.values())
        else:
            images,lengths,targets,target_lengths,_,_=batch
            log_probs=model(images.to(device),lengths.to(device))
            loss=criterion(log_probs.transpose(0,1),targets.to(device),lengths,target_lengths)
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at step {step}: {loss}')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();scheduler.step()
        sync(device);total_forward_backward+=time.perf_counter()-step_start
        losses.append(float(loss.detach()))
        if step%args.validate_every==0 or step==args.steps:
            metrics,records=(validate_detector if isdet else validate_ocr)(model,val_loader,device)
            score=(metrics['top1_recall_iou50'],metrics['mean_iou']) if isdet else (metrics['exact'],-metrics['cer'])
            entry={'step':step,'train_loss':sum(losses)/len(losses),'elapsed_seconds':time.perf_counter()-start,'validation':metrics}
            history.append(entry);losses=[]
            print(json.dumps(entry),flush=True)
            if score>best:
                best=score;best_step=step
                torch.save({'state_dict':model.state_dict(),'config':config,'step':step,'validation':metrics},output/'best.pt')
                (output/'validation_predictions.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
            (output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    sync(device)
    summary=config|{'training_wall_seconds':time.perf_counter()-start,'forward_backward_optimizer_seconds':total_forward_backward,
                    'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None,
                    'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else None,
                    'examples_seen':examples_seen,'best_step':best_step,'best_validation':next(x['validation'] for x in history if x['step']==best_step)}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('COMPLETED '+json.dumps(summary),flush=True)

if __name__=='__main__':main()
