from pathlib import Path
import json
import math
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance, ImageOps
from torchvision.transforms import functional as TF
from .models import CHARSET, ROOT

MEAN = torch.tensor([.485,.456,.406])[:,None,None]
STD = torch.tensor([.229,.224,.225])[:,None,None]

def load_records(split=None):
    records=json.loads((ROOT/'data/processed/manifest.json').read_text(encoding='utf-8'))['records']
    return [r for r in records if split is None or r['split']==split]

def reading_crop(image, box, margin=.12):
    x1,y1,x2,y2=box
    p=(y2-y1)*margin
    return image.crop((max(0,math.floor(x1-p)),max(0,math.floor(y1-p)),
                       min(image.width,math.ceil(x2+p)),min(image.height,math.ceil(y2+p))))

def preprocess(crop):
    # Common fixed OCR resize. The proposal's aspect-fit padding produced only
    # nine valid steps for a tilted training crop requiring eleven CTC steps.
    # Freeze this label-independent change for both models before evaluation.
    array=TF.to_tensor(crop.resize((384,64),Image.Resampling.BILINEAR))
    return (array-MEAN)/STD,24

class OCRDataset(Dataset):
    def __init__(self,records,augment=False):
        self.records=records
        self.augment=augment
        self.crops=[reading_crop(Image.open(ROOT/r['path']).convert('RGB'),r['box']) for r in records]
        for r,c in zip(records,self.crops):
            _,length=preprocess(c)
            required=len(r['reading'])+sum(a==b for a,b in zip(r['reading'],r['reading'][1:]))
            if required>length:
                raise ValueError(f"CTC alignment impossible for {r['id']}: {required}>{length}")
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]
        crop=self.crops[index]
        if self.augment:
            crop=ImageEnhance.Brightness(crop).enhance(random.uniform(.8,1.2))
            crop=ImageEnhance.Contrast(crop).enhance(random.uniform(.8,1.2))
            crop=ImageEnhance.Color(crop).enhance(random.uniform(.7,1.3))
        tensor,length=preprocess(crop)
        return tensor,length,r['reading'],r['id']

def ocr_collate(batch):
    images,lengths,readings,ids=zip(*batch)
    targets=torch.tensor([CHARSET.index(c)+1 for text in readings for c in text],dtype=torch.long)
    return torch.stack(images),torch.tensor(lengths),targets,torch.tensor([len(s) for s in readings]),readings,ids

class DetectorDataset(Dataset):
    def __init__(self,records,augment=False):
        self.records=records
        self.augment=augment
        self.images=[];self.boxes=[]
        for r in records:
            im=Image.open(ROOT/r['path']).convert('RGB')
            box=torch.tensor(r['box'],dtype=torch.float32)*torch.tensor([320/im.width,320/im.height]*2)
            self.images.append(im.resize((320,320),Image.Resampling.BILINEAR))
            self.boxes.append(box)
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        im=self.images[index]
        if self.augment:
            im=ImageEnhance.Brightness(im).enhance(random.uniform(.8,1.2))
            im=ImageEnhance.Contrast(im).enhance(random.uniform(.8,1.2))
        return TF.to_tensor(im),{'boxes':self.boxes[index][None].clone(),'labels':torch.ones(1,dtype=torch.long)},self.records[index]['id']

def detector_collate(batch):return tuple(zip(*batch))
