"""Whole-photo inference. No annotation, label, filename lookup or meter prior is used."""
import argparse
import json
import time
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.transforms import functional as TF
from .models import ROOT, Recognizer, detector, decode
from .data import reading_crop, preprocess

class Pipeline:
    def __init__(self,device=None):
        torch.set_num_threads(4)
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.detector=detector().to(self.device).eval()
        checkpoint=torch.load(ROOT/'artifacts/detector/best.pt',map_location='cpu',weights_only=True)
        if checkpoint['config']['model']!='detector':raise ValueError('Wrong detector checkpoint')
        self.detector.load_state_dict(checkpoint['state_dict'])
        self.manifest_sha256=checkpoint['config']['manifest_sha256']
        self.threshold=checkpoint['validation']['score_threshold']
        self.recognizers={}
    def recognizer(self,kind):
        if kind not in self.recognizers:
            model=Recognizer(kind).to(self.device).eval()
            checkpoint=torch.load(ROOT/f'artifacts/{kind}/best.pt',map_location='cpu',weights_only=True)
            if checkpoint['config']['model']!=kind:raise ValueError('Wrong recognizer checkpoint')
            if checkpoint['config']['manifest_sha256']!=self.manifest_sha256:
                raise ValueError('Detector and recognizer training splits do not match')
            model.load_state_dict(checkpoint['state_dict'])
            self.recognizers[kind]=model
        return self.recognizers[kind]
    def synchronize(self):
        if self.device.type=='cuda':torch.cuda.synchronize()
    @torch.inference_mode()
    def locate(self,image):
        tensor=TF.to_tensor(image).to(self.device)
        result=self.detector([tensor])[0]
        score=float(result['scores'][0]) if len(result['scores']) else 0.
        if score<self.threshold:return None,score
        return result['boxes'][0].cpu().tolist(),score
    @torch.inference_mode()
    def read_crop(self,crop,kind):
        model=self.recognizer(kind)
        tensor,length=preprocess(crop)
        lengths=torch.tensor([length],device=self.device)
        prediction=decode(model(tensor[None].to(self.device),lengths),lengths)[0]
        return prediction
    def predict(self,image,kind):
        image=image.convert('RGB')
        self.recognizer(kind)  # Exclude checkpoint loading from steady-state latency.
        self.synchronize();start=time.perf_counter()
        box,score=self.locate(image)
        text=self.read_crop(reading_crop(image,box),kind) if box else None
        self.synchronize()
        return {'model':kind,'reading':text,'box_xyxy':box,'detector_score':score,
                'detector_threshold':self.threshold,'status':'reading_unverified' if box else 'no_reading_region',
                'latency_ms':(time.perf_counter()-start)*1000,'image_size':list(image.size),
                'note':'Raw OCR string; no decimal insertion, dictionary correction or measurement interpretation.'}

def overlay(image,result):
    out=image.copy().convert('RGB')
    # Keep annotations legible in saved previews without modifying model input.
    scale=min(1,1200/out.width)
    if scale<1:out=out.resize((round(out.width*scale),round(out.height*scale)))
    draw=ImageDraw.Draw(out)
    if result['box_xyxy']:
        box=[v*scale for v in result['box_xyxy']]
        draw.rectangle(box,outline='#22ff88',width=3)
        label=f"{result['model'].upper()}: {result['reading']}"
        draw.rectangle((0,0,min(out.width,20+len(label)*11),32),fill='#111827')
        draw.text((8,7),label,fill='white',font_size=20)
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True)
    parser.add_argument('--model',choices=['cnn','vit','paddleocr'],default='cnn')
    parser.add_argument('--device',default=None)
    parser.add_argument('--paddle-python',default=None,help='Python executable in an isolated PaddleOCR 2.6 environment')
    parser.add_argument('--paddle-model-dir',default=None,help='Exported PaddleOCR 2.6 recognition model directory')
    parser.add_argument('--output',default='artifacts/prediction')
    args=parser.parse_args()
    image=ImageOps.exif_transpose(Image.open(args.image)).convert('RGB')
    if args.model=='paddleocr':
        if not args.paddle_python or not args.paddle_model_dir:
            parser.error('--model paddleocr requires --paddle-python and --paddle-model-dir')
        from .paddle_adapter import PaddlePipeline
        pipeline=PaddlePipeline(args.paddle_python,args.paddle_model_dir,args.device)
    else:pipeline=Pipeline(args.device)
    result=pipeline.predict(image,args.model)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    overlay(image,result).save(output.with_suffix('.jpg'),quality=95)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
