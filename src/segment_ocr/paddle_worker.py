"""PaddleOCR 2.6 recognition worker, for an isolated Paddle Python environment.

Invoked only after a trained Paddle inference model has been exported. Uses the
user-provided PaddleOCR 2.6 source, not a network OCR service.
"""
import argparse
import json
import sys
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'third_party/PaddleOCR-release-2.6'
DICT=ROOT/'integrations/paddleocr_2_6/digits_dot.txt'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',required=True)
    p.add_argument('--model-dir',required=True)
    p.add_argument('--use-gpu',action='store_true')
    args=p.parse_args()
    if not (SOURCE/'tools/infer/predict_rec.py').is_file():raise FileNotFoundError('Run scripts/prepare_paddleocr_2_6.py first')
    model=Path(args.model_dir).resolve()
    if not (model/'inference.pdmodel').is_file() or not (model/'inference.pdiparams').is_file():
        raise FileNotFoundError('A trained, exported PaddleOCR 2.6 inference model is required')
    sys.path.insert(0,str(SOURCE))
    from tools.infer.utility import init_args
    from tools.infer.predict_rec import TextRecognizer
    options=init_args().parse_args([])
    options.use_gpu=args.use_gpu
    options.rec_model_dir=str(model)
    options.rec_char_dict_path=str(DICT)
    options.rec_algorithm='CRNN'
    options.rec_image_shape='3,32,384'
    options.rec_batch_num=1
    options.use_space_char=False
    image=cv2.imread(args.image)
    if image is None:raise ValueError('Cannot read crop image')
    recognized,_=TextRecognizer(options)([image])
    text,score=recognized[0]
    print(json.dumps({'reading':text,'recognizer_score':float(score),'engine':'PaddleOCR-2.6-CRNN'}))

if __name__=='__main__':main()
