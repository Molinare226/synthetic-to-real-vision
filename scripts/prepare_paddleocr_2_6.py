"""Safely unpack user-supplied PaddleOCR 2.6 and export our frozen TRAIN/VAL OCR crops.

No test images are exported. This script only prepares files; it never executes
third-party package code or claims the Paddle model has been trained.
"""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parents[1]
ZIP=ROOT.parent/'PaddleOCR-release-2.6.zip'
SOURCE=ROOT/'third_party/PaddleOCR-release-2.6'
DATA=ROOT/'data/paddleocr_2_6'
CONFIG=ROOT/'integrations/paddleocr_2_6'

def unpack():
    destination=ROOT/'third_party'
    destination.mkdir(exist_ok=True)
    with ZipFile(ZIP) as archive:
        bad=archive.testzip()
        if bad:raise ValueError(f'Corrupt package entry: {bad}')
        names=archive.namelist()
        if 'PaddleOCR-release-2.6/LICENSE' not in names or 'PaddleOCR-release-2.6/tools/train.py' not in names:
            raise ValueError('Unexpected PaddleOCR package structure')
        for item in archive.infolist():
            if item.filename.startswith('/') or '\\' in item.filename or ':' in item.filename:
                raise ValueError(f'Unsafe package member: {item.filename}')
            target=(destination/item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):raise ValueError(f'Unsafe package member: {item.filename}')
        archive.extractall(destination)
    return names

def main():
    if not ZIP.is_file():raise FileNotFoundError(ZIP)
    names=unpack()
    records=json.loads((ROOT/'data/processed/manifest.json').read_text(encoding='utf-8'))['records']
    DATA.mkdir(parents=True,exist_ok=True);CONFIG.mkdir(parents=True,exist_ok=True)
    # PaddleOCR 2.6 SimpleDataSet expects relative path TAB label per line.
    counts={}
    for split in ['train','val']:
        folder=DATA/split;folder.mkdir(exist_ok=True)
        lines=[]
        for r in records:
            if r['split']!=split:continue
            im=Image.open(ROOT/r['path']).convert('RGB')
            x1,y1,x2,y2=r['box'];pad=(y2-y1)*.12
            crop=im.crop((max(0,int(x1-pad)),max(0,int(y1-pad)),min(im.width,int(x2+pad+1)),min(im.height,int(y2+pad+1))))
            relative=f'{split}/{r["id"]}.png'
            crop.save(DATA/relative)
            lines.append(f'{relative}\t{r["reading"]}\n')
        (DATA/f'{split}.txt').write_text(''.join(lines),encoding='utf-8')
        counts[split]=len(lines)
    assert counts=={'train':107,'val':19},counts
    (CONFIG/'digits_dot.txt').write_text(''.join(c+'\n' for c in '0123456789.'),encoding='utf-8')
    template=SOURCE/'configs/rec/rec_mv3_none_bilstm_ctc.yml'
    config=yaml.safe_load(template.read_text(encoding='utf-8'))
    config['Global'].update({'use_gpu':True,'epoch_num':100,'save_model_dir':(CONFIG/'output').relative_to(ROOT).as_posix(),
       'character_dict_path':(CONFIG/'digits_dot.txt').relative_to(ROOT).as_posix(),'character_type':'ch',
       'max_text_length':12,'pretrained_model':None,'checkpoints':None,'infer_img':None,
       'eval_batch_step':[0,20],'use_visualdl':False})
    config['Train']['dataset'].update({'name':'SimpleDataSet','data_dir':DATA.relative_to(ROOT).as_posix(),
        'label_file_list':[(DATA/'train.txt').relative_to(ROOT).as_posix()]})
    config['Eval']['dataset'].update({'name':'SimpleDataSet','data_dir':DATA.relative_to(ROOT).as_posix(),
        'label_file_list':[(DATA/'val.txt').relative_to(ROOT).as_posix()]})
    for split in ['Train','Eval']:
        config[split]['loader']['batch_size_per_card']=16
        config[split]['loader']['drop_last']=False
        config[split]['loader']['num_workers']=0
        for transform in config[split]['dataset']['transforms']:
            if 'RecResizeImg' in transform:transform['RecResizeImg']['image_shape']=[3,32,384]
    config['Train']['loader']['shuffle']=True
    path=CONFIG/'rec_meter_mv3_ctc.yml'
    path.write_text('# Derived from PaddleOCR release/2.6 configs/rec/rec_mv3_none_bilstm_ctc.yml.\n# Apache-2.0; see LICENSE-PaddleOCR. Modified by Xieyu Huang, 2026.\n# Changes: paths, dictionary, input size, optimiser and experiment schedule.\n'+yaml.safe_dump(config,sort_keys=False,allow_unicode=True),encoding='utf-8')
    checksum=hashlib.sha256(ZIP.read_bytes()).hexdigest()
    manifest={'source_archive':ZIP.name,'source_archive_sha256':checksum,'source_version':'2.6.1.0',
       'license':'Apache-2.0','source_files':len(names),'trained_weights_in_archive':False,
       'data_manifest_sha256':hashlib.sha256((ROOT/'data/processed/manifest.json').read_bytes()).hexdigest(),
       'train_crops':counts['train'],'validation_crops':counts['val'],'test_crops_exported':0,
       'config':path.relative_to(ROOT).as_posix(),'status':'prepared_only_no_paddle_runtime_or_trained_model'}
    (CONFIG/'provenance.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
