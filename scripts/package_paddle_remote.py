"""Create a small, auditable upload bundle; never include test data or SSH keys."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath
import yaml

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'PaddleOCR-release-2.6.zip'
LOCAL=ROOT/'integrations/paddleocr_2_6/rec_meter_mv3_ctc.yml'
DATA=ROOT/'data/paddleocr_2_6'

def add_bytes(archive,name,data):
    item=tarfile.TarInfo(name)
    item.size=len(data)
    item.mode=0o644
    archive.addfile(item,io.BytesIO(data))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--remote-root',required=True,help='Dedicated absolute POSIX project directory')
    parser.add_argument('--source-zip',type=Path,default=SOURCE)
    args=parser.parse_args()
    remote=args.remote_root.rstrip('/')
    if not remote.startswith('/') or len(PurePosixPath(remote).parts)<3 or '..' in PurePosixPath(remote).parts or '\\' in remote:
        parser.error('Use a dedicated absolute POSIX project directory, not a filesystem root')
    config=yaml.safe_load(LOCAL.read_text(encoding='utf-8'))
    config['Global']['save_model_dir']=remote+'/output/paddleocr_2_6'
    config['Global']['character_dict_path']=remote+'/integrations/paddleocr_2_6/digits_dot.txt'
    config['Global']['save_epoch_step']=100
    for key in ['Train','Eval']:
        config[key]['dataset']['data_dir']=remote+'/data/paddleocr_2_6'
        config[key]['dataset']['label_file_list']=[remote+'/data/paddleocr_2_6/'+('train' if key=='Train' else 'val')+'.txt']
    output=ROOT/'artifacts/remote_paddleocr_2_6.tar.gz'
    output.parent.mkdir(exist_ok=True)
    files=[args.source_zip,ROOT/'integrations/paddleocr_2_6/digits_dot.txt']
    files += sorted(DATA.rglob('*.png'))+[DATA/'train.txt',DATA/'val.txt']
    assert len(list(DATA.glob('test*')))==0
    with tarfile.open(output,'w:gz') as archive:
        for path in files:
            arcname=path.name if path==args.source_zip else path.relative_to(ROOT).as_posix()
            archive.add(path,arcname=arcname,recursive=False)
        add_bytes(archive,'integrations/paddleocr_2_6/rec_meter_mv3_ctc_remote.yml',
                  yaml.safe_dump(config,sort_keys=False,allow_unicode=True).encode('utf-8'))
    with output.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    print(json.dumps({'bundle':str(output),'sha256':digest,'bytes':output.stat().st_size,
      'remote_root':remote,'train_crops':len(list((DATA/'train').glob('*.png'))),
      'validation_crops':len(list((DATA/'val').glob('*.png'))),'test_crops':0},indent=2))

if __name__=='__main__':main()
