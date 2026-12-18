"""Keep the trained PyTorch locator and run PaddleOCR recognition in a separate env."""
import json
import os
import subprocess
import tempfile
from pathlib import Path
from .models import ROOT
from .predict import Pipeline

class PaddlePipeline(Pipeline):
    def __init__(self,python_executable,model_dir,device=None):
        self.python_executable=Path(python_executable).resolve()
        self.model_dir=Path(model_dir).resolve()
        if not self.python_executable.is_file():raise FileNotFoundError(self.python_executable)
        if not (self.model_dir/'inference.pdmodel').is_file():
            raise FileNotFoundError('PaddleOCR model not exported; see integrations/paddleocr_2_6/README.md')
        super().__init__(device)
    def recognizer(self,kind):
        if kind!='paddleocr':raise ValueError(kind)
        return self.model_dir
    def read_crop(self,crop,kind):
        self.recognizer(kind)
        with tempfile.TemporaryDirectory(prefix='meter_paddle_') as folder:
            path=Path(folder)/'crop.png'
            crop.save(path)
            env=os.environ.copy()
            env['PYTHONPATH']=str(ROOT/'src')
            cmd=[str(self.python_executable),'-m','segment_ocr.paddle_worker','--image',str(path),
                 '--model-dir',str(self.model_dir)]
            if self.device.type=='cuda':cmd.append('--use-gpu')
            completed=subprocess.run(cmd,check=True,capture_output=True,text=True,encoding='utf-8',env=env,timeout=120)
            lines=[line for line in completed.stdout.splitlines() if line.startswith('{')]
            if not lines:raise RuntimeError('PaddleOCR worker returned no JSON result')
            result=json.loads(lines[-1])
            return result['reading']
