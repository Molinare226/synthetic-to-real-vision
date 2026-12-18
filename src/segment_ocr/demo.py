"""Local-only photo upload demo, using Python's standard HTTP server."""
import argparse
import base64
import hashlib
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse
from PIL import Image,ImageOps,UnidentifiedImageError
from .models import ROOT
from .data import load_records
from .predict import Pipeline,overlay

HTML='''<!doctype html><html lang="en-GB"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Electricity Meter OCR · CNN / ViT Prototype</title>
<style>
[hidden]{display:none!important}
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#172338;font:16px/1.6 system-ui,sans-serif}main{max-width:1100px;margin:40px auto;padding:0 24px}h1{font-size:30px;margin-bottom:8px}p{color:#526077}.tag{font-size:13px;letter-spacing:2px;color:#426a61}section,.card{background:white;padding:24px;border-radius:16px;margin:24px 0;border:1px solid #dfe5ec}button,select,input{font:inherit}button{padding:10px 20px;border:0;border-radius:8px;background:#135e54;color:white;cursor:pointer}button:disabled{opacity:.5}select{padding:10px;border:1px solid #bbb;border-radius:8px}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.card{margin:0;overflow:hidden}.card img{width:100%;max-height:380px;object-fit:contain;background:#edf1f5;border-radius:8px}.reading{font-size:38px;font-variant-numeric:tabular-nums;margin:10px 0;overflow-wrap:anywhere}.meta{font-size:14px;color:#667085}#status{min-height:28px}footer{font-size:14px;margin-top:30px;color:#657085}@media(max-width:700px){.grid{grid-template-columns:1fr}main{padding:0 14px;margin-top:24px}h1{font-size:24px}}
</style><main><div class="tag">REAL METER OCR · LOCAL MOCK</div><h1>One photograph, two recognition models</h1>
<p>Upload a photograph to locate the primary reading and compare the raw CNN and ViT predictions. Images are processed locally.</p>
<p id="evaluation"></p>
<section><div class="controls"><input id="file" type="file" accept="image/*" aria-label="Select an instrument photograph"><button id="run">Recognise photograph</button></div>
<p>Alternatively, select a held-out example from this experiment:</p><div class="controls"><select id="examples" aria-label="Select a held-out example"></select><button id="example">Use example</button></div><p id="status" role="status"></p></section>
<div class="grid" id="results" hidden><article class="card"><h2>CNN · ResNet-18</h2><div class="reading" id="cnnText"></div><img id="cnnImage" alt="CNN detection and recognition result"><p class="meta" id="cnnMeta"></p></article><article class="card"><h2>ViT · DeiT-Tiny</h2><div class="reading" id="vitText"></div><img id="vitImage" alt="ViT detection and recognition result"><p class="meta" id="vitMeta"></p></article></div>
<footer>These models were trained on a small set of electricity meter LCD photographs. Glucose meters, emissive LED displays and complex distant scenes have not been validated for these models. Decimal points and leading zeros are preserved. Check predictions against the photograph: outputs are not corrected to resemble typical readings.</footer>
</main><script>
const $=id=>document.getElementById(id);let busy=false;
async function infer(blob){if(busy)return;busy=true;$('run').disabled=$('example').disabled=true;$('status').textContent='Locating and recognising…';try{const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:blob});const d=await r.json();if(!r.ok)throw Error(d.error);for(const kind of ['cnn','vit']){const x=d[kind];$(kind+'Text').textContent=x.reading===null?'No reading region found':(x.reading||'No characters recognised');$(kind+'Image').src=x.preview;$(kind+'Meta').textContent='Processing time '+x.latency_ms.toFixed(0)+' ms · Detection score '+x.detector_score.toFixed(3)+' (not a probability of reading correctness)';}$('results').hidden=false;$('status').textContent='Recognition complete. Check decimal points and repeated digits.';}catch(e){$('status').textContent=e.message;}finally{busy=false;$('run').disabled=$('example').disabled=false;}}
$('run').onclick=()=>{const f=$('file').files[0];if(f)infer(f);else $('status').textContent='Select a photograph or a held-out example below.';};
$('example').onclick=async()=>{const r=await fetch('/example/'+$('examples').value);if(r.ok)infer(await r.blob());};
fetch('/examples').then(r=>r.json()).then(d=>{for(const x of d){const o=document.createElement('option');o.value=x.id;o.textContent='Held-out photograph '+x.id+' · '+x.condition;$('examples').append(o);}}).catch(()=>{$('status').textContent='Could not load examples';});
fetch('/metrics').then(r=>r.json()).then(d=>{if(d.verified){$('evaluation').textContent='Current checkpoints on '+d.count+' group-held-out photographs: CNN exact matches '+d.cnn_correct+', ViT exact matches '+d.vit_correct+'. Both models are experimental; the current ViT performs poorly.';}});
</script></html>'''

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--device',default=None);parser.add_argument('--open',action='store_true')
    args=parser.parse_args();pipeline=Pipeline(args.device)
    pipeline.recognizer('cnn');pipeline.recognizer('vit')
    samples={r['id']:r for r in load_records('test')}
    metrics={'verified':False}
    report=ROOT/'reports/holdout_results.json'
    if report.exists():
        result=json.loads(report.read_text(encoding='utf-8'))
        verified=all(hashlib.sha256((ROOT/f'artifacts/{name}/best.pt').read_bytes()).hexdigest()==value for name,value in result['checkpoints'].items())
        if verified:
            count=result['test_images']
            metrics={'verified':True,'count':count,'cnn_correct':round(result['models']['cnn']['end_to_end']['exact']*count),
                     'vit_correct':round(result['models']['vit']['end_to_end']['exact']*count)}
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def respond(self,data,status=200,content_type='application/json; charset=utf-8'):
            if isinstance(data,(dict,list)):data=json.dumps(data,ensure_ascii=False).encode('utf-8')
            elif isinstance(data,str):data=data.encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
        def do_GET(self):
            path=urlparse(self.path).path
            if path=='/':return self.respond(HTML,content_type='text/html; charset=utf-8')
            if path=='/examples':return self.respond([{'id':r['id'],'condition':r['capture_condition']} for r in samples.values()])
            if path=='/metrics':return self.respond(metrics)
            if path.startswith('/example/') and path.split('/')[-1] in samples:
                r=samples[path.split('/')[-1]]
                return self.respond((ROOT/r['path']).read_bytes(),content_type='image/jpeg')
            return self.respond({'error':'Not found'},404)
        def do_POST(self):
            if self.path!='/predict':return self.respond({'error':'Not found'},404)
            origin=self.headers.get('Origin')
            if origin and origin not in {f'http://127.0.0.1:{args.port}',f'http://localhost:{args.port}'}:
                return self.respond({'error':'Only local demo requests are accepted'},403)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=20*1024*1024:return self.respond({'error':'Select a photograph smaller than 20 MB'},400)
                image=ImageOps.exif_transpose(Image.open(io.BytesIO(self.rfile.read(size)))).convert('RGB')
                results={}
                with lock:
                    for kind in ['cnn','vit']:
                        result=pipeline.predict(image,kind)
                        stream=io.BytesIO();overlay(image,result).save(stream,format='JPEG',quality=85)
                        result['preview']='data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')
                        results[kind]=result
                self.respond(results)
            except (ValueError,UnidentifiedImageError,OSError) as error:
                self.respond({'error':'Could not read the image: '+str(error)},400)
        def log_message(self,format,*args):print(format%args,flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Ready: http://127.0.0.1:{args.port}  (Ctrl+C to stop)',flush=True)
    if args.open:webbrowser.open(f'http://127.0.0.1:{args.port}')
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=='__main__':main()
