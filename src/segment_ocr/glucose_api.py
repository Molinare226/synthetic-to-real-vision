"""Local JSON API for the real-glucometer digit model; no cloud OCR calls."""
from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from .glucose_robust import RobustGlucoseReader, REFINED_WEIGHTS as WEIGHTS, MAXIMUMS, PIPELINE_REVISION

Image.MAX_IMAGE_PIXELS = 24_000_000

PAGE = """<!doctype html><html lang=en-GB><meta charset=utf-8><title>Glucose Meter OCR</title>
<style>body{font:17px/1.6 system-ui;max-width:800px;margin:40px auto;padding:0 20px;color:#172338}
button,input{font:inherit}button{padding:8px 18px}img{max-width:100%;max-height:520px}pre{white-space:pre-wrap;background:#f4f6f8;padding:16px}
</style><h1>Glucose meter recognition test</h1><p>Upload a photograph of a single device and confirm the unit shown on its display. Decimal points are detected visually; range checks do not rewrite readings.</p>
<input type=file id=file accept=image/*><p><label>Display unit <select id=unit><option value="">Unconfirmed</option><option value="mmol/L">mmol/L</option><option value="mg/dL">mg/dL</option></select></label>
<button id=run>Recognise</button></p><p>Configured upper limits: 33.3 mmol/L or 600 mg/dL. Check the specifications for the particular device. Range checks are disabled when the unit is unconfirmed.</p><p id=status role=status></p><h2 id=reading></h2><img id=photo><details><summary>Recognition details</summary><pre id=result></pre></details>
<script>const fileEl=document.getElementById('file'),photoEl=document.getElementById('photo'),statusEl=document.getElementById('status'),resultEl=document.getElementById('result');
document.getElementById('run').onclick=async()=>{let f=fileEl.files[0];if(!f)return;let btn=document.getElementById('run');btn.disabled=true;photoEl.src=URL.createObjectURL(f);statusEl.textContent='Recognising and checking enlarged views…';document.getElementById('reading').textContent='';resultEl.textContent='';
let params=new URLSearchParams({preview:'1'});let unit=document.getElementById('unit').value;if(unit)params.set('unit',unit);
try{let r=await fetch('/api/glucose/recognize?'+params,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:f});
let j=await r.json();if(j.preview){photoEl.src=j.preview;delete j.preview}resultEl.textContent=JSON.stringify(j,null,2);statusEl.textContent=j.message||j.error||'Verify against the original photograph.';document.getElementById('reading').textContent=j.reading?('Candidate reading: '+j.reading+' '+(j.unit||'(unit unconfirmed)')):'No reading accepted';}
catch(e){statusEl.textContent=e.message}finally{btn.disabled=false}}</script>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", default=None)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Trained checkpoint missing: {args.weights}")
    reader = RobustGlucoseReader(args.weights, args.device)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, status=200, content_type="application/json; charset=utf-8"):
            if isinstance(data, (dict, list)):
                data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            elif isinstance(data, str):
                data = data.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self.reply(PAGE, content_type="text/html; charset=utf-8")
            if path == "/health":
                return self.reply({"ok": True, "model": "glucose_real_retinanet", "pipeline_version": 2,
                                   "pipeline_revision": PIPELINE_REVISION,
                                   "checkpoint_epoch": reader.checkpoint_epoch, "maximums": MAXIMUMS})
            return self.reply({"error": "not found"}, 404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/glucose/recognize":
                return self.reply({"error": "not found"}, 404)
            origin = self.headers.get("Origin")
            if origin and origin not in {f"http://127.0.0.1:{args.port}", f"http://localhost:{args.port}"}:
                return self.reply({"error": "local origin only"}, 403)
            try:
                query = parse_qs(urlparse(self.path).query)
                unit = query.get("unit", [None])[0]
                if unit not in {None, "mmol/L", "mg/dL"}:
                    return self.reply({"error": "unit must be mmol/L or mg/dL"}, 400)
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 20 * 1024 * 1024:
                    return self.reply({"error": "image must be 1 byte to 20 MB"}, 400)
                image = Image.open(io.BytesIO(self.rfile.read(size)))
                if image.width * image.height > 24_000_000:
                    return self.reply({"error": "image exceeds 24 megapixels"}, 400)
                image.load()
                image = ImageOps.exif_transpose(image).convert("RGB")
                started = time.perf_counter()
                with lock:
                    result = reader.predict(image, unit=unit)
                result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
                result["image_size"] = list(image.size)
                result["model"] = "glucose_real_retinanet"
                if parse_qs(urlparse(self.path).query).get("preview") == ["1"]:
                    scale = min(1., 1000 / max(image.size))
                    preview = image.convert("RGB")
                    if scale < 1:
                        preview = preview.resize((round(image.width * scale), round(image.height * scale)))
                    draw = ImageDraw.Draw(preview)
                    for item in result["all_digit_boxes"]:
                        box = [coordinate * scale for coordinate in item["xyxy"]]
                        draw.rectangle(box, outline="lime", width=2)
                        draw.text((box[0], max(0, box[1] - 12)), item["class"], fill="red")
                    stream = io.BytesIO()
                    preview.save(stream, format="JPEG", quality=85)
                    result["preview"] = "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
                return self.reply(result)
            except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
                return self.reply({"error": "invalid image", "detail": str(error)}, 400)

        def log_message(self, format, *args):
            print(format % args, flush=True)

    class LocalServer(ThreadingHTTPServer):
        allow_reuse_address = False

        def server_bind(self):
            # Windows SO_REUSEADDR can let an old and new model share one port.
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

    server = LocalServer(("127.0.0.1", args.port), Handler)
    print(f"Ready: http://127.0.0.1:{args.port}", flush=True)
    if args.open:
        webbrowser.open(f"http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
