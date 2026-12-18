"""Exercise the running local glucose API with a real photo and invalid input."""
import argparse
import base64
import io
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image


def request(url, payload=None, origin=None):
    headers = {"Content-Type": "application/octet-stream"}
    if origin:
        headers["Origin"] = origin
    try:
        with urlopen(Request(url, data=payload, headers=headers), timeout=90) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8766")
    parser.add_argument("--output", type=Path, default=Path("reports/glucose_api_smoke.json"))
    args = parser.parse_args()
    status, body = request(args.url + "/health")
    health = json.loads(body)
    assert status == 200 and health["ok"]
    status, body = request(args.url + "/")
    assert status == 200 and b"/api/glucose/recognize" in body
    status, body = request(args.url + "/api/glucose/recognize?preview=1", args.image.read_bytes())
    prediction = json.loads(body)
    assert status == 200 and prediction["model"] == "glucose_real_retinanet"
    preview = prediction.pop("preview")
    with Image.open(io.BytesIO(base64.b64decode(preview.split(",", 1)[1]))) as image:
        image.verify()
    invalid_status, _ = request(args.url + "/api/glucose/recognize", b"not an image")
    assert invalid_status == 400
    denied_status, _ = request(args.url + "/api/glucose/recognize", b"test", "https://example.invalid")
    assert denied_status == 403
    report = {"health": health, "real_image_http_status": status,
              "preview_decodes": True, "invalid_image_http_status": invalid_status,
              "foreign_origin_http_status": denied_status, "prediction": prediction}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "prediction"}, ensure_ascii=False))
    print("reading:", prediction["reading"])


if __name__ == "__main__":
    main()
