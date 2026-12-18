"""Evaluate external images with a frozen checkpoint; never updates parameters."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from segment_ocr.glucose_real import GlucoseReader, ROOT, WEIGHTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/glucose_new_external.json")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite {args.output}")
    reader = GlucoseReader(args.weights, args.device)
    previews = args.output.parent / "glucose_external_previews"
    previews.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, path in enumerate(args.images, 1):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        start = time.perf_counter()
        result = reader.predict(image)
        elapsed = time.perf_counter() - start
        preview = image.copy()
        draw = ImageDraw.Draw(preview)
        for item in result["primary_digit_boxes"]:
            draw.rectangle(item["xyxy"], outline="red", width=3)
            draw.text(item["xyxy"][:2], item["class"], fill="blue")
        for item in result["decimal_candidates"]:
            draw.rectangle(item["xyxy"], outline="lime", width=2)
        preview.thumbnail((1080, 1080))
        preview.save(previews / f"{index:02d}.jpg", quality=90)
        rows.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "latency_ms": round(elapsed * 1000, 1), **result})
        print(json.dumps({"file": path.name, "reading": result["reading"],
                          "status": result["status"], "latency_ms": rows[-1]["latency_ms"]}, ensure_ascii=False), flush=True)
    report = {"checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
              "checkpoint_epoch": reader.checkpoint_epoch, "device": str(reader.device), "rows": rows}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
