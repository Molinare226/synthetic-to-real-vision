"""Inspect model evidence for debugging, without changing deployed thresholds."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image

from segment_ocr.glucose_robust import RobustGlucoseReader, digit_rows, bounds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    reader = RobustGlucoseReader()
    image = Image.open(args.image).convert("RGB")
    rows = []
    for angle in (0, -45, -30, -15, 15, 30, 45):
        view = image.rotate(angle, expand=True, resample=Image.Resampling.BILINEAR, fillcolor=(128,128,128))
        detections = reader.detect(view)
        for row in digit_rows(detections):
            if not 2 <= len(row) <= 3:
                continue
            box = bounds(row)
            h = box[3]-box[1]
            crop = view.crop((max(0, math.floor(box[0]-.45*h)), max(0, math.floor(box[1]-.45*h)),
                              min(view.width, math.ceil(box[2]+.45*h)), min(view.height, math.ceil(box[3]+.45*h))))
            crop_detections = reader.detect(crop)
            rows.append({"angle": angle, "digits": "".join(d["class"] for d in row), "row": row,
                         "crop_detections": crop_detections})
        if angle == -45:
            view.save(args.output.with_suffix(".jpg"))
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps([{k:v for k,v in r.items() if k not in {"row", "crop_detections"}} for r in rows]))


if __name__ == "__main__":
    main()
