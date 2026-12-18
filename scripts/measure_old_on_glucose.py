"""Freeze and record the old electric-meter CNN behavior on supplied photos."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

from segment_ocr.predict import Pipeline
from segment_ocr.models import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    model = Pipeline()
    model.recognizer("cnn")
    rows = []
    for path in args.images:
        with Image.open(path) as source:
            result = model.predict(ImageOps.exif_transpose(source).convert("RGB"), "cnn")
        rows.append({"file": path.name, "reading": result["reading"],
                     "box_xyxy": result["box_xyxy"], "detector_score": result["detector_score"]})
    output = ROOT / "reports/glucose_old_baseline_external.json"
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
