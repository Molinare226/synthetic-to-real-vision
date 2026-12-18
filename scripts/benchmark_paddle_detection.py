"""Benchmark PaddleOCR text boxes against fixed validation readout boxes.

No recognition model or ground-truth box is used for candidate selection.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / (aa + bb - intersection) if aa + bb > intersection else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "third_party/PaddleOCR-release-2.6"))
    from tools.infer.utility import init_args
    from tools.infer.predict_det import TextDetector

    options = init_args().parse_args([])
    options.use_gpu = False
    options.det_model_dir = str(args.model_dir)
    detector = TextDetector(options)
    rows = json.loads((args.input_dir / "metadata.json").read_text(encoding="utf-8"))
    details = []
    for row in rows:
        image = cv2.imread(str(args.input_dir.parent / row["image"]))
        if image is None:
            raise ValueError(row["image"])
        polygons, elapsed = detector(image)
        boxes = []
        for polygon in polygons if polygons is not None else []:
            points = np.asarray(polygon)
            boxes.append([float(points[:, 0].min()), float(points[:, 1].min()),
                          float(points[:, 0].max()), float(points[:, 1].max())])
        # This label-free rule picks the largest detected region, as the meter
        # readout usually occupies the largest line in these photos.
        chosen = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if boxes else None
        details.append({"id": row["id"], "gt_box": row["box"], "all_boxes": boxes,
                        "selected_box": chosen, "selected_iou": box_iou(chosen, row["box"]) if chosen else 0,
                        "oracle_best_iou": max((box_iou(b, row["box"]) for b in boxes), default=0),
                        "seconds": elapsed})
    result = {"n": len(details), "selected_recall_iou_05": sum(x["selected_iou"] >= 0.5 for x in details),
              "oracle_recall_iou_05": sum(x["oracle_best_iou"] >= 0.5 for x in details),
              "selected_mean_iou": sum(x["selected_iou"] for x in details) / len(details),
              "details": details}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}))


if __name__ == "__main__":
    main()
