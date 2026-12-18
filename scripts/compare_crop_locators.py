"""Compare Paddle text boxes with the frozen project locator on validation only."""
import json
from pathlib import Path

from PIL import Image, ImageOps

from segment_ocr.data import load_records, reading_crop
from segment_ocr.metrics import box_iou, string_metrics
from segment_ocr.models import ROOT
from segment_ocr.predict import Pipeline


def main():
    paddle = json.loads((ROOT / "reports/paddle_detection_val.json").read_text(encoding="utf-8"))
    boxes = {row["id"]: row for row in paddle["details"]}
    pipeline = Pipeline()
    predictions = {kind: {route: [] for route in ("project", "paddle_largest", "hybrid")} for kind in ("cnn", "vit")}
    rows = []
    for record in load_records("val"):
        image = ImageOps.exif_transpose(Image.open(ROOT / record["path"])).convert("RGB")
        own_box, _score = pipeline.locate(image)
        candidates = boxes[record["id"]]["all_boxes"]
        paddle_box = boxes[record["id"]]["selected_box"]
        closest = max(candidates, key=lambda b: box_iou(b, own_box)) if own_box and candidates else None
        # Fallback to the project detector when Paddle gives no nearby text box.
        hybrid_box = closest if closest and box_iou(closest, own_box) >= 0.5 else own_box
        route_boxes = {"project": own_box, "paddle_largest": paddle_box, "hybrid": hybrid_box}
        result = {"id": record["id"], "truth": record["reading"], "route_boxes": route_boxes,
                  "iou": {route: box_iou(box, record["box"]) if box else 0 for route, box in route_boxes.items()},
                  "predictions": {}}
        for kind in predictions:
            result["predictions"][kind] = {}
            for route, box in route_boxes.items():
                reading = pipeline.read_crop(reading_crop(image, box), kind) if box else ""
                result["predictions"][kind][route] = reading
                predictions[kind][route].append({"target": record["reading"], "prediction": reading})
        rows.append(result)
    report = {"n": len(rows),
              "locator": {route: {"recall_iou_05": sum(x["iou"][route] >= 0.5 for x in rows),
                                  "mean_iou": sum(x["iou"][route] for x in rows) / len(rows)}
                          for route in ("project", "paddle_largest", "hybrid")},
              "recognition": {kind: {route: string_metrics(items) for route, items in routes.items()}
                              for kind, routes in predictions.items()}, "rows": rows}
    output = ROOT / "reports/crop_locator_validation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
