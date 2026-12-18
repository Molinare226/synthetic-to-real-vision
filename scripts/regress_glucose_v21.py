"""Target the previous rejections and multi-device controls affected by v2.1."""
import argparse
import json
from pathlib import Path

from PIL import Image

from segment_ocr.glucose_real import ROOT, records_for
from segment_ocr.glucose_robust import RobustGlucoseReader


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--multiple-photo", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "reports/glucose_v21_rejection_regression.json")
    args = p.parse_args()
    if args.output.exists():
        raise RuntimeError("Report already exists")
    reader = RobustGlucoseReader()
    rows = []
    for split, report_name in (("val", "glucose_v2_val_final.json"), ("test", "glucose_v2_test_regression.json")):
        old = json.loads((ROOT / "reports" / report_name).read_text(encoding="utf-8"))
        records = {r["id"]: r for r in records_for(split)}
        for prior in old["rows"]:
            if prior["status"] not in {"uncertain_reading", "multiple_devices"}:
                continue
            with Image.open(ROOT / records[prior["id"]]["path"]) as image:
                result = reader.predict(image)
            rows.append({"id": prior["id"], "target": prior["target"], "before_status": prior["status"],
                         "reading": result["reading"], "status": result["status"],
                         "reading_verification": result.get("reading_verification")})
    original = Image.open(args.multiple_photo).convert("RGB")
    controls = [("original", original), ("rotate_minus_10", original.rotate(-10, expand=True, fillcolor="white")),
                ("rotate_plus_10", original.rotate(10, expand=True, fillcolor="white")),
                ("resize_70_percent", original.resize((round(original.width*.7), round(original.height*.7))))]
    multi_rows = []
    for name, image in controls:
        result = reader.predict(image)
        multi_rows.append({"variant": name, "reading": result["reading"], "status": result["status"], "message": result["message"]})
    summary = {"retested_previous_rejections": len(rows),
               "recovered_correct": sum(r["reading"] == r["target"] for r in rows),
               "new_wrong_acceptances": sum(r["reading"] is not None and r["reading"] != r["target"] for r in rows),
               "previous_multi_still_rejected": all(r["status"] == "multiple_devices" for r in rows if r["before_status"] == "multiple_devices"),
               "multi_controls_passed": sum(r["reading"] is None and r["status"] == "multiple_devices" and r["message"] == "Please provide a single device." for r in multi_rows),
               "multi_controls_total": len(multi_rows),
               "scope": "Targeted regression only, not a fresh full benchmark; annotated strings may contain errors.",
               "rows": rows, "multi_controls": multi_rows}
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    assert summary["previous_multi_still_rejected"]
    assert summary["multi_controls_passed"] == len(multi_rows)
    assert summary["new_wrong_acceptances"] == 0


if __name__ == "__main__":
    main()
