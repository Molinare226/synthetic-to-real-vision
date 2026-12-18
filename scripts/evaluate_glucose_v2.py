"""Save accepted/rejected predictions from the robust pipeline with no tuning."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from segment_ocr.glucose_real import ROOT, records_for
from segment_ocr.glucose_robust import RobustGlucoseReader, REFINED_WEIGHTS


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--split", choices=["val", "test"])
    source.add_argument("--images", nargs="+", type=Path)
    p.add_argument("--weights", type=Path, default=REFINED_WEIGHTS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--unit", choices=["mmol/L", "mg/dL"], default=None)
    args = p.parse_args()
    if args.output.exists():
        raise RuntimeError("Report already exists")
    if args.split:
        cases = [{"id": r["id"], "path": ROOT/r["path"], "target": "".join(o["class"] for o in sorted(r["objects"], key=lambda o: (o["xyxy"][0]+o["xyxy"][2])/2))}
                 for r in records_for(args.split)]
    else:
        cases = [{"id": path.name, "path": path} for path in args.images]
    reader = RobustGlucoseReader(args.weights, args.device)
    rows = []
    for i, case in enumerate(cases):
        with Image.open(case["path"]) as image:
            result = reader.predict(image, unit=args.unit)
        row = {"id": case["id"], **result}
        if "target" in case:
            row["target"] = case["target"]
        rows.append(row)
        if not args.split or (i+1) % 50 == 0:
            print(json.dumps({"index": i+1, "id": case["id"], "reading": result["reading"], "status": result["status"]}, ensure_ascii=False), flush=True)
    accepted = sum(r["reading"] is not None for r in rows)
    correct = sum(r.get("target") == r["reading"] and r["reading"] is not None for r in rows) if args.split else None
    report = {"images": len(rows), "accepted": accepted, "correct": correct,
              "exact_rate_all": correct / len(rows) if args.split else None,
              "accuracy_among_accepted": correct / max(accepted, 1) if args.split else None,
              "statuses": dict(Counter(r["status"] for r in rows)),
              "checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
              "caveat": "Previously inspected benchmark: regression measurement, not a fresh independent test. Ground-truth strings reconstructed from imperfect boxes.", "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
