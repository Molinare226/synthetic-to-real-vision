"""Evaluate a frozen glucose checkpoint on one labeled split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from .glucose_real import GlucoseReader, WEIGHTS, match_counts, records_for
from .glucose_real import ROOT


def truth_text(record):
    ordered = sorted(record["objects"], key=lambda o: (o["xyxy"][0] + o["xyxy"][2]) / 2)
    return "".join(obj["class"] for obj in ordered)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--device", default=None)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    output = args.output or ROOT / f"reports/glucose_{args.split}_results.json"
    if output.exists():
        raise RuntimeError(f"Report exists: {output}")
    reader = GlucoseReader(args.weights, args.device)
    records = records_for(args.split)
    rows = []
    for record in records:
        with Image.open(ROOT / record["path"]) as image:
            prediction = reader.predict(image)
        rows.append({"id": record["id"], "source_stem": record["source_stem"],
                     "target": truth_text(record), "prediction": prediction["reading"],
                     "all_digit_boxes": prediction["all_digit_boxes"]})
    metric = match_counts([row["all_digit_boxes"] for row in rows], records)
    exact = sum(row["target"] == row["prediction"] for row in rows)
    result = {"split": args.split, "images": len(rows), "reading_exact": exact,
              "reading_exact_rate": exact / len(rows), "digit_box_metrics": metric,
              "checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
              "caveat": "Ground-truth reading is reconstructed from corrected digit/dot boxes; annotation errors may remain.",
              "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
