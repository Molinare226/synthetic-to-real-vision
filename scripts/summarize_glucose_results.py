"""Report frozen-test failures without modifying labels or tuning the model."""
import json
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

from segment_ocr.glucose_real import ROOT, records_for


def main():
    report = json.loads((ROOT / "reports/glucose_test_results.json").read_text(encoding="utf-8"))
    records = {record["id"]: record for record in records_for("test")}
    failures = [row for row in report["rows"] if row["target"] != row["prediction"]]
    counts = Counter()
    canvas = Image.new("RGB", (4 * 350, ((len(failures) + 3) // 4) * 300), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for index, row in enumerate(failures):
        prediction = row["prediction"]
        if prediction is None:
            category = "no_reading"
        elif row["target"].replace(".", "") == prediction.replace(".", ""):
            category = "decimal_only_string_difference"
        else:
            category = "digit_string_difference"
        counts[category] += 1
        row["error_category"] = category
        x, y = (index % 4) * 350, (index // 4) * 300
        with Image.open(ROOT / records[row["id"]]["path"]) as source:
            thumbnail = source.convert("RGB")
        thumbnail.thumbnail((340, 240))
        canvas.paste(thumbnail, (x + (350 - thumbnail.width) // 2, y))
        draw.text((x + 5, y + 244), row["source_stem"], font=font, fill="black")
        draw.text((x + 5, y + 266), f"Label: {row['target']} | Pred: {prediction}", font=font, fill="black")
    canvas.save(ROOT / "reports/glucose_test_failures.jpg", quality=90)
    result = {"counts": dict(counts), "caveat": "String comparisons only. Label errors may remain; no test label was changed after evaluation.",
              "failures": [{k: v for k, v in row.items() if k != "all_digit_boxes"} for row in failures]}
    (ROOT / "reports/glucose_error_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    main()
