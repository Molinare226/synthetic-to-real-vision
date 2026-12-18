"""Produce a deterministic visual spot check of corrected validation labels."""
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "data/glucose_real/manifest.json").read_text(encoding="utf-8"))
records = [r for r in manifest["records"] if r["split"] == "val"]
samples = random.Random(20261216).sample(records, 12)
sheet = Image.new("RGB", (4 * 320, 3 * 345), "white")
draw = ImageDraw.Draw(sheet)
for n, item in enumerate(samples):
    image = Image.open(ROOT / item["path"]).convert("RGB")
    marks = ImageDraw.Draw(image)
    for obj in item["objects"]:
        marks.rectangle(obj["xyxy"], outline="lime", width=2)
        marks.text((obj["xyxy"][0], max(0, obj["xyxy"][1] - 13)), obj["class"], fill="red")
    thumb = ImageOps.contain(image, (310, 310))
    x, y = (n % 4) * 320, (n // 4) * 345
    sheet.paste(thumb, (x, y))
    text = "".join(o["class"] for o in sorted(item["objects"], key=lambda o: o["xyxy"][0]))
    draw.text((x, y + 312), f"{item['source_stem']}: {text}", fill="black")
out = ROOT / "reports/glucose_label_examples.jpg"
out.parent.mkdir(exist_ok=True)
sheet.save(out, quality=90)
print(out)
