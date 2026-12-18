"""Inspect publisher annotations without manufacturing missing reading labels."""
import collections
import hashlib
import json
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/yuva_eb"
OUT = ROOT / "reports/audit"
OUT.mkdir(parents=True, exist_ok=True)
coco = json.loads(next(RAW.glob("export*.json")).read_text())
categories = {x["id"]: x["name"].split()[-1] for x in coco["categories"]}
annotations = collections.defaultdict(list)
for item in coco["annotations"]:
    annotations[item["image_id"]].append(item)
paths = {p.stem: p for p in (RAW / "RAW IMAGES").rglob("*") if p.suffix.lower() in {".jpg", ".png", ".jpeg"}}
records = []
for item in coco["images"]:
    number = re.search(r"-(\d+)\.[jJ][pP][gG]$", item["file_name"])[1]
    path = paths[number]
    image = Image.open(path).convert("RGB")
    boxes = sorted(annotations[item["id"]], key=lambda a: a["bbox"][0])
    points = [[x, y, x+w, y+h] for x, y, w, h in [a["bbox"] for a in boxes]]
    merged = [min(a[0] for a in points), min(a[1] for a in points), max(a[2] for a in points), max(a[3] for a in points)]
    digit_string = "".join(categories[a["category_id"]] for a in boxes)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {"id": number, "path": path.relative_to(ROOT).as_posix(), "digit_labels": digit_string,
              "box": merged, "digit_boxes": points, "sha256": digest, "image_size": list(image.size),
              "annotation_size": [item["width"], item["height"]], "capture_condition": path.parent.name,
              "exif_orientation": Image.open(path).getexif().get(274)}
    assert image.size == (item["width"], item["height"]), record
    assert all(0 <= p[0] < p[2] <= image.width and 0 <= p[1] < p[3] <= image.height for p in points), record
    records.append(record)
records.sort(key=lambda r: int(r["id"]))
(OUT / "raw_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
for start in range(0, len(records), 28):
    sheet = Image.new("RGB", (1400, 7*148), "white")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(records[start:start+28]):
        image = Image.open(ROOT / record["path"]).convert("RGB")
        x1, y1, x2, y2 = record["box"]
        margin = (y2-y1)*.18
        crop = image.crop((max(0,x1-margin),max(0,y1-margin), min(image.width,x2+margin), min(image.height,y2+margin)))
        crop.thumbnail((340, 115))
        x, y = (index%4)*350, (index//4)*148
        sheet.paste(crop, (x, y+25))
        draw.text((x+4,y+4), f"{record['id']}: publisher digits {record['digit_labels']}", fill="black")
    sheet.save(OUT / f"crops_{start//28+1}.jpg", quality=95)
for start in range(0, len(records), 42):
    sheet = Image.new("RGB", (1500, 7*190), "white")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(records[start:start+42]):
        image = Image.open(ROOT / record["path"]).convert("RGB")
        image.thumbnail((245,160))
        x, y = (index%6)*250, (index//6)*190
        sheet.paste(image, (x,y+25))
        draw.text((x+4,y+4), f"{record['id']}: {record['digit_labels']}", fill="black")
    sheet.save(OUT / f"full_{start//42+1}.jpg", quality=95)
print(json.dumps({"raw_images":len(paths), "annotated_images":len(records), "conditions":dict(collections.Counter(r['capture_condition'] for r in records)),
                  "label_lengths":dict(collections.Counter(len(r['digit_labels']) for r in records)),
                  "exact_duplicates":len(records)-len(set(r['sha256'] for r in records)),
                  "missing_ids":sorted(set(paths)-{r['id'] for r in records})}, indent=2))
