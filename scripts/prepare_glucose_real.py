"""Import the GlucometerOCR v3 COCO export, preserving source-image groups."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/glucometerocr_v3"
OUT = ROOT / "data/glucose_real"
RAW_CLASSES = set("0123456789") | {"-", "sevensegmentdisplay"}
EXCLUDED_SOURCE_STEMS = {"mmol_46_jpg": "Only one large region is mislabeled as a decimal dot; two main digits unannotated"}


def corrected_class(raw: str) -> str:
    """Roboflow export is shifted: visual 6, dot, 3 is labeled 7, 0, 4."""
    if raw == "0":
        return "."
    if raw in "123456789":
        return str(int(raw) - 1)
    if raw == "-":
        return "9"
    raise ValueError(f"Unexpected annotation class {raw}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_export(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        if len(members) > 20000 or sum(m.file_size for m in members) > 4 * 1024**3:
            raise ValueError("Unexpectedly large archive")
        base = destination.resolve()
        for member in members:
            target = (base / member.filename).resolve()
            if target != base and base not in target.parents:
                raise ValueError(f"Unsafe archive path: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as src, target.open("wb") as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)


def find_split(root: Path, split: str) -> tuple[Path, Path]:
    names = ("valid", "val") if split == "val" else (split,)
    matches = [p for name in names for p in root.rglob("_annotations.coco.json") if p.parent.name.lower() == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one COCO file for {split}, got {matches}")
    return matches[0].parent, matches[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=None)
    args = parser.parse_args()
    archives = [args.zip] if args.zip else list(RAW.glob("*.zip"))
    if len(archives) != 1 or not archives[0].is_file():
        parser.error("Put exactly one Roboflow COCO JSON ZIP in data/raw/glucometerocr_v3 or pass --zip")
    archive = archives[0]
    extract_root = RAW / "extracted"
    extract_export(archive, extract_root)
    records = []
    counts = Counter()
    hashes: dict[str, str] = {}
    stems: dict[str, str] = {}
    duplicate_pairs = []
    source_group_overlap = []
    for split in ("train", "val", "test"):
        folder, annotation_path = find_split(extract_root, split)
        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
        categories = {cat["id"]: str(cat["name"]) for cat in coco["categories"]}
        if set(categories.values()) != RAW_CLASSES:
            raise ValueError(f"Unexpected classes: {categories}")
        by_image: dict[int, list] = {item["id"]: [] for item in coco["images"]}
        for ann in coco["annotations"]:
            raw_label = categories[ann["category_id"]]
            label = corrected_class(raw_label)
            x, y, w, h = map(float, ann["bbox"])
            if w <= 0 or h <= 0:
                continue
            by_image[ann["image_id"]].append({"xyxy": [x, y, x + w, y + h],
                                               "class": label, "raw_class": raw_label})
        for item in coco["images"]:
            image_path = folder / item["file_name"]
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            with Image.open(image_path) as image:
                width, height = image.size
                image.verify()
            if width != item["width"] or height != item["height"]:
                raise ValueError(f"Dimension mismatch: {image_path}")
            digest = sha256(image_path)
            if digest in hashes and hashes[digest] != split:
                duplicate_pairs.append([hashes[digest], split, item["file_name"]])
            hashes[digest] = split
            source_stem = item["file_name"].split(".rf.")[0]
            if source_stem in stems and stems[source_stem] != split:
                source_group_overlap.append([source_stem, stems[source_stem], split])
            stems[source_stem] = split
            if source_stem in EXCLUDED_SOURCE_STEMS:
                continue
            boxes = by_image[item["id"]]
            records.append({"id": f"{split}/{item['id']}", "split": split,
                            "path": str(image_path.relative_to(ROOT)).replace("\\", "/"),
                            "width": width, "height": height, "sha256": digest,
                            "source_stem": source_stem, "objects": boxes})
            counts[f"{split}_images"] += 1
            for box in boxes:
                counts[f"class_{box['class']}"] += 1
    if duplicate_pairs:
        raise ValueError(f"Exact images span splits: {duplicate_pairs[:10]}")
    if source_group_overlap:
        raise ValueError(f"Original image stems span splits: {source_group_overlap[:10]}")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "https://universe.roboflow.com/ta2-miykr/glucometerocr/dataset/3",
                "license": "CC BY 4.0", "archive_sha256": sha256(archive),
                "annotation_scope": "digit 0-9 and decimal-point boxes; no screen, full-reading or unit label",
                "label_correction": "Published COCO class names are shifted by +1; raw 0 is dot, 1..9 are 0..8, '-' is 9. Visually audited on mmol_102, mmol_115, mg_1004 and mg_1016 validation images.",
                "training_augmentation": "Publisher v3 contains transformed copies of real train photographs",
                "synthetic_scene_images": 0, "records": records}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "audit.json").write_text(json.dumps({"counts": counts, "unique_original_stems": len(stems),
        "excluded_source_stems": EXCLUDED_SOURCE_STEMS,
        "exact_cross_split_duplicates": 0, "source_stem_cross_split_duplicates": 0,
        "warning": "Same device or near-duplicate images may cross published splits; external photo evaluation is separate."}, indent=2), encoding="utf-8")
    print(json.dumps({"counts": counts, "manifest": str(OUT / 'manifest.json')}, indent=2))


if __name__ == "__main__":
    main()
