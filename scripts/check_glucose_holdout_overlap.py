"""Check exact and coarse perceptual overlap of user photos with training data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def dhash(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("L").resize((9, 8))
    arr = np.asarray(image)
    return sum(int(bit) << i for i, bit in enumerate((arr[:, 1:] > arr[:, :-1]).flat))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", type=Path)
    args = p.parse_args()
    records = json.loads((ROOT / "data/glucose_real/manifest.json").read_text(encoding="utf-8"))["records"]
    hashes = [(record, dhash(ROOT / record["path"])) for record in records]
    output = []
    for path in args.images:
        h = dhash(path)
        closest = sorted((((h ^ other).bit_count(), record) for record, other in hashes),
                         key=lambda pair: pair[0])[:5]
        digest = sha256(path)
        output.append({"file": path.name, "exact_match": any(digest == record["sha256"] for record in records),
                       "closest_dhash": [{"distance": distance, "split": rec["split"],
                                           "source_stem": rec["source_stem"]} for distance, rec in closest]})
    report = ROOT / "reports/glucose_holdout_overlap.json"
    report.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
