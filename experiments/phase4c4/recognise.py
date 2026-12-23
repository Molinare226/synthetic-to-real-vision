"""Run the standalone Phase 4C.4 hierarchy on a single photograph."""
import argparse
import json
from pathlib import Path

from PIL import Image

from experiments.phase4c4.annotations import load
from experiments.phase4c4.pipeline import Filter, Hierarchy, Reader
from experiments.phase4c4.regions import RegionDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "screen", "reading", "digits", "policy"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unit", choices=("mg/dL", "mmol/L"), default="mg/dL")
    args = parser.parse_args()
    policy = load(args.policy)
    screen = RegionDetector(args.screen, "screen", device=args.device)
    region = RegionDetector(args.reading, "reading", device=args.device)
    digits = Reader(args.digits, device=args.device, policy=Filter(
        policy["iou_threshold"], policy["confidence"], policy["digit_aware"]
    ))
    hierarchy = Hierarchy(screen, region, digits, screen.threshold, region.threshold)
    with Image.open(args.image) as image:
        result = hierarchy.run(image, args.unit)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
