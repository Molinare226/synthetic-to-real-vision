"""Real-only refinement: reading crops, rotation and dot-aware model selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import functional as TF

from .glucose_real import CLASSES, DATA, ROOT, WEIGHTS, collate, make_model, match_counts, records_for, tensor_detections
from .glucose_train import freeze_batchnorm, seed_all


def rotate_boxes(image, boxes, angle):
    """PIL positive-angle rotation, with all box corners transformed consistently."""
    old_w, old_h = image.size
    rotated = image.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=(128, 128, 128))
    radians = math.radians(angle)
    c, s = math.cos(radians), math.sin(radians)
    new_boxes = []
    for x1, y1, x2, y2 in boxes:
        corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
        points = [(c * (x - old_w / 2) + s * (y - old_h / 2) + rotated.width / 2,
                   -s * (x - old_w / 2) + c * (y - old_h / 2) + rotated.height / 2) for x, y in corners]
        new_boxes.append([min(x for x, _ in points), min(y for _, y in points),
                          max(x for x, _ in points), max(y for _, y in points)])
    return rotated, new_boxes


class FocusDigits(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(ROOT / record["path"]) as source:
            image = source.convert("RGB")
        boxes = [obj["xyxy"][:] for obj in record["objects"]]
        if random.random() < .55:
            # Real pixels only; leave context around all labeled reading digits/dots.
            x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
            pad = (y2 - y1) * random.uniform(.35, .85)
            left, top = max(0, math.floor(x1 - pad)), max(0, math.floor(y1 - pad))
            right, bottom = min(image.width, math.ceil(x2 + pad)), min(image.height, math.ceil(y2 + pad))
            image = image.crop((left, top, right, bottom))
            boxes = [[a-left, b-top, c-left, d-top] for a, b, c, d in boxes]
        if random.random() < .6:
            image, boxes = rotate_boxes(image, boxes, random.uniform(-40, 40))
        image = ImageEnhance.Brightness(image).enhance(random.uniform(.7, 1.3))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(.7, 1.4))
        if random.random() < .1:
            image = image.filter(ImageFilter.GaussianBlur(random.uniform(.1, .6)))
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor([CLASSES.index(o["class"]) for o in record["objects"]]),
                  "image_id": torch.tensor([index])}
        return TF.to_tensor(image), target, record["id"]


@torch.inference_mode()
def validate(model, records, device):
    model.eval()
    predictions = []
    for record in records:
        with Image.open(ROOT / record["path"]) as source:
            image = TF.to_tensor(source.convert("RGB")).to(device)
        predictions.append(tensor_detections(model([image])[0]))
    overall = match_counts(predictions, records)
    dot_predictions = [[d for d in p if d["class"] == "."] for p in predictions]
    dot_targets = [{"objects": [o for o in r["objects"] if o["class"] == "."]} for r in records]
    dot_metrics = match_counts(dot_predictions, dot_targets)
    return {"overall": overall, "decimal": dot_metrics,
            "selection_score": (overall["f1_iou50"] + dot_metrics["f1_iou50"]) / 2}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--initial", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/glucose_refined")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "best.pt").exists():
        raise RuntimeError("Use a new output directory")
    seed_all(20261217)
    device = torch.device(args.device)
    state = torch.load(args.initial, map_location="cpu", weights_only=True)
    model = make_model(False, float(state["config"]["dropout"]))
    model.load_state_dict(state["state_dict"])
    model.to(device)
    train, val = records_for("train"), records_for("val")
    # Dotted readings are sampled twice as often, without duplicating val/test data.
    sampler = WeightedRandomSampler([2. if any(o["class"] == "." for o in r["objects"]) else 1. for r in train],
                                    len(train), generator=torch.Generator().manual_seed(20261217))
    loader = DataLoader(FocusDigits(train), batch_size=4, sampler=sampler, num_workers=2, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(loader), eta_min=2e-6)
    config = {**state["config"], "epochs": args.epochs, "lr": 3e-5, "seed": 20261217,
              "initial_checkpoint_sha256": hashlib.sha256(args.initial.read_bytes()).hexdigest(),
              "manifest_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
              "augmentation": "55% real reading crops, 60% rotations +/-40 degrees, photometric jitter; no synthetic scenes",
              "sampling": "2x weight for training photos with annotated decimal",
              "selection": "mean of validation all-class F1 and decimal-only F1 at IoU .5",
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": str(torch.__version__)}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    history, start = [], time.perf_counter()
    best = -1.
    # Preserve the original weights if refinement never beats them on the same criterion.
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            model.train()
            freeze_batchnorm(model)
            for images, targets, _ in loader:
                loss = sum(model([im.to(device) for im in images],
                                 [{k: v.to(device) for k, v in t.items()} for t in targets]).values())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite refinement loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach().cpu()))
        metrics = validate(model, val, device)
        row = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else None,
               "validation": metrics, "elapsed_seconds": time.perf_counter() - start}
        history.append(row)
        print(json.dumps(row), flush=True)
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if metrics["selection_score"] > best:
            best = metrics["selection_score"]
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "config": config, "epoch": epoch, "validation": metrics}, args.output / "best.pt")
    (args.output / "summary.json").write_text(json.dumps({"wall_seconds": time.perf_counter()-start,
        "best_selection_score": best, "epochs": args.epochs}, indent=2), encoding="utf-8")
    print("COMPLETED", flush=True)


if __name__ == "__main__":
    main()
