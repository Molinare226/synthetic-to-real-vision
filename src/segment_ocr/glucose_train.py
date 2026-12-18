"""Fine-tune RetinaNet on real glucometer photos; never reads the test split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .glucose_real import DATA, GlucoseDigits, collate, make_model, match_counts, records_for, tensor_detections
ROOT = Path(__file__).resolve().parents[2]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)


def freeze_batchnorm(model):
    # Small real-photo batches should not rewrite COCO backbone running stats.
    for layer in model.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    predictions, targets = [], []
    for images, batch_targets, ids in loader:
        outputs = model([im.to(device) for im in images])
        predictions.extend(tensor_detections(item, .28) for item in outputs)
        for id_, target in zip(ids, batch_targets):
            boxes = target["boxes"].tolist()
            labels = target["labels"].tolist()
            from .glucose_real import CLASSES
            targets.append({"id": id_, "objects": [
                {"xyxy": box, "class": CLASSES[label]} for box, label in zip(boxes, labels)]})
    return match_counts(predictions, targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--dropout", type=float, default=.10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/glucose_real")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.dropout < 1 or args.epochs <= 0 or args.batch_size <= 0:
        parser.error("invalid training configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "best.pt").exists():
        raise RuntimeError("Output already has a checkpoint; use a new --output")
    seed_all(args.seed)
    device = torch.device(args.device)
    train_records = records_for("train")
    val_records = records_for("val")
    loader = DataLoader(GlucoseDigits(train_records, True), batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed), pin_memory=device.type == "cuda")
    val_loader = DataLoader(GlucoseDigits(val_records), batch_size=args.batch_size,
                            num_workers=args.num_workers, collate_fn=collate)
    model = make_model(True, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(loader), eta_min=2e-6)
    config = {"epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
              "dropout": args.dropout, "lr": args.lr, "weight_decay": 1e-4,
              "model": "torchvision RetinaNet ResNet50 FPN v2", "pretraining": "COCO_V1",
              "classification_loss": "RetinaNet sigmoid focal loss", "normalization": "GroupNorm head; backbone BatchNorm running stats frozen during fine-tuning",
              "augmentation": "publisher real-image transformations plus photometric jitter and light blur",
              "selection": "validation digit-box F1 at IoU 0.5; test and user photos untouched",
              "manifest_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
              "train_images": len(train_records), "val_images": len(val_records),
              "device": str(device), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch": str(torch.__version__)}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    history = []
    best = -1.
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        freeze_batchnorm(model)
        losses = []
        for images, targets, _ in loader:
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
            components = model(images, targets)
            loss = sum(components.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}: {components}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
        metrics = validate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "validation": metrics, "elapsed_seconds": time.perf_counter() - start}
        history.append(row)
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)
        if metrics["f1_iou50"] > best:
            best = metrics["f1_iou50"]
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": config,
                        "epoch": epoch, "validation": metrics}, args.output / "best.pt")
    summary = {**config, "best_val_f1_iou50": best, "wall_seconds": time.perf_counter() - start}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("COMPLETED " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
