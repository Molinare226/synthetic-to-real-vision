"""Real-glucometer digit detector and conservative reading assembly.

RetinaNet supplies focal classification loss. The COCO backbone and regression
head are transferred; the eleven-way digit/dot head is fine-tuned on glucometer photos.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch import nn
from torch.utils.data import Dataset
from torchvision.models.detection import (
    RetinaNet_ResNet50_FPN_V2_Weights, retinanet_resnet50_fpn_v2,
)
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/glucose_real/manifest.json"
WEIGHTS = ROOT / "artifacts/glucose_real/best.pt"
CLASSES = "0123456789."


def make_model(pretrained: bool = False, dropout: float = 0.10):
    if pretrained:
        model = retinanet_resnet50_fpn_v2(
            weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1,
            min_size=640, max_size=960, score_thresh=0.28,
            detections_per_img=100, topk_candidates=300,
        )
        old_head = model.head.classification_head
        new_head = RetinaNetClassificationHead(
            256, model.anchor_generator.num_anchors_per_location()[0], len(CLASSES),
            norm_layer=lambda channels: nn.GroupNorm(32, channels),
        )
        new_head.conv.load_state_dict(old_head.conv.state_dict())
        model.head.classification_head = new_head
    else:
        model = retinanet_resnet50_fpn_v2(
            weights=None, weights_backbone=None, num_classes=len(CLASSES),
            min_size=640, max_size=960, score_thresh=0.28,
            detections_per_img=100, topk_candidates=300,
        )
    # Conv head already uses GroupNorm. Spatial dropout regularizes the new task.
    model.head.classification_head.conv.add_module("task_dropout", nn.Dropout2d(dropout))
    return model


def records_for(split: str, manifest_path: Path = DATA) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [record for record in manifest["records"] if record["split"] == split]


class GlucoseDigits(Dataset):
    def __init__(self, records: list[dict], augment: bool = False):
        self.records, self.augment = records, augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(ROOT / record["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.augment:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(.65, 1.35))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(.70, 1.30))
            if random.random() < .15:
                image = image.filter(ImageFilter.GaussianBlur(random.uniform(.1, 1.0)))
            if random.random() < .12:
                image = ImageOps.grayscale(image).convert("RGB")
        objects = record["objects"]
        boxes = torch.tensor([item["xyxy"] for item in objects], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([CLASSES.index(item["class"]) for item in objects], dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels,
                  "image_id": torch.tensor([index], dtype=torch.int64)}
        return TF.to_tensor(image), target, record["id"]


def collate(items):
    return [item[0] for item in items], [item[1] for item in items], [item[2] for item in items]


def iou(a, b) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., right - left) * max(0., bottom - top)
    area_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    return intersection / max(1e-9, area_a + area_b - intersection)


def match_counts(predictions: list[dict], targets: list[dict], threshold: float = .35):
    tp = fp = fn = exact = 0
    for prediction, target in zip(predictions, targets):
        order = np.argsort([-p["score"] for p in prediction])
        used = set()
        image_tp = image_fp = 0
        for position in order:
            item = prediction[int(position)]
            if item["score"] < threshold:
                continue
            choices = [(iou(item["xyxy"], truth["xyxy"]), j)
                       for j, truth in enumerate(target["objects"])
                       if j not in used and item["class"] == truth["class"]]
            best = max(choices, default=(0., -1))
            if best[0] >= .5:
                used.add(best[1]); image_tp += 1
            else:
                image_fp += 1
        missing = len(target["objects"]) - len(used)
        tp += image_tp; fp += image_fp; fn += missing
        exact += int(image_fp == 0 and missing == 0)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {"precision_iou50": precision, "recall_iou50": recall,
            "f1_iou50": 2 * precision * recall / max(1e-9, precision + recall),
            "exact_digit_set": exact / max(1, len(targets)),
            "tp": tp, "fp": fp, "fn": fn, "images": len(targets)}


def tensor_detections(output: dict, score_threshold: float = .28) -> list[dict]:
    rows = []
    for box, label, score in zip(output["boxes"].cpu().tolist(),
                                 output["labels"].cpu().tolist(),
                                 output["scores"].cpu().tolist()):
        if score >= score_threshold:
            rows.append({"xyxy": [round(float(v), 2) for v in box],
                         "class": CLASSES[label],
                         "score": round(float(score), 4)})
    return rows


def primary_line(detections: list[dict], image_size: tuple[int, int]) -> list[dict]:
    """Choose a large, horizontal digit row; no medical-value prior is used."""
    _, height = image_size
    candidates = [d for d in detections if d["score"] >= .38 and d["class"] in set("0123456789")]
    best, best_score = [], -1e9
    for anchor in candidates:
        ax = anchor["xyxy"]
        ah = ax[3] - ax[1]
        if ah <= 0:
            continue
        ay = (ax[1] + ax[3]) / 2
        line = []
        for item in candidates:
            box = item["xyxy"]
            ih = box[3] - box[1]
            iy = (box[1] + box[3]) / 2
            if .58 <= ih / ah <= 1.72 and abs(iy - ay) <= .42 * max(ih, ah):
                line.append(item)
        line.sort(key=lambda d: (d["xyxy"][0] + d["xyxy"][2]) / 2)
        unique = []
        for item in sorted(line, key=lambda d: -d["score"]):
            if not any(iou(item["xyxy"], prior["xyxy"]) > .55 for prior in unique):
                unique.append(item)
        line = sorted(unique, key=lambda d: (d["xyxy"][0] + d["xyxy"][2]) / 2)
        if not 2 <= len(line) <= 3:
            continue
        heights = [d["xyxy"][3] - d["xyxy"][1] for d in line]
        center = sum((d["xyxy"][1] + d["xyxy"][3]) / 2 for d in line) / len(line)
        score = np.median(heights) / max(height, 1) + .03 * len(line)
        score += .015 * sum(d["score"] for d in line) / len(line)
        score -= .03 * abs(center / max(height, 1) - .5)
        if score > best_score:
            best, best_score = line, score
    return best


def assemble_reading(detections: list[dict], image_size: tuple[int, int]) -> dict:
    line = primary_line(detections, image_size)
    digits = "".join(item["class"] for item in line)
    points = [item for item in detections if item["class"] == "." and item["score"] >= .38]
    reading = digits if digits else None
    if line and points:
        possible = []
        for i, digit in enumerate(line[:-1]):
            left, right = digit["xyxy"], line[i + 1]["xyxy"]
            height = min(left[3] - left[1], right[3] - right[1])
            for point in points:
                dot = point["xyxy"]
                px, py = (dot[0] + dot[2]) / 2, (dot[1] + dot[3]) / 2
                left_center = (left[0] + left[2]) / 2
                right_center = (right[0] + right[2]) / 2
                if (left_center < px < right_center
                        and min(left[1], right[1]) + .62 * height <= py <= max(left[3], right[3]) + .15 * height
                        and dot[3] - dot[1] < .4 * height):
                    possible.append((point["score"], i, point))
        selected = max(possible, default=None, key=lambda entry: entry[0])
        ordered = []
        for i, digit in enumerate(line):
            ordered.append(digit["class"])
            if selected and i == selected[1]:
                ordered.append(".")
        reading = "".join(ordered)
    return {"reading": reading, "unit": None, "status": "candidate_needs_review" if digits else "no_reading",
            "digits": digits, "primary_digit_boxes": line,
            "decimal_candidates": points, "all_digit_boxes": detections,
            "note": "Digit and decimal boxes are model predictions; unit is not trained. Verify against the photo."}


class GlucoseReader:
    def __init__(self, checkpoint: Path = WEIGHTS, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = make_model(False, float(state["config"]["dropout"]))
        self.model.load_state_dict(state["state_dict"])
        self.model.to(self.device).eval()
        self.config = state["config"]
        self.checkpoint_epoch = int(state["epoch"])

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict:
        image = ImageOps.exif_transpose(image).convert("RGB")
        output = self.model([TF.to_tensor(image).to(self.device)])[0]
        return assemble_reading(tensor_detections(output), image.size)
