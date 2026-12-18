"""Multi-view digit inference, explicit multi-reading rejection and unit-aware limits.

No numerical rescaling or decimal insertion is performed by the range policy.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from .glucose_real import ROOT, GlucoseReader, assemble_reading, iou, tensor_detections

REFINED_WEIGHTS = ROOT / "artifacts/glucose_refined/best.pt"
MAXIMUMS = {"mmol/L": 33.3, "mg/dL": 600.0}
RANGE_SOURCE = "https://www.accu-chek.com.ph/meter-systems/guide/support"
PIPELINE_REVISION = "2.1"


def bounds(items):
    return [min(d["xyxy"][0] for d in items), min(d["xyxy"][1] for d in items),
            max(d["xyxy"][2] for d in items), max(d["xyxy"][3] for d in items)]


def digit_rows(detections):
    """Separate nearby reading groups before choosing a primary line.

    A row is a spatial candidate, not a trained physical-device detection.
    """
    digits = [d for d in detections if d["class"] != "." and d["score"] >= .38]
    unique = []
    for d in sorted(digits, key=lambda item: -item["score"]):
        if not any(iou(d["xyxy"], p["xyxy"]) > .45 for p in unique):
            unique.append(d)
    groups = []
    remaining = set(range(len(unique)))
    while remaining:
        pending = [remaining.pop()]
        component = []
        while pending:
            index = pending.pop()
            a = unique[index]["xyxy"]
            component.append(unique[index])
            ah = a[3] - a[1]
            for j in list(remaining):
                b = unique[j]["xyxy"]
                bh = b[3] - b[1]
                gap = max(a[0], b[0]) - min(a[2], b[2])
                dy = abs((a[1]+a[3]-b[1]-b[3])/2)
                if .55 <= bh / max(ah, 1) <= 1.82 and dy <= .48 * max(ah, bh) and gap <= .85 * max(ah, bh):
                    remaining.remove(j)
                    pending.append(j)
        component.sort(key=lambda d: (d["xyxy"][0] + d["xyxy"][2]) / 2)
        if len(component) >= 2:
            groups.append(component)
    return groups


def multiple_readings(rows):
    """Ignore much smaller date/time rows; reject distinct main-sized readouts."""
    plausible = [r for r in rows if 2 <= len(r) <= 4 and np.mean([d["score"] for d in r]) >= .5]
    if len(plausible) < 2:
        return False
    heights = [float(np.median([d["xyxy"][3]-d["xyxy"][1] for d in r])) for r in plausible]
    eligible = [r for r, h in zip(plausible, heights) if h >= .5 * max(heights)]
    return any(iou(bounds(a), bounds(b)) < .05 for i, a in enumerate(eligible) for b in eligible[i+1:])


def assemble_local(row, detections):
    """Use an already-separated row; retain weak dots only for two-crop verification."""
    digits = "".join(d["class"] for d in row)
    points = [d for d in detections if d["class"] == "." and d["score"] >= .28]
    choices = []
    for i, (left_item, right_item) in enumerate(zip(row, row[1:])):
        left, right = left_item["xyxy"], right_item["xyxy"]
        h = min(left[3]-left[1], right[3]-right[1])
        for point in points:
            b = point["xyxy"]
            x, y = (b[0]+b[2])/2, (b[1]+b[3])/2
            if ((left[0]+left[2])/2 < x < (right[0]+right[2])/2
                    and min(left[1],right[1])+.62*h <= y <= max(left[3],right[3])+.15*h
                    and b[3]-b[1] < .4*h):
                choices.append((point["score"], i, point))
    selected = max(choices, default=None, key=lambda c: c[0])
    text = digits if selected is None else digits[:selected[1]+1] + "." + digits[selected[1]+1:]
    return {"reading": text, "digits": digits, "status": "candidate_needs_review",
            "primary_digit_boxes": row, "decimal_candidates": points, "all_digit_boxes": row+points}


def unit_range_check(result, unit=None, maximum=None):
    if unit not in {None, "mmol/L", "mg/dL"}:
        raise ValueError("unit must be mmol/L or mg/dL")
    result = dict(result)
    result.update(unit=unit, unit_source="user_confirmed" if unit else None)
    result["range_check"] = {"checked": False, "maximum": None, "profile": "common_meter_upper_limit",
                             "source": RANGE_SOURCE}
    if result.get("reading") is None:
        return result
    if unit is None:
        result["message"] = "Candidate reading detected; confirm the display unit before checking the measurement range."
        return result
    limit = MAXIMUMS[unit] if maximum is None else float(maximum)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("maximum must be finite and positive")
    result["range_check"].update(checked=True, maximum=limit)
    if float(result["reading"]) > limit:
        result.update(raw_reading=result["reading"], reading=None, status="out_of_range",
                      message=f"Candidate reading exceeds the configured upper limit of {limit:g} {unit}; check the unit, decimal point and device model. No decimal point has been inserted automatically.")
    else:
        result["message"] = "Candidate reading is within the configured range; verify it against the photograph."
    return result


def backmap(box, original_size, view_size, angle):
    """Undo PIL expanded rotation for overlay coordinates."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    points = []
    for x, y in [(box[0], box[1]), (box[0], box[3]), (box[2], box[1]), (box[2], box[3])]:
        dx, dy = x - view_size[0]/2, y - view_size[1]/2
        points.append((c*dx - s*dy + original_size[0]/2, s*dx + c*dy + original_size[1]/2))
    return [round(max(0, min(p[0] for p in points)), 2), round(max(0, min(p[1] for p in points)), 2),
            round(min(original_size[0], max(p[0] for p in points)), 2), round(min(original_size[1], max(p[1] for p in points)), 2)]


def recover_cross_view(pairs, full_views):
    """Recover only when separate orientations agree on the same physical region.

    Each pair has already passed exact agreement between two real-image crops.
    A full-image view must also support the digit string. Disagreement or separate
    regions cannot be resolved by a vote or by the numeric value's plausibility.
    """
    if len({p["angle"] for p in pairs}) < 2:
        return None
    if len({p["result"]["reading"] for p in pairs}) != 1:
        return None
    boxes = [bounds(p["result"]["primary_digit_boxes"]) for p in pairs]
    if any(iou(a, b) < .5 for i, a in enumerate(boxes) for b in boxes[i+1:]):
        return None
    digits = pairs[0]["result"]["digits"]
    if not any(v["digits"] == digits and all(iou(v["box"], b) >= .5 for b in boxes) for v in full_views):
        return None
    result = dict(max(pairs, key=lambda p: p["score"])["result"])
    result.update(reading_verification="cross_view_crop_consensus",
                  supporting_angles=sorted({p["angle"] for p in pairs}),
                  supporting_crop_count=2 * len({p["angle"] for p in pairs}))
    return result


class RobustGlucoseReader(GlucoseReader):
    def __init__(self, checkpoint: Path = REFINED_WEIGHTS, device=None):
        super().__init__(checkpoint, device)

    @torch.inference_mode()
    def detect(self, image):
        return tensor_detections(self.model([TF.to_tensor(image).to(self.device)])[0])

    def predict(self, image, unit=None, maximum=None):
        image = ImageOps.exif_transpose(image).convert("RGB")
        candidates, views = [], {}
        for angle in (0, -45, -30, -15, 15, 30, 45):
            view = image if not angle else image.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=(128,128,128))
            detections = self.detect(view)
            rows = digit_rows(detections)
            views[angle] = view
            if multiple_readings(rows):
                mapped = [{**d, "xyxy": backmap(d["xyxy"], image.size, view.size, angle)} for d in detections]
                return unit_range_check({"reading": None, "status": "multiple_devices", "message": "Please provide a single device.",
                    "reason": "multiple_reading_regions", "reading_region_count": len(rows),
                    "all_digit_boxes": mapped, "primary_digit_boxes": [], "decimal_candidates": [],
                    "digits": "", "pipeline_version": 2, "pipeline_revision": PIPELINE_REVISION}, unit, maximum)
            for row in rows:
                if not 2 <= len(row) <= 3:
                    continue
                score = float(np.mean([d["score"] for d in row])) + .025 * len(row) - abs(angle) * .0003
                candidates.append({"angle": angle, "row": row, "detections": detections, "score": score})
        if not candidates:
            return unit_range_check({"reading": None, "status": "no_reading", "message": "No clear reading found. Please provide a close-up photograph of a single device display.",
                "digits": "", "all_digit_boxes": [], "primary_digit_boxes": [], "decimal_candidates": [], "pipeline_version": 2,
                "pipeline_revision": PIPELINE_REVISION}, unit, maximum)
        supported, attempts, agreeing_pairs = [], [], []
        # Retain several orientations: the most confident rotated view may drop a leading 1.
        for chosen in sorted(candidates, key=lambda c: -c["score"])[:3]:
            angle, row = chosen["angle"], chosen["row"]
            view = views[angle]
            box = bounds(row)
            height = box[3] - box[1]
            crop_results = []
            expected_digits = "".join(d["class"] for d in row)
            for padding in (.45, .85):
                crop_box = (max(0, math.floor(box[0] - padding*height)), max(0, math.floor(box[1] - padding*height)),
                            min(view.width, math.ceil(box[2] + padding*height)), min(view.height, math.ceil(box[3] + padding*height)))
                crop = view.crop(crop_box)
                detections = self.detect(crop)
                groups = [r for r in digit_rows(detections) if 2 <= len(r) <= 3]
                if not groups:
                    continue
                expected_y = (box[1]+box[3])/2 - crop_box[1]
                group = min(groups, key=lambda r: abs((bounds(r)[1]+bounds(r)[3])/2 - expected_y))
                result = assemble_local(group, detections)
                for field in ("primary_digit_boxes", "decimal_candidates", "all_digit_boxes"):
                    result[field] = [{**d, "xyxy": backmap([d["xyxy"][0]+crop_box[0], d["xyxy"][1]+crop_box[1],
                        d["xyxy"][2]+crop_box[0], d["xyxy"][3]+crop_box[1]], image.size, view.size, angle)} for d in result[field]]
                crop_results.append(result)
            readings = [r["reading"] for r in crop_results]
            attempts.append({"angle": angle, "full_digits": expected_digits, "crop_readings": readings})
            if len(readings) == 2 and readings[0] == readings[1]:
                result = crop_results[0]
                result.update(rotation_degrees=angle, crop_readings=readings)
                agreeing_pairs.append({"angle": angle, "score": chosen["score"], "result": result})
                if result["digits"] == expected_digits:
                    supported.append((chosen["score"], result))
        distinct_digits = {r["digits"] for _, r in supported}
        dotted = [(score, r) for score, r in supported if "." in r["reading"]]
        if len(distinct_digits) == 1 and len({r["reading"] for _, r in dotted}) <= 1:
            # Positive dot evidence in two crops outranks non-detection in another view.
            result = max(dotted or supported, key=lambda pair: pair[0])[1]
            result = {**result, "reading_verification": "same_view_crop_consensus"}
        else:
            # Only supplement missing same-view support; never override conflicting
            # supported readings or the earlier multiple-reading rejection.
            full_views = [{"digits": "".join(d["class"] for d in c["row"]),
                           "box": backmap(bounds(c["row"]), image.size, views[c["angle"]].size, c["angle"])}
                          for c in candidates]
            result = recover_cross_view(agreeing_pairs, full_views) if not supported else None
            if result is None:
                result = assemble_reading([], image.size)
                result.update(status="uncertain_reading", message="Rotated or enlarged views disagree. Please provide a clearer photograph of a single device.")
        result.update(pipeline_version=2, pipeline_revision=PIPELINE_REVISION, view_checks=attempts,
                      decimal_policy="detected_dot_and_two_crop_agreement; never inserted from value limits")
        return unit_range_check(result, unit, maximum)
