"""Experimental crop preprocessing with the original multiview reading policy."""
from dataclasses import dataclass
import math

from PIL import ImageOps
import torch

from experiments.phase4c4.pipeline import (Hierarchy, Reader, choose_region, integer_crop,
                                            move_reader_result, remap_predictions, timer)
from segment_ocr.glucose_real import iou
from segment_ocr.glucose_robust import RobustGlucoseReader


@dataclass(frozen=True)
class CropPolicy:
    padding: float = .33
    minimum: int = 640
    maximum: int = 960
    legacy_padding: bool = True

    def box(self, xyxy, size):
        if self.legacy_padding:
            return integer_crop(xyxy, size, self.padding)
        x, y, r, b = xyxy
        px = (r - x) * self.padding
        py = (b - y) * self.padding
        return max(0, math.floor(x-px)), max(0, math.floor(y-py)), min(size[0], math.ceil(r+px)), min(size[1], math.ceil(b+py))

    def configure(self, model):
        model.transform.min_size = (self.minimum,)
        model.transform.max_size = self.maximum


class ObservedReader(Reader):
    """Measure native output and sizes from the forwards already used by the reader."""
    def __init__(self, weights, policy, device="cuda"):
        super().__init__(weights, device=device, policy=policy)
        self.observe()

    def observe(self):
        self.reset()
        self.model.transform.register_forward_hook(self._shape)

    def reset(self):
        self.passes = []
        self.raw = None

    def _shape(self, module, args, output):
        image_list, _ = output
        h, w = image_list.image_sizes[0]
        self.passes.append(dict(width=w, height=h, padded_width=image_list.tensors.shape[-1],
                                padded_height=image_list.tensors.shape[-2]))

    def detect(self, image):
        # The baseline path stays live; this observer sees native class-aware NMS before extra filtering.
        from experiments.phase4c4.pipeline import suppress
        raw = RobustGlucoseReader.detect(self, image)
        picked = suppress(raw, self.policy)
        if self.capture and self.native is None:
            self.raw = raw
            self.native = picked
        return picked


def stage_inputs(image, screen, region, policy, synchronise=False):
    device = screen.device
    tick = lambda: timer(device) if synchronise else 0.
    start = tick()
    screens = screen.detect(image)
    lcd = choose_region(screens, screen.threshold)
    screened = tick()
    state = dict(screen=lcd, screens=screens, regions=[], region=None, screen_crop=None, reading_crop=None,
                 screen_ms=(screened-start)*1000, region_ms=0., digits_ms=0.)
    if lcd is None:
        return None, state, "screen_not_found"
    if any(p is not lcd and p["score"] >= max(.5, screen.threshold) and iou(p["xyxy"], lcd["xyxy"]) < .15 for p in screens):
        return None, state, "multiple_screens"
    s = integer_crop(lcd["xyxy"], image.size)
    patch = image.crop(s)
    regions = region.detect(patch)
    read = choose_region(regions, region.threshold)
    mapped = remap_predictions(regions, s[:2])
    state.update(screen_crop=s, regions=mapped, region=remap_predictions([read], s[:2])[0] if read else None)
    if read is None:
        state["region_ms"] = (tick()-screened)*1000
        return None, state, "reading_region_not_found"
    lx, ly, rx, ry = policy.box(read["xyxy"], patch.size)
    if min(rx-lx, ry-ly) <= 1:
        state["region_ms"] = (tick()-screened)*1000
        return None, state, "reading_crop_empty"
    state["reading_crop"] = [s[0]+lx, s[1]+ly, s[0]+rx, s[1]+ry]
    state["region_ms"] = (tick()-screened)*1000
    return patch.crop((lx, ly, rx, ry)), state, None


class CropHierarchy(Hierarchy):
    """Keep screen and reading processing frozen and parameterise only the final crop."""
    def __init__(self, screen, region, reader, policy):
        super().__init__(screen, region, reader, screen.threshold, region.threshold)
        self.policy = policy

    def run(self, image, unit):
        start = timer(self.reader.device)
        image = ImageOps.exif_transpose(image).convert("RGB")
        patch, state, reason = stage_inputs(image, self.screen, self.region, self.policy, synchronise=True)
        if reason:
            return self.reject(reason, state, start)
        tick = timer(self.reader.device)
        result, native = self.reader.run(patch, unit)
        end = timer(self.reader.device)
        offset = state["reading_crop"][:2]
        state.update(digits_ms=(end-tick)*1000, total_ms=(end-start)*1000)
        result = move_reader_result(result, offset)
        reason = None if result.get("reading") is not None else result.get("reason") or result["status"]
        return dict(**result, stage=state, digit_predictions=remap_predictions(native, offset), rejection_reason=reason)
