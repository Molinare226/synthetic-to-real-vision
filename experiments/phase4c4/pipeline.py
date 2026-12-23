"""Isolated hierarchy and duplicate filtering. Production reader source remains untouched."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time

from PIL import ImageOps
import torch
from torchvision.transforms.functional import to_tensor

from segment_ocr.glucose_real import iou
from segment_ocr.glucose_robust import RobustGlucoseReader


@dataclass(frozen=True)
class Filter:
    iou_threshold: float | None = None
    confidence: float = .28
    digit_aware: bool = False


def suppress(predictions, policy):
    eligible=[p for p in predictions if p["score"]>=policy.confidence]
    if policy.iou_threshold is None:
        return eligible
    keep=[]
    digits=[p for p in eligible if p["class"]!="."]
    for pred in sorted(digits,key=lambda p:-p["score"]):
        candidate=pred["xyxy"]
        if not any(duplicate(candidate,p["xyxy"],policy) for p in keep):
            keep.append(pred)
    # The decimal class retains native detection filtering. It does not compete with digit strokes.
    return sorted(keep+[p for p in eligible if p["class"]=="."],key=lambda p:-p["score"])


def duplicate(a,b,policy):
    if iou(a,b)<=policy.iou_threshold:
        return False
    if not policy.digit_aware:
        return True
    aw,ah,bw,bh=a[2]-a[0],a[3]-a[1],b[2]-b[0],b[3]-b[1]
    dx=abs((a[0]+a[2]-b[0]-b[2])/2)
    dy=abs((a[1]+a[3]-b[1]-b[3])/2)
    return dx<=.42*max(aw,bw) and dy<=.36*max(ah,bh) and min(ah,bh)>=.62*max(ah,bh)


def key(image):
    return image.size,hashlib.blake2b(image.tobytes(),digest_size=16).digest()


class Reader(RobustGlucoseReader):
    def __init__(self,weights,device="cuda",policy=Filter(),memo=None):
        super().__init__(weights,device)
        self.policy=policy
        self.memo=memo
        self.capture=False
        self.native=None
        self.remove_at=None

    def detect(self,image):
        if self.memo is None:
            raw=super().detect(image)
        else:
            k=key(image)
            if k not in self.memo:
                self.memo[k]=super().detect(image)
            raw=self.memo[k]
        picked=suppress(raw,self.policy)
        if self.capture and self.native is None:
            if self.remove_at is not None:
                picked=[p for i,p in enumerate(picked) if i!=self.remove_at]
            self.native=picked
        return picked

    def run(self,image,unit):
        self.capture=True
        self.native=None
        try:
            result=self.predict(image,unit=unit)
            return result,self.native or []
        finally:
            self.capture=False


def integer_crop(box,size,padding=0):
    x,y,r,b=box
    expand=(b-y)*padding
    return max(0,math.floor(x-expand)),max(0,math.floor(y-expand)),min(size[0],math.ceil(r+expand)),min(size[1],math.ceil(b+expand))


def translated(box,offset):
    return [float(value)+offset[i%2] for i,value in enumerate(box)]


def remap_predictions(boxes,offset):
    return [{**p,"xyxy":translated(p["xyxy"],offset)} for p in boxes]


def move_reader_result(result,offset):
    return {**result,**{k:remap_predictions(result.get(k) or [],offset) for k in
                ("primary_digit_boxes","decimal_candidates","all_digit_boxes")}}


READ_PAD=.33


def infer_region(reader,image,unit,screen_box=None,read_box=None):
    screen=(0,0,*image.size) if screen_box is None else integer_crop(screen_box,image.size)
    patch=image.crop(screen) if screen_box is not None else image
    crop=(0,0,*patch.size) if read_box is None else integer_crop(read_box,patch.size,READ_PAD)
    if min(crop[2]-crop[0],crop[3]-crop[1])<=1:
        raise ValueError("Empty reading-region crop")
    reading_patch=patch.crop(crop) if read_box is not None else patch
    offset=(screen[0]+crop[0],screen[1]+crop[1])
    result,native=reader.run(reading_patch,unit)
    return move_reader_result(result,offset),remap_predictions(native,offset),[offset[0],offset[1],offset[0]+reading_patch.width,offset[1]+reading_patch.height]


def timer(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def choose_region(predictions,threshold):
    for p in predictions:
        if p["score"]>=threshold and min(p["xyxy"][2]-p["xyxy"][0],p["xyxy"][3]-p["xyxy"][1])>2:
            return p
    return None


class Hierarchy:
    def __init__(self,screen,region,reader,screen_threshold,region_threshold):
        self.screen=screen
        self.region=region
        self.reader=reader
        self.screen_threshold=screen_threshold
        self.region_threshold=region_threshold

    def run(self,image,unit):
        im=ImageOps.exif_transpose(image).convert("RGB")
        device=self.reader.device
        start=timer(device)
        screens=self.screen.detect(im)
        screen=choose_region(screens,self.screen_threshold)
        after_screen=timer(device)
        state=dict(screen=screen,screens=screens,regions=[],region=None,reading_crop=None,
                   screen_ms=(after_screen-start)*1000,region_ms=0.,digits_ms=0.)
        if screen is None:
            return self.reject("screen_not_found",state,start)
        # Do not select between distinct high-confidence LCDs on a multi-meter input.
        if any(p is not screen and p["score"]>=max(.5,self.screen_threshold) and iou(p["xyxy"],screen["xyxy"])<.15 for p in screens):
            return self.reject("multiple_screens",state,start)
        crop=integer_crop(screen["xyxy"],im.size)
        screen_patch=im.crop(crop)
        regions=self.region.detect(screen_patch)
        region=choose_region(regions,self.region_threshold)
        after_region=timer(device)
        state.update(regions=remap_predictions(regions,crop[:2]),
                     region={**region,"xyxy":translated(region["xyxy"],crop[:2])} if region else None,
                     region_ms=(after_region-after_screen)*1000)
        if region is None:
            return self.reject("reading_region_not_found",state,start)
        result,native,reading_crop=infer_region(self.reader,im,unit,screen["xyxy"],region["xyxy"])
        finished=timer(device)
        state.update(reading_crop=reading_crop,digits_ms=(finished-after_region)*1000,total_ms=(finished-start)*1000)
        reason=None if result.get("reading") else result.get("reason") or result["status"]
        return dict(**result,stage=state,digit_predictions=native,rejection_reason=reason)

    def reject(self,status,state,start):
        state["total_ms"]=(timer(self.reader.device)-start)*1000
        return dict(reading=None,status=status,rejection_reason=status,stage=state,
                    digit_predictions=[],primary_digit_boxes=[],all_digit_boxes=[])
