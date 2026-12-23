"""Test real crop bookkeeping and TorchVision's live detection transforms."""
import argparse
from pathlib import Path
import unittest

from PIL import Image
import torch
from torchvision.models.detection.transform import GeneralizedRCNNTransform

from experiments.phase4c4.annotations import contains, load, save
from experiments.phase4c4.pipeline import infer_region, integer_crop, translated
from experiments.phase4c5.pipeline import CropPolicy
from segment_ocr.glucose_real import iou
from segment_ocr.glucose_refine_train import rotate_boxes
from segment_ocr.glucose_robust import backmap


def roundtrip(photo_size, crop, box, min_size, max_size):
    """Use the same transform as RetinaNet, including its padded tensor and inverse."""
    origin = crop[:2]
    w,h = crop[2]-crop[0],crop[3]-crop[1]
    assert contains(crop, box) and contains((0,0,*photo_size),crop)
    transform=GeneralizedRCNNTransform(min_size,max_size,[.485,.456,.406],[.229,.224,.225])
    transform.eval()
    box_on_crop=translated(box,(-origin[0],-origin[1]))
    tensor=torch.zeros(3,h,w)
    target={"boxes":torch.tensor([box_on_crop],dtype=torch.float32)}
    batch,targets=transform([tensor],[target])
    resized=targets[0]["boxes"].clone()
    inverse=transform.postprocess([dict(boxes=resized.clone())],batch.image_sizes,[(h,w)])[0]["boxes"][0].tolist()
    recovered=translated(inverse,origin)
    rh,rw=batch.image_sizes[0]
    padded_h,padded_w=batch.tensors.shape[-2:]
    assert torch.count_nonzero(batch.tensors[..., rh:, :]) == 0
    assert torch.count_nonzero(batch.tensors[..., :, rw:]) == 0
    return dict(from_photo_size=photo_size,crop=crop,truth_box=box,scaled_box=resized[0].tolist(),
                recovered=recovered,resized_size=(rw,rh),padded_size=(padded_w,padded_h),
                width_scale=rw/w,height_scale=rh/h,max_error_px=max(abs(a-b) for a,b in zip(box,recovered)),
                iou=iou(box,recovered))


def tests():
    whole=(0,0,640,640)
    nested=integer_crop((17.3,22.2,216.1,143.7),(304,181),.33)
    shifted=tuple(int(x) for x in translated(nested,(126,204)))
    return {
        "identity":((640,640),whole,[42.,80.,139.,337.],640,960),
        "one_crop":((640,640),(10,42,310,405),[33.,61.,89.,222.],640,960),
        "nested":((640,640),shifted,[152.11,231.22,291.75,340.],640,960),
        "non_square":((702,441),(44,21,681,419),[54.3,32.92,150.2,170.64],384,576),
        "different_resolution":((640,640),whole,[42.,80.,139.,337.],256,384),
        "letterbox_right_bottom":((637,173),(0,0,637,173),[49.1,35.8,300.3,110.4],320,480),
        "boundary_touching":((702,441),(44,21,681,419),[44.,21.,681.,419.],480,720),
    }


class CoordinateTests(unittest.TestCase):
    def test_live_roundtrips(self):
        for name,args in tests().items():
            with self.subTest(name=name):
                info=roundtrip(*args)
                self.assertLess(info["max_error_px"], .001)
                self.assertGreater(info["iou"], .9999)

    def test_non_square_padding_applies_only_at_bottom_right(self):
        info=roundtrip(*tests()["letterbox_right_bottom"])
        w,h=info["resized_size"]
        pw,ph=info["padded_size"]
        self.assertEqual(info["scaled_box"][0],torch.tensor(info["truth_box"][0],dtype=torch.float32).mul(w/637).item())
        self.assertTrue(ph>h or pw>w)
        self.assertLessEqual(max(pw-w,ph-h),31)

    def test_nested_reader_offsets_against_live_original_path(self):
        class Stub:
            def run(self, image, unit):
                assert image.size==(50,50)
                det=dict(xyxy=[11.,15.,20.,31.],score=.8,**{"class":"1"})
                return {"reading":"1","primary_digit_boxes":[det]},[det]

        reading,det,crop=infer_region(Stub(),Image.new("RGB",(100,80)),"mg/dL",(20,10,80,70),(5,10,40,40))
        self.assertEqual(crop,[20,10,70,60])
        self.assertEqual(det[0]["xyxy"],[31.,25.,40.,41.])
        self.assertEqual(reading["primary_digit_boxes"],det)

    def test_fractional_padding_uses_own_axis_and_clips(self):
        self.assertEqual(CropPolicy(.20,384,576,False).box((2.5,3.,74.,33.),(83,50)),(0,0,83,39))

    def test_rotated_right_angle_recovers_envelope(self):
        box=[100.2,110.1,200.6,310.7]
        original=Image.new("RGB",(640,500))
        for angle in (90,180,-90):
            view, truth = rotate_boxes(original,[box],angle)
            self.assertEqual(backmap(truth[0],original.size,view.size,angle),box)

    def test_nonright_angle_backmap_contains_polygon_and_enlarges_box(self):
        box=[100.,110.,200.,310.]
        original=Image.new("RGB",(640,500))
        view, truth = rotate_boxes(original,[box],30)
        restored=backmap(truth[0],original.size,view.size,30)
        self.assertTrue(contains(restored,box))
        self.assertLess(iou(restored,box),.8)


def run(manifest, out, predictions=None):
    records=[r for r in load(manifest) if r["split"]=="val"]
    original_cases={k:roundtrip(*values) for k,values in tests().items()}
    real=[]
    for row in records:
        screen=integer_crop(row["screen_xyxy"],(row["width"],row["height"]))
        for o in row["objects"]:
            real.append(dict(id=row["id"],class_name=o["class"],**roundtrip(
                (row["width"],row["height"]),screen,o["xyxy"],640,960)))
    if predictions:
        one={entry["id"]:entry for entry in load(predictions)}
        for row in records:
            stage=one[row["id"]]["stage"]
            r=stage["reading_crop"]
            for box in row["objects"]:
                if not contains(r, box["xyxy"]):
                    raise ValueError("Predicted crop does not contain full digit")
                real.append(dict(id=row["id"],class_name=box["class"],source="predicted_nested_legacy",
                                 **roundtrip((row["width"],row["height"]),r,box["xyxy"],640,960)))
                real.append(dict(id=row["id"],class_name=box["class"],source="predicted_nested_selected",
                                 **roundtrip((row["width"],row["height"]),r,box["xyxy"],384,576)))
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(CoordinateTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    save(out,dict(automated_cases=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        targeted_examples=original_cases,verified_real_digits=real,
        worst_abs_error_px=max(x["max_error_px"] for x in [*real,*original_cases.values()]),
        minimum_iou=min(x["iou"] for x in [*real,*original_cases.values()])))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--predictions",type=Path)
    args=p.parse_args()
    torch.set_num_threads(3)
    run(args.manifest,args.output,args.predictions)
