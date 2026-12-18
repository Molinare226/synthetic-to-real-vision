import unittest
from unittest.mock import patch

from PIL import Image
from segment_ocr.glucose_robust import RobustGlucoseReader, backmap, digit_rows, multiple_readings, recover_cross_view, unit_range_check
from segment_ocr.glucose_refine_train import rotate_boxes


def digit(x, y, char="6", h=50):
    return {"class": char, "score": .9, "xyxy": [x, y, x+25, y+h]}


class GlucosePolicyTest(unittest.TestCase):
    def test_122_mg_is_valid_and_never_rescaled(self):
        result = unit_range_check({"reading": "122"}, "mg/dL")
        self.assertEqual(result["reading"], "122")
        self.assertTrue(result["range_check"]["checked"])

    def test_out_of_range_rejects_instead_of_inserting_decimal(self):
        result = unit_range_check({"reading": "122"}, "mmol/L")
        self.assertIsNone(result["reading"])
        self.assertEqual(result["raw_reading"], "122")
        self.assertEqual(result["status"], "out_of_range")

    def test_unknown_unit_does_not_apply_mmol_limit(self):
        result = unit_range_check({"reading": "122"})
        self.assertEqual(result["reading"], "122")
        self.assertFalse(result["range_check"]["checked"])

    def test_limit_boundaries(self):
        for unit, maximum in (("mmol/L", "33.3"), ("mg/dL", "600")):
            self.assertEqual(unit_range_check({"reading": maximum}, unit)["reading"], maximum)
        self.assertIsNone(unit_range_check({"reading": "601"}, "mg/dL")["reading"])

    def test_two_equal_values_on_distinct_devices_are_still_multiple(self):
        rows = digit_rows([digit(10,10), digit(40,10), digit(200,10), digit(230,10)])
        self.assertTrue(multiple_readings(rows))

    def test_small_timestamp_does_not_count_as_second_device(self):
        rows = digit_rows([digit(10,10), digit(40,10), digit(10,100,h=10), digit(22,100,h=10)])
        self.assertFalse(multiple_readings(rows))

    def test_overlap_and_one_row_are_not_multiple(self):
        rows = digit_rows([digit(10,10), digit(11,11), digit(40,10)])
        self.assertFalse(multiple_readings(rows))

    def test_rejection_reason_survives_range_check(self):
        result = unit_range_check({"reading": None, "status": "multiple_devices", "message": "Please provide a single device."}, "mmol/L")
        self.assertEqual(result["message"], "Please provide a single device.")

    def test_zero_rotation_overlay_coordinates(self):
        self.assertEqual(backmap([10,20,40,80], (100,100), (100,100), 0), [10,20,40,80])

    def test_training_rotation_matches_box_coordinates(self):
        image, boxes = rotate_boxes(Image.new("RGB", (100,80)), [[10,20,30,40]], 90)
        self.assertEqual(image.size, (80,100))
        for actual, expected in zip(boxes[0], [20,70,40,90]):
            self.assertAlmostEqual(actual, expected)


class CrossViewRecoveryTest(unittest.TestCase):
    def pair(self, angle, reading="7.0", left=10):
        digits = reading.replace(".", "")
        return {"angle": angle, "score": .8, "result": {"reading": reading, "digits": digits,
            "primary_digit_boxes": [digit(left,10,digits[0]), digit(left+30,10,digits[1])]}}

    def full_views(self, digits="70"):
        return [{"digits": digits, "box": [10,10,65,60]}]

    def test_two_orientations_plus_full_digit_evidence_recover_decimal(self):
        result = recover_cross_view([self.pair(15), self.pair(30)], self.full_views())
        self.assertEqual(result["reading"], "7.0")
        self.assertEqual(result["supporting_crop_count"], 4)

    def test_duplicate_angle_is_not_independent_orientation_support(self):
        self.assertIsNone(recover_cross_view([self.pair(15), self.pair(15)], self.full_views()))

    def test_conflicting_decimal_evidence_stays_rejected(self):
        self.assertIsNone(recover_cross_view([self.pair(15), self.pair(30,"70")], self.full_views()))

    def test_same_value_on_different_regions_cannot_be_combined(self):
        self.assertIsNone(recover_cross_view([self.pair(15), self.pair(30,left=200)], self.full_views()))

    def test_crops_alone_cannot_override_all_full_digit_views(self):
        self.assertIsNone(recover_cross_view([self.pair(15), self.pair(30)], self.full_views("77")))

    def test_matching_full_digits_from_different_region_are_not_support(self):
        self.assertIsNone(recover_cross_view([self.pair(15), self.pair(30)], [{"digits":"70", "box":[200,10,255,60]}]))

    def test_multiple_devices_exit_before_cross_view_recovery(self):
        reader = RobustGlucoseReader.__new__(RobustGlucoseReader)
        detections = [digit(10,10), digit(40,10), digit(200,10), digit(230,10)]
        with patch.object(reader, "detect", return_value=detections), patch(
                "segment_ocr.glucose_robust.recover_cross_view", side_effect=AssertionError("Must not run")):
            result = reader.predict(Image.new("RGB", (300,150)), unit="mmol/L")
        self.assertIsNone(result["reading"])
        self.assertEqual(result["status"], "multiple_devices")
        self.assertEqual(result["message"], "Please provide a single device.")


if __name__ == "__main__":
    unittest.main()
