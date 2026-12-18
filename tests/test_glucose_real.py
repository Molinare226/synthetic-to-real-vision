"""Guard the real-data label correction and reading assembly against regression."""
import unittest
from pathlib import Path

from segment_ocr.glucose_real import assemble_reading, records_for


class GlucoseRealDataTest(unittest.TestCase):
    def test_decimal_requires_a_detected_dot(self):
        detections = [
            {"xyxy": [100, 80, 150, 180], "class": "5", "score": .9},
            {"xyxy": [170, 80, 220, 180], "class": "7", "score": .9},
        ]
        self.assertEqual(assemble_reading(detections, (400, 300))["reading"], "57")
        detections.append({"xyxy": [155, 170, 163, 178], "class": ".", "score": .9})
        self.assertEqual(assemble_reading(detections, (400, 300))["reading"], "5.7")

    def test_empty_and_single_digit_do_not_make_a_reading(self):
        for detections in ([], [{"xyxy": [100, 80, 150, 180], "class": "5", "score": .9}]):
            self.assertIsNone(assemble_reading(detections, (400, 300))["reading"])

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'data/glucose_real/manifest.json').is_file(), 'Prepare GlucometerOCR data to run annotation checks')
    def test_visually_checked_labels_assemble_to_displayed_reading(self):
        expected = {"mmol_102_jpg": "6.3", "mmol_115_jpg": "5.2",
                    "mg_1004_jpg": "94", "mg_1016_jpg": "104"}
        records = {record["source_stem"]: record for record in records_for("val")}
        for stem, reading in expected.items():
            with self.subTest(stem=stem):
                record = records[stem]
                detections = [{"xyxy": obj["xyxy"], "class": obj["class"], "score": 1.}
                              for obj in record["objects"]]
                result = assemble_reading(detections, (record["width"], record["height"]))
                self.assertEqual(result["reading"], reading)

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'data/glucose_real/manifest.json').is_file(), 'Prepare GlucometerOCR data to run split checks')
    def test_original_photo_groups_do_not_cross_splits(self):
        seen = {}
        for split in ("train", "val", "test"):
            for record in records_for(split):
                prior = seen.setdefault(record["source_stem"], split)
                self.assertEqual(prior, split)


if __name__ == "__main__":
    unittest.main()
