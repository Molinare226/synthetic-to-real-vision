"""Evaluate a frozen PaddleOCR 2.6 recognition model on labelled crops.

Run validation during model selection. Reserve test until configuration and
checkpoint are fixed. This script does not perform screen localization.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def edit_distance(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        next_row = [i]
        for j, b in enumerate(right, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = next_row
    return row[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--char-dict", type=Path, default=ROOT / "integrations/paddleocr_2_6/digits_dot.txt")
    parser.add_argument("--algorithm", default="CRNN")
    parser.add_argument("--image-shape", default="3,32,384")
    parser.add_argument("--use-space-char", action="store_true")
    args = parser.parse_args()
    source = ROOT / "third_party/PaddleOCR-release-2.6"
    sys.path.insert(0, str(source))
    from tools.infer.utility import init_args
    from tools.infer.predict_rec import TextRecognizer

    options = init_args().parse_args([])
    options.use_gpu = False
    options.rec_model_dir = str(args.model_dir)
    options.rec_char_dict_path = str(args.char_dict)
    options.rec_algorithm = args.algorithm
    options.rec_image_shape = args.image_shape
    options.rec_batch_num = 16
    options.use_space_char = args.use_space_char
    recognizer = TextRecognizer(options)
    samples, images = [], []
    for line in args.labels.read_text(encoding="utf-8").splitlines():
        relative, truth = line.split("\t", 1)
        image = cv2.imread(str(args.data_dir / relative))
        if image is None:
            raise ValueError(f"Cannot read {relative}")
        samples.append({"path": relative, "truth": truth})
        images.append(image)
    predictions, _ = recognizer(images)
    for sample, (reading, score) in zip(samples, predictions):
        sample["prediction"] = reading
        sample["confidence"] = float(score)
        sample["edit_distance"] = edit_distance(sample["truth"], reading)
        sample["exact"] = sample["truth"] == reading
    summary = {
        "n": len(samples),
        "exact_correct": sum(item["exact"] for item in samples),
        "exact_accuracy": sum(item["exact"] for item in samples) / len(samples),
        "cer": sum(item["edit_distance"] for item in samples)
        / sum(len(item["truth"]) for item in samples),
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}))


if __name__ == "__main__":
    main()
