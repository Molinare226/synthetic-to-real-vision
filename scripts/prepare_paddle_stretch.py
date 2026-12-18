"""Make a separate fixed-width PaddleOCR experiment from train/val only.

The first Paddle run kept aspect ratio, leaving most of a 384-pixel canvas
blank for these wide seven-segment displays. This matches the existing CNN
pilot's fixed-width resize while preserving the original experiment.
"""
from pathlib import Path
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/paddleocr_2_6"
TARGET = ROOT / "data/paddleocr_2_6_stretch"
CONFIG_DIR = ROOT / "integrations/paddleocr_2_6"


def main():
    counts = {}
    for split in ("train", "val"):
        lines = (SOURCE / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        (TARGET / split).mkdir(parents=True, exist_ok=True)
        for line in lines:
            relative, _reading = line.split("\t", 1)
            path = Path(relative)
            if path.parts[0] != split or len(path.parts) != 2:
                raise ValueError(f"Unexpected crop path: {relative}")
            with Image.open(SOURCE / path) as image:
                image.convert("RGB").resize((384, 32), Image.Resampling.BILINEAR).save(TARGET / path)
        (TARGET / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts[split] = len(lines)
    if counts != {"train": 107, "val": 19}:
        raise ValueError(counts)
    remote = CONFIG_DIR / "rec_meter_mv3_ctc_remote.yml"
    base = remote if remote.is_file() else CONFIG_DIR / "rec_meter_mv3_ctc.yml"
    config = yaml.safe_load(base.read_text(encoding="utf-8"))
    config["Global"]["save_model_dir"] = (ROOT / "output/paddleocr_2_6_stretch").relative_to(ROOT).as_posix()
    for key, split in (("Train", "train"), ("Eval", "val")):
        config[key]["dataset"]["data_dir"] = TARGET.relative_to(ROOT).as_posix()
        config[key]["dataset"]["label_file_list"] = [(TARGET / f"{split}.txt").relative_to(ROOT).as_posix()]
    output = CONFIG_DIR / "rec_meter_mv3_ctc_stretch.yml"
    output.write_text('# Derived from PaddleOCR release/2.6 configs/rec/rec_mv3_none_bilstm_ctc.yml.\n# Apache-2.0; see LICENSE-PaddleOCR. Modified by Xieyu Huang, 2026.\n# Changes: paths, dictionary, input size, optimiser and experiment schedule.\n'+yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print({"counts": counts, "data": str(TARGET), "config": str(output)})


if __name__ == "__main__":
    main()
