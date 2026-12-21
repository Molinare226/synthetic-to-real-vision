# Instrument Display OCR

A deep learning project for recognising numerical readings from real-world instrument display images, with an initial focus on glucose meters and electricity meters.

The project investigates different model architectures, image localisation strategies, recognition pipelines and reliability mechanisms using publicly available real-world datasets.

All inference is performed locally without relying on cloud-based OCR services.

**Experimental Research Prototype · v0.1.0 · Author: Xieyu Huang**

[Experimental reports](reports/README.md) · [References](REFERENCES.md) · [Changelog](CHANGELOG.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Current Status

**Latest pipeline revision: v2.1 — 17 December 2026**

| Component | Architecture | Status |
|---|---|---|
| Glucose meter recognition | RetinaNet | Implemented, v2.1 |
| Electricity meter localisation | SSDLite / MobileNetV3-Large | Implemented |
| CNN-based recognition | ResNet-18 + BiLSTM + CTC | Baseline completed |
| Transformer-based recognition | DeiT-Tiny + BiLSTM + CTC | Baseline completed |
| PaddleOCR integration | PaddleOCR 2.6 | Evaluated as an alternative |
| Local inference API | Glucose meter recognition service | Tested |
| Cross-device generalisation | Independent device-level evaluation | Future work |

## Project Objectives

- Recognise numerical readings directly from real-world instrument images.
- Preserve decimal points and leading zeros without introducing unsupported corrections.
- Compare CNN-based and Transformer-based recognition architectures.
- Investigate recognition failures under different image conditions.
- Reduce unreliable predictions through visual verification and rejection mechanisms.
- Establish a reproducible experimental pipeline for future research.

## 1. Glucose Meter Recognition

### Architecture

The glucose meter pipeline uses RetinaNet to detect individual digits and decimal points directly from real-world photographs.

The model incorporates focal loss, Group Normalisation and dropout.

The refined pipeline additionally introduces:

- Reading-region localisation and rotation refinement.
- Verification using two enlarged crop variants.
- Visual evidence for decimal point recognition.
- Cross-orientation image verification.
- Rejection when multiple primary reading regions or contradictory readings are detected; this does not guarantee detection of every physical device.
- Unit-dependent upper-bound validation.

The system does not insert decimal points based solely on numerical range constraints.

For example, a reading of `122 mg/dL` must not be automatically converted into `1.22`.

### Experimental Results

The initial glucose meter model was trained and evaluated on 17 December 2026.

| Metric | Result |
|---|---|
| Training hardware | NVIDIA RTX 4090 |
| Training duration | Approximately 6 min 47 sec |
| Frozen test set | 156 images |
| Correct full readings | 137 |
| Exact-match accuracy | 87.8% |

The initial pipeline successfully recognised readings of `5.7`, `5.8` and `7.0` from three clear evaluation photographs. A blurred image and an electricity meter negative example returned no reading.

The latest v2.1 revision restores recognition of an orange-backlit `7.0` reading through cross-orientation visual evidence while preserving multi-device rejection.

The reported 87.8% accuracy belongs to the initial glucose meter model and should not be interpreted as a verified performance metric for v2.1.

| Version and evaluation scope | Exact readings / all images | Rejected | Accepted incorrectly |
| --- | --- | --- | --- |
| v1 frozen test | 137/156 (87.8%) | See original error analysis | See original error analysis |
| v2 regression on the previously inspected test set | 146/156 (93.6%) | 8 | 2 |
| v2.1 targeted regression | One correct recovery among 10 previous rejection cases; no new incorrect acceptance | Four multi-device variants still rejected | No full benchmark rerun |

v2 validation agreement was 297/314 (94.6%). Reusing an inspected test set provides regression evidence, not a fresh generalisation estimate. Full strings are reconstructed from digit boxes and contain annotation errors. See [v1](reports/glucose_step1_update.md), [v2](reports/glucose_v2_update.md) and [v2.1](reports/glucose_v21_update.md).

```mermaid
flowchart LR
    A[Photograph] --> B[Rotated full-image RetinaNet detections]
    B --> C{Multiple primary reading regions?}
    C -->|Yes| D[Reject: provide a single device]
    C -->|No| E[Enlarged crops and visual decimal verification]
    E --> F{Consistent spatial and text evidence?}
    F -->|No| G[Reject ambiguous reading]
    F -->|Yes| H[Optional upper-limit check with user-confirmed unit]
    H --> I[Candidate reading or range rejection]
```

The diagram describes implemented control flow, not measured performance. No unit is inferred from a filename or a numerical value.

### Dataset

The glucose meter model uses the publicly available GlucometerOCR v3 dataset from Roboflow Universe.

A class-name mapping inconsistency was identified in the exported dataset. The correction and corresponding data audit are documented in the experimental reports.

## 2. Electricity Meter Recognition

### Recognition Pipeline

```text
Input Image
     |
     v
SSDLite Reading Localisation
     |
     v
Original-Resolution Crop
     |
     v
Image Resize (64 x 384)
     |
     +-----------------------+
     |                       |
     v                       v
ResNet-18                DeiT-Tiny
     |                       |
     +-----------------------+
                 |
                 v
         Feature Projection
                 |
                 v
               BiLSTM
                 |
                 v
            CTC Decoding
                 |
                 v
          Predicted Reading
```

### Model Comparison

| Component | CNN Baseline | Transformer Baseline |
|---|---|---|
| Backbone | ResNet-18 | DeiT-Tiny/16 |
| Pretraining | ImageNet-1K | ImageNet-1K |
| Input resolution | 64 × 384 | 64 × 384 |
| Sequence length | 24 | 24 |
| Feature projection | 256 dimensions | 256 dimensions |
| Recognition head | BiLSTM + CTC | BiLSTM + CTC |
| Training updates | 2,000 | 2,000 |
| Batch size | 16 | 16 |

Both recognition models share the same localisation pipeline, recognition head, training split, augmentation settings and random seed.

This experimental design provides an initial comparison between convolutional and Transformer-based feature extraction under consistent training conditions.

### Dataset

The electricity meter experiments use the YUVA EB v1 dataset, distributed under the CC0-1.0 licence.

| Dataset Statistic | Count |
|---|---:|
| Original photographs | 169 |
| Annotated photographs | 168 |
| Original digit bounding boxes | 977 |
| Retained photographs | 153 |
| Training samples | 107 |
| Validation samples | 19 |
| Test samples | 27 |
| Acquisition/reading proxy groups | 102 |

Additional reading transcriptions were created to preserve decimal points and leading zeros.

Duplicate images, ambiguous readings and related views were considered during dataset preparation to reduce potential data leakage.

However, reliable physical device identifiers are unavailable. Therefore, the current evaluation cannot establish strict device-level generalisation.

### Recorded electricity meter results

Single seed 20261215, 27 held-out images, fixed split and shared frozen localiser:

| Recogniser | Annotated-crop exact match | End-to-end exact match | End-to-end CER | Training wall time | Warm median latency |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 CNN | 15/27 (55.6%) | **13/27 (48.1%)** | 10.9% | 25.83 minutes | 118.9 ms |
| DeiT-Tiny/16 | 0/27 (0.0%) | **0/27 (0.0%)** | 53.0% | 36.80 minutes | 121.3 ms |

The localiser achieved top-1 recall at IoU ≥ 0.5 of 27/27, with mean IoU 0.895. This is not COCO mAP. Training/timing used an RTX 2000 Ada laptop GPU. Differences in backbone/pretraining remain confounders despite shared training settings. This particular small-data ViT recipe failed; the result does not show that ViTs are generally unsuitable for OCR.

### Recorded qualitative failures

![First six electricity meter failure cases, YUVA EB v1, CC0-1.0](reports/failure_examples.jpg)

These are recorded predictions, including failures rather than selected successes. The figure derives from YUVA EB v1 by KARTHICK K and Kavaskar S, published under CC0-1.0; annotations and layout were added by this project. Errors include leading zeros, repeated digits, decimal points and tilt. The [full pilot report](reports/pilot_report.md) explains selection, costs and limitations; [all predictions](reports/all_holdout_predictions.md) preserve the complete set. Glucose and external web photographs are not republished because upstream image rights are not independently verified.

### PaddleOCR Integration

PaddleOCR 2.6 was evaluated as an alternative text-region localisation method.

On the 19-image validation set, its localisation performance did not exceed that of the existing project-specific detector.

The default electricity meter pipeline therefore continues to use the fine-tuned SSDLite detector.

## 3. Evaluation Methodology

The project evaluates recognition performance using:

- Exact-match reading accuracy.
- Character Error Rate (CER).
- Recognition accuracy using annotated bounding boxes.
- End-to-end recognition accuracy using automatically detected regions.
- Qualitative failure analysis.
- Rejection behaviour on ambiguous or unsupported inputs.

A prediction is considered correct only when every character matches the reference reading.

Missed detections are counted as recognition failures.

## 4. Quick Start

### Environment setup

Use Python **3.11 or newer**; Python 3.12 was used for the recorded experiments. Clone and install from the repository root in an independent virtual environment:

```bash
git clone https://github.com/Molinare226/instrument-display-ocr.git
cd instrument-display-ocr
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on POSIX systems. Then:

```bash
python -m pip install --upgrade pip
# CPU example using the historical remote training library versions:
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m unittest discover -s tests -v
```

For NVIDIA GPUs, choose the appropriate matched torch/torchvision build from the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). Do not mix the separate Paddle environment into this environment. Dataset-dependent tests explicitly skip when local manifests are absent; policy, decoding and geometry tests still run.

Use the editable source checkout and run commands from its root: existing scripts resolve datasets and checkpoints relative to the project source. A standalone wheel is not a self-contained model distribution. The historical local dependency snapshot is `requirements-lock-local.txt`; remote run snapshots are in [training records](reports/training/README.md).

**Datasets and trained checkpoints are not included.** The public release provides source, configurations and recorded results, not an instantly usable pretrained service. Prepare data and train as below, or restore your own verified project checkpoints at the listed paths. Upstream ImageNet/COCO weights alone cannot recognise instrument readings.

### Data preparation and training

Electricity meter baseline, on a fresh checkout:

```bash
python scripts/download_yuva.py
python scripts/prepare_data.py
python scripts/audit_data.py
python scripts/download_weights.py
python -m segment_ocr.train --model detector --steps 600 --batch-size 8
python -m segment_ocr.train --model cnn --steps 2000 --batch-size 16
python -m segment_ocr.train --model vit --steps 2000 --batch-size 16
python -m segment_ocr.evaluate
```

The data downloader verifies publisher hashes; weight download verification checks published filename hash prefixes and records full digests. Sources and historical full checksums are in [REFERENCES.md](REFERENCES.md). The saved electricity manifest is [archived here](reports/training/electricity_manifest.json); regenerate the local copy under `data/processed/`. Checkpoints are expected at `artifacts/detector/best.pt`, `artifacts/cnn/best.pt` and `artifacts/vit/best.pt`.

Acquire [GlucometerOCR v3](https://universe.roboflow.com/ta2-miykr/glucometerocr/dataset/3) yourself as a COCO export, subject to its terms; do not commit credentials or the archive. Then:

```bash
python scripts/prepare_glucose_real.py --zip /path/to/GlucometerOCR.v3i.coco.zip
python -m segment_ocr.glucose_train --epochs 5 --batch-size 4 --device cuda
python -m segment_ocr.glucose_evaluate --split val
python -m segment_ocr.glucose_evaluate --split test
python -m segment_ocr.glucose_refine_train --epochs 4 --device cuda
python scripts/evaluate_glucose_v2.py --help
```

The importer preserves raw classes, explicitly corrects shifted category names and excludes one malformed original-image group. The exact source archive hash is recorded in the references. v1 writes `artifacts/glucose_real/best.pt`; refinement writes `artifacts/glucose_refined/best.pt`. The API defaults to the refined weights. CPU inference is supported; the above training recipes used one GPU. Check free GPUs with `nvidia-smi` and set `CUDA_VISIBLE_DEVICES` on shared servers.

These commands reproduce training intentionally; none was run during release preparation. Existing training/evaluation scripts protect various outputs against overwriting. Historical reports already shipped in this repository should be retained: use a separate experimental checkout or an explicit new `--output` where supported rather than replacing published records. Run `--help` on argument-driven commands for available options. The original evaluation module refuses to replace its existing hold-out report.

### Model selection and error analysis

Electricity models use AdamW, validation exact match then CER, fixed 2,000-update budgets and one seed. Glucose v1 uses validation digit-box F1; refinement uses the mean of overall and decimal-only box F1. Test scores do not select checkpoints. Recorded configurations and histories are in [reports/training](reports/training/README.md).

The glucose v1 test errors were six missing readings, eight decimal-only mismatches and five digit-string mismatches. Small digits, tilt, reflections and imperfect reference-box ordering remain issues. v2.1 uses correlated multi-view evidence, not a calibrated confidence probability. Unit recognition and physical device counting are not trained tasks.

### Electricity Meter Demo

```bash
python -m segment_ocr.demo --open
```

Open the local demo at `http://127.0.0.1:8765`.

### Single-Image Inference

```bash
python -m segment_ocr.predict --image meter.jpg --model cnn --output artifacts/my_cnn
```

```bash
python -m segment_ocr.predict --image meter.jpg --model vit --output artifacts/my_vit
```

The inference pipeline generates a JSON prediction and an annotated image.

### Glucose Meter API

On Windows, launch the service using `Start glucose API.cmd`.

The local service is available at `http://127.0.0.1:8766`.

Recognition endpoint:

```text
POST /api/glucose/recognize
```

Start it portably with `python -m segment_ocr.glucose_api --open` after obtaining the refined checkpoint. The current pipeline revision can be checked through `/health` (`pipeline_revision: "2.1"`).

```bash
curl -X POST -H "Content-Type: application/octet-stream" --data-binary @meter.jpg "http://127.0.0.1:8766/api/glucose/recognize?unit=mmol%2FL&preview=1"
```

On Windows, use `curl.exe`. Send raw image bytes, not multipart form data. `unit` may be `mmol/L` or `mg/dL`; omit it if unconfirmed. `preview=1` includes an annotated JPEG. Rejections return `reading:null` and a machine-readable status, including `multiple_devices`, `uncertain_reading`, `out_of_range` or `no_reading`. Multi-device rejection displays `Please provide a single device.`. Accepted values remain `candidate_needs_review`.

The API binds to loopback only. It is a local research service, not a production or authenticated public endpoint. Requests are limited to 20 MB and 24 million pixels. Range checks default to 33.3 mmol/L or 600 mg/dL; these are configurable device upper limits, not normal physiological ranges. Verify specifications for the actual meter.

## 5. Current Limitations

- The electricity meter dataset is relatively small.
- Reliable physical device identifiers are unavailable.
- The existing experiments do not establish generalisation to unseen device domains.
- Dataset transcriptions and reconstructed ground truth require further independent verification.
- The CNN and ViT comparison currently relies on a single data split and random seed.
- Fixed-resolution resizing may introduce aspect-ratio distortion.
- Glucose meter recognition remains sensitive to image quality and device-specific display characteristics.
- Recognition outputs require manual verification and must not be used as the sole basis for medical decisions.

## 6. Future Work

- Expand the dataset to include more device types and display conditions.
- Establish independent device-level evaluation protocols.
- Investigate perspective correction and alternative preprocessing strategies.
- Conduct controlled hyperparameter optimisation.
- Evaluate domain generalisation techniques.
- Perform repeated experiments across multiple random seeds.
- Explore synthetic data generation and augmentation.
- Investigate multi-GPU training and distributed training efficiency.

## Repository structure

```text
src/segment_ocr/          Models, training, inference, local APIs
scripts/                 Download, data audit, evaluation and regression helpers
tests/                   Decoding, geometry, data and rejection-policy tests
integrations/paddleocr_2_6/  Optional integration configs, licence and report
data/reading_review.json Transcriptions and exclusions; no source photographs
reports/                 Recorded predictions, metrics and English reports
reports/training/        Historical configurations, histories and split metadata
artifacts/               Local checkpoints and outputs (ignored)
weights/                 Downloaded upstream weights (ignored)
```

## Licence and attribution

Original project code is licensed under the [MIT License](LICENSE), copyright © 2026 Xieyu Huang. Established architectures and methods are credited in [REFERENCES.md](REFERENCES.md). Modified PaddleOCR YAML templates retain Apache-2.0 terms. Dataset and pretrained-weight rights are separate from software licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Data, checkpoints, vendor source, credentials and machine-specific records are excluded from the public release. Historical local files remain preserved.

## Disclaimer

This repository is an experimental computer vision project intended for engineering and research purposes.

It is not a clinically validated medical device or a certified instrument-reading system.

All predicted readings should be independently verified against the original instrument display.