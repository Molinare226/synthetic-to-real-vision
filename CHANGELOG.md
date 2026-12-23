# Changelog

All notable changes to Few-Shot Synthetic Vision and its preliminary Instrument Display OCR project are documented in this file.

The changelog follows the principles of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Released the Phase 4C.4–4C.5 hierarchical inference implementation, selected preprocessing settings, coordinate tests and aggregate development results. [Experiment notes](experiments/phase4c5/README.md)

### Documentation

- Reframed the research around few-shot subject-driven image generation, lightweight recognition and synthetic-to-real evaluation.
- Preserved the original Instrument Display OCR README in the [documentation archive](docs/archive/README.md) and indexed [Phases 1–3B](docs/PRELIMINARY_RESEARCH.md) as preliminary work.
- Documented the proposed three-stage recognition pipeline, verified research references, [publication boundaries](docs/PUBLICATION_REVIEW.md) and [repository rename checklist](docs/RENAME_CHECKLIST.md).

### Planned

- Compare procedural synthesis with pretrained diffusion, DreamBooth, LoRA, IP-Adapter and structural conditioning under fixed reference budgets.
- Develop a lightweight screen detector, reading-region detector and digit recogniser.
- Evaluate synthetic training with matched exposure controls, repeated seeds and independent device-level splits. See the [research roadmap](docs/ROADMAP.md).

## [v0.1.0] — 2026-12-18

### Initial Experimental Release

- Prepared the public Instrument Display OCR source repository under MIT for original code.
- Localised project-authored interfaces, messages, reports and report templates into British English; retained machine-readable statuses and numerical records.
- Preserved model/training/inference logic and historical metrics; no retraining performed.
- Added portable installation instructions, recorded training metadata, licence boundaries and explicit exclusions for data, weights and private machine configuration.
- Named the electricity pilot accurately: CNN 13/27 exact readings; DeiT-Tiny 0/27. Glucose v1 137/156; v2 regression 146/156. No full v2.1 benchmark is claimed.

## [Glucose v2.1] — 2026-12-17

### Fixed

- Restored recognition of the orange-backlit `7.0` reading through cross-orientation visual evidence.
- Preserved multi-device rejection behaviour during recognition refinement.

### Changed

- Updated the glucose recognition pipeline revision to `2.1`.
- Refined cross-orientation verification for candidate readings.

### Verification

- Confirmed recognition recovery for the previously failed orange-backlit reading.
- Confirmed that multi-device images continue to trigger rejection.

### Known Limitations

- Independent evaluation across unseen physical devices remains incomplete.
- The initial model's 87.8% exact-match accuracy should not be interpreted as the accuracy of v2.1.

## [Glucose v2.0] — 2026-12-17

### Added

- Reading-region cropping and rotation refinement.
- Bounding box transformations for rotated training images.
- Weighted sampling during training.
- Verification using two enlarged crop variants.
- Visual evidence verification for decimal points.
- Spatial grouping of candidate readings.
- Multi-reading and multi-device rejection.
- Configurable unit-dependent upper-bound validation.

### Changed

- Introduced refined glucose meter model weights at `artifacts/glucose_refined/best.pt`.
- Updated the local glucose recognition API to use the refined model.
- Added measurement unit selection to the local demonstration interface.

### Reliability Improvements

- Detected multiple primary reading regions trigger rejection; this is not a guarantee of detecting every physical device.
- Decimal points are not inserted solely to satisfy numerical range constraints.
- Measurement limits are configurable according to device specifications.
- Measurement ranges are treated as instrument constraints rather than normal physiological ranges.

### Known Limitations

- Recognition remains sensitive to image quality and display characteristics.
- Further regression testing and independent dataset evaluation are required.

## [Glucose v1.0] — 2026-12-17

### Added

- Real-world glucose meter recognition using the GlucometerOCR v3 dataset.
- RetinaNet ResNet50 FPN v2 with COCO-pretrained weights.
- Individual digit and decimal point detection.
- Focal loss, Group Normalisation and spatial dropout.
- Local glucose meter recognition API.
- Browser-based image upload and inference interface.
- Dataset category mapping correction and annotation auditing.
- Negative-example rejection evaluation.

### Experimental Results

| Metric | Result |
|---|---:|
| Training hardware | NVIDIA RTX 4090 |
| Training duration | Approximately 6 min 47 sec |
| Frozen test samples | 156 |
| Correct full readings | 137 |
| Exact-match accuracy | 87.8% |

Additional qualitative evaluation successfully recognised readings of `5.7`, `5.8` and `7.0` from three clear photographs.

A blurred photograph and an electricity meter negative example returned no reading.

### Known Limitations

- Dataset category names contain inconsistencies requiring explicit correction.
- Ground-truth readings reconstructed from bounding boxes require further independent verification.
- Measurement units are not learned by the model.
- Generalisation to unseen physical devices has not been established.

## [PaddleOCR Integration] — 2026-12-16

- Compared PaddleOCR cropping and recognition on the 19-image validation set; retained SSDLite as the default localiser.
- Recorded unsuccessful recognition variants rather than suppressing them.

## [Electricity Meter Baseline] — 2026-12-15

### Added

- Real-world electricity meter recognition using the YUVA EB v1 dataset.
- SSDLite320 MobileNetV3-Large reading-region localisation.
- ResNet-18 CNN recognition baseline.
- DeiT-Tiny/16 Transformer recognition baseline.
- Shared feature projection, BiLSTM and CTC recognition head.
- Preservation of decimal points and leading zeros.
- Local browser-based demonstration interface.
- Command-line image inference.
- JSON predictions and annotated image outputs.
- Dataset auditing, duplicate detection and grouped data splitting.
- Exact-match accuracy and Character Error Rate evaluation.
- Training configuration, validation history and checkpoint preservation.
- Unit tests and reproducible training scripts.
- PaddleOCR 2.6 integration experiments.

### Dataset Statistics

| Metric | Count |
|---|---:|
| Original photographs | 169 |
| Annotated photographs | 168 |
| Original digit bounding boxes | 977 |
| Retained photographs | 153 |
| Training samples | 107 |
| Validation samples | 19 |
| Test samples | 27 |
| Acquisition/reading proxy groups | 102 |

### Experimental Design

Both recognition baselines use:

- An input resolution of 64 × 384.
- A sequence length of 24.
- A shared 256-dimensional feature projection.
- A bidirectional LSTM and CTC recognition head.
- 2,000 training updates.
- A batch size of 16.
- Identical augmentation settings, dataset splits and random seeds.

### Evaluation Findings

- PaddleOCR text detection was evaluated as an alternative reading-region localisation method.
- On the 19-image validation set, PaddleOCR localisation did not outperform the project-specific SSDLite detector.
- The default pipeline therefore retained the fine-tuned SSDLite detector and the project-trained CNN and ViT recognisers.

### Known Limitations

- The dataset is relatively small.
- Reliable physical device identifiers are unavailable.
- Strict device-level domain generalisation has not been evaluated.
- Fixed-resolution resizing may introduce aspect-ratio distortion.
- Only one dataset split and training seed have been evaluated.
- Negative numerical readings have not been validated.
- Optuna, MixStyle, SWAD, IRM and synthetic data experiments have not been conducted.

---

For detailed experimental results, dataset provenance and research references, see:

- [README.md](README.md)
- [REFERENCES.md](REFERENCES.md)
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- [Experimental Reports](reports/)
