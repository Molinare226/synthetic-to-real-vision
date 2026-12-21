# Preliminary seven-segment research

This index preserves the context of Instrument Display OCR and Phases 1–3B. The exploratory results informed the new study design. The independent device-level evaluation remains open.

## Original project documentation

- [Archived original README](archive/instrument-display-ocr-README.md) describes the electricity and glucose branches, original commands, metrics and intended release scope. The archive retains its original repository-root links. The [archive index](archive/README.md) provides navigation from its new location.
- [Historical reports](../reports/README.md) index the electricity pilot, PaddleOCR comparisons and glucose v1, v2 and v2.1 reports. [Training records](../reports/training/README.md) preserve the historical split and configuration information.

## Phase inventory

Paths below use the repository root as their reference point. Some records were kept in the surrounding workspace or in local artefact directories. Local paths appear as text so the public documentation remains usable without those files.

| Phase | Work completed | Existing local record |
| --- | --- | --- |
| 1 | Audited the datasets, checkpoint lineage, reader and experimental controls. Proposed a controlled synthetic-data pilot. | `../proposals/glucose_synthetic_generalization_phase1_zh.md` |
| 2A | Implemented and verified a procedural generator with instance masks and a train-only calibration. | `experiments/phase2a/README.md` and `artifacts/phase2a_diagnostic_final/QUALITY_REPORT.md` |
| 2B | Extended device, background and lighting variation and inspected paired procedural renders. | `experiments/phase2b/README.md` and `artifacts/phase2b_diagnostic_final/QUALITY_REPORT.md` |
| 2C | Integrated fixed batch composition, pilot generation, supervision checks and development evaluation. | `experiments/phase2c/README.md` and `experiments/phase2c/IMPLEMENTATION_REPORT.md` |
| 3 | Ran a single-seed, equal-update pilot comparing real augmentation and a real/synthetic mixture. | `artifacts/phase3/PHASE3_PILOT_REPORT.md` and `artifacts/phase3_review.zip` |
| 3B | Evaluated retained checkpoints under the same reader and traced detections, crops, decimal evidence and rejection decisions. | `artifacts/phase3b/PHASE3B_DIAGNOSTIC_REPORT.md` and `artifacts/phase3b_review.zip` |

The Phase 3 mixture replaced some real draws with synthetic draws, so fixed updates came with unequal real exposure. Checkpoint selection used box metrics on the development validation set. Phase 3B reused that development set to inspect where detection, assembly and rejection diverged. These design constraints motivate matched-exposure controls and independent real-image evaluation.

## Reproduction

1. Install from the repository root using the [current setup instructions](../README.md#installation-and-reproducibility). The import name remains `segment_ocr`.
2. Use the [original training and inference recipes](archive/instrument-display-ocr-README.md#4-quick-start) and [training metadata](../reports/training/README.md) to identify the correct data preparation command, split, package versions and checkpoint. The recipes were originally run from the repository root. `requirements-lock-local.txt` is the historical local dependency snapshot. Source and dataset hashes are listed in [REFERENCES.md](../REFERENCES.md).
3. For the existing package, run `python -m unittest discover -s tests -v` from an editable checkout. Dataset-dependent tests use locally prepared inputs. Reproducing the later pilots additionally requires the workspace phase code and its documented dependencies, manifests and pinned starting checkpoint.
4. Preserve historical outputs by using a separate checkout or a new experiment output path. Keep the published electricity results, earlier glucose regressions and new confirmation splits separately identified in any reproduction report.
