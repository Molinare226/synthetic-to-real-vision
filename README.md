# Few-Shot Synthetic Vision

Few-shot subject-driven image generation for lightweight visual recognition and synthetic-to-real generalisation. Seven-segment instrument displays are the first test case.

**Research status** · The preliminary OCR prototypes, procedural generators and development experiments are complete. The few-shot diffusion comparisons, proposed three-stage recogniser and independent benchmark are planned.

[Research roadmap](docs/ROADMAP.md) · [Preliminary research](docs/PRELIMINARY_RESEARCH.md) · [References](REFERENCES.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Motivation

Real instruments vary in housing, display layout, typeface, reflections and camera angle. Collecting diverse, labelled photographs for each instrument is expensive. A few reference photos may help a generator preserve a specific instrument while varying how it is photographed. The research question is whether those variations improve recognition on real photographs, particularly for small details such as decimal points.

## Research questions

1. With a fixed real-image budget, does subject-conditioned synthetic training improve exact readings on real photographs compared with conventional real-image augmentation and procedural synthesis?
2. How do reference conditioning, parameter-efficient fine-tuning and spatial controls affect device fidelity, capture diversity and label accuracy?
3. Which gains transfer to new capture sessions for a referenced instrument, and which transfer to device families absent from task-specific training and conditioning?
4. Can a lightweight recogniser retain accuracy and reliable rejection while reducing end-to-end inference cost?

## Proposed few-shot generation

Use an agreed number of reference photos per source subject, starting with 1, 3 and 5 as candidate budgets. Here a **subject** is an instrument or display identity. Record the physical unit, model family and capture session. Vary viewpoints, distances, backgrounds, lighting and reflections while controlling the intended layout and reading.

| Candidate | Question it answers |
| --- | --- |
| Procedural synthesis, including existing synthetic-v2 | What do automatically labelled, controllable renders achieve? |
| Pretrained text-to-image diffusion with text prompts | What does the common base checkpoint achieve without subject references? |
| DreamBooth-style subject fine-tuning | How much fidelity does direct adaptation recover from a few reference photos? |
| DreamBooth objective with LoRA | Can updating fewer parameters deliver comparable utility with lower adaptation cost? |
| Pretrained IP-Adapter with reference photos | How well does image conditioning work with the base checkpoint frozen? |
| Structural conditioning, such as ControlNet with an edge map or screen-layout mask | Does explicit geometry preserve the reading region and character layout? |

DreamBooth defines a subject-adaptation approach, LoRA provides a way to parameterise weight updates, and IP-Adapter conditions generation on reference images. Structural conditioning will be compared with and without a selected subject-conditioning method using the same base checkpoint where compatibility permits. These are proposed comparisons. [Generation references](REFERENCES.md#10-few-shot-generation-and-evaluation-references)

A requested reading is only a generation control. Read back and audit the output before assigning a label. One candidate is to render digits and decimal points into a verified screen geometry and propagate their masks into image coordinates. For direct generation, require visual verification of the reading and regions, record exclusions, and report the retained fraction. Check for near-copies of reference photos and record the model revision, conditioning inputs, prompts, seeds and generation cost.

## Proposed lightweight recognition pipeline

**Screen Detection → Reading Region Detection → Digit Recognition**

| Stage | Input and output |
| --- | --- |
| Screen detection | Full photograph → candidate screen boxes or corners. This stage can support perspective correction and multi-screen checks. |
| Reading region detection | Screen crop → primary reading region. Auxiliary date, unit and status displays can provide context. |
| Digit recognition | Reading crop → ordered digit string, including decimal points and leading zeros, with evidence for acceptance or rejection. |

Start with a small detector and a compact CNN sequence recogniser, then measure per-stage latency and end-to-end cost on a named device. Use annotated screen and reading crops to separate localisation failures from digit recognition failures. The existing glucose reader detects characters with RetinaNet and assembles them through rotation and crop verification. The electricity branch provides a historical reading localiser and CNN/DeiT recognition baselines. Both are preliminary implementations and reference points for the proposed pipeline. [Existing OCR implementations](docs/PRELIMINARY_RESEARCH.md)

## Proposed synthetic-to-real evaluation

- **Splits.** Reserve disjoint real evaluation data by device family, physical unit, source and capture session where known. Detect duplicates and derivatives across splits. Report separately a new-session test for referenced instruments and a held-out-family test whose devices contribute no task-specific training images or generator references. Keep the confirmation set outside generator calibration, threshold selection and checkpoint selection.
- **Comparisons.** Start with real-only training, real training with standard augmentation, synthetic-only training, joint training and synthetic pretraining followed by real fine-tuning. Hold downstream architecture and model selection fixed. Compare substitution at equal training updates and addition at matched real exposures, recording extra computation for the latter. Use the same reference pool and accepted synthetic-image budget where applicable and report generation rejects and costs.
- **Metrics.** Use full-reading exact match on all readable images, including rejected ones. Record incorrect acceptance, false rejection, coverage and decimal-point errors. Measure screen and reading localisation, character detection, parameters, and warm batch-one latency. Account for device-level clustering in paired comparisons and report variation across seeds for key contrasts.
- **Checkpoints.** Select with end-to-end validation accuracy subject to a predeclared incorrect-acceptance criterion. Freeze the reader and its decision settings before confirmation testing.

## Preliminary research and findings

| Completed work | Evidence and scope |
| --- | --- |
| Electricity-meter baselines | The single-split pilot recorded 13/27 exact end-to-end readings for the CNN and 0/27 for the evaluated DeiT-Tiny recipe. [Electricity pilot](reports/pilot_report.md) |
| Glucose-meter reader and local API | The initial prototype recorded 137/156 exact readings on its historical test split. The updated reader added crop and rotation verification and recorded 146/156 in regression on that previously inspected split. The v2.1 report documents targeted regression. [Initial results](reports/glucose_step1_update.md) · [v2 regression](reports/glucose_v2_update.md) · [v2.1](reports/glucose_v21_update.md) |
| Phases 1–3B | Completed the audit, two procedural generators, controlled single-seed pilot and reader failure diagnosis. The pilot documents unequal real exposure and development-only scoring. Phase 3B examined why character detection and final reading can diverge. Detailed review packs remain in the local workspace. [Phase inventory and reproducibility](docs/PRELIMINARY_RESEARCH.md) |

The existing results describe preliminary engineering experiments. Performance estimates for independently held-out device families and for few-shot generation remain open.

## Roadmap

1. **Protocol design in progress.** Define reference budgets, usage rights, device-group splits and matched comparisons.
2. **Next experiment.** Pilot the generation methods on a small set of authorised reference subjects and inspect identity, geometry, rendered readings and near-duplicates.
3. **Planned integration.** Establish the lightweight recognition baseline and compare procedural and subject-driven synthetic data under controlled exposure budgets.
4. **Planned confirmation.** Run the locked real-image evaluation and report uncertainty, rejection behaviour and cost.

The [research roadmap](docs/ROADMAP.md) records the decision points for each stage.

## Repository structure

| Path | Contents |
| --- | --- |
| [src/segment_ocr/](src/segment_ocr/) | Existing OCR models, training entry points, inference and local APIs |
| [scripts/](scripts/) and [tests/](tests/) | Data preparation, audits, evaluation and regression tests |
| [integrations/paddleocr_2_6/](integrations/paddleocr_2_6/) | Optional PaddleOCR experiments and attribution |
| [reports/](reports/) | Earlier report and training record index |
| [docs/](docs/) | Research plan and archived documentation |
| `experiments/` and `artifacts/` | Locally preserved Phase 2/3 code and artefacts described in the preliminary inventory. Availability depends on the checkout. |

## Installation and reproducibility

From an editable checkout root, use Python **3.11 or 3.12** for the pinned example below. Create and activate a virtual environment. In PowerShell use `.venv\Scripts\Activate.ps1` in place of the POSIX activation command.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m unittest discover -s tests -v
~~~

The example installs CPU builds of the historical torch and torchvision package versions. For GPU work, use a matched torch/torchvision build listed in the [PyTorch installation documentation](https://pytorch.org/get-started/locally/). Tests that need local data skip when its manifest is absent. The install provides the existing `segment_ocr` package. Diffusion dependencies, datasets and checkpoints are provisioned separately.

With an authorised refined checkpoint at `artifacts/glucose_refined/best.pt`, run `python -m segment_ocr.glucose_api --open` from the repository root. The existing v2.1 demo serves images locally at [127.0.0.1:8766](http://127.0.0.1:8766/). Use the [preliminary reproduction guide](docs/PRELIMINARY_RESEARCH.md#reproduction) for original commands, split metadata and recorded environments. Use a separate output directory or checkout for reproduction runs that would otherwise write to historical paths.

## Limitations

- Preliminary data lack complete physical-device provenance, and some reference strings were reconstructed from character boxes. Test families, sessions and sources need independent verification.
- A pretrained generator may have encountered a public product image before task-specific work. Report what is held out from controlled data and avoid assuming that pretrained data are fully known.
- Generated screens can contain misshapen segments, invented units or incorrect decimal points. Visual fidelity and label correctness are separate evaluation outcomes.
- The initial task covers seven-segment displays. Other visual recognition tasks, runtime reductions and real-device transfer require their own evaluation.
- The glucose prototype is a research tool. Verify returned readings against the instrument display.

## References and licensing

See [REFERENCES.md](REFERENCES.md) for preliminary OCR, datasets, subject-driven generation and evaluation literature. Original software is provided under the [MIT License](LICENSE). Dataset, image, checkpoint and upstream model terms are documented separately in the [third-party notices](THIRD_PARTY_NOTICES.md). The [publication review](docs/PUBLICATION_REVIEW.md) records the scope of the local audit.
