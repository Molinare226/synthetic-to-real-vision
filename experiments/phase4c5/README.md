# Hierarchical recognition for seven-segment displays

Phases 4C.4–4C.5 implemented and evaluated an experimental RetinaNet ResNet50 FPN v2 hierarchy. A photograph is passed through independent LCD detection, reading-region detection and digit detection. The existing reader assembles and verifies the candidate reading. An upstream failure returns a stage-specific rejection. [Pipeline diagram](../phase4c4/HIERARCHICAL_PIPELINE_DIAGRAM.md)

## Development results

The comparison used 24 previously inspected Accu-Chek Active photographs with integer readings and 65 labeled digits. All configurations read 24/24. The hierarchy retained the complete digit sequence in all 24 crops.

| Configuration | False positives | Digit AP75 | mAP50–95 | Mean matched IoU | Median latency |
|---|---:|---:|---:|---:|---:|
| Historical v2.1 reader | 3 | 98.92% | 87.78% | 91.37% | 306 ms |
| Original hierarchy | 1 | 57.15% | 58.92% | 78.68% | 214 ms |
| Hierarchy with revised input resolution, frozen weights | 1 | 79.64% | 68.69% | 82.14% | 217 ms |
| Crop-adapted hierarchy, calibrated filtering | 0 | 87.06% | 71.51% | 83.70% | 215 ms |

AP uses the original-orientation digit predictions mapped back into the photograph. Exact readings include the reader's rotation and crop agreement checks. Timing used sequential single-image runs on one RTX 4090 with two warm-ups per configuration. The final detector matched 65/65 digits. Its native class-aware detector produced 13 false positives before the additional confidence and cross-class suppression used by the hierarchy. [Full comparison](END_TO_END_COMPARISON.csv) · [Timing and memory](COMPUTATIONAL_EFFICIENCY_REPORT.csv) · [Native detector metrics](NATIVE_VS_FILTERED_DIGIT_RESULTS.csv)

Oracle reading crops reproduced much of the initial localisation drop, and a round-trip audit of the actual resize and crop geometry found a maximum reconstruction error of about 0.000031 pixels. Reducing the digit input from short/long edge limits of 640/960 to 384/576 recovered 22.49 percentage points of AP75 with frozen weights. Fine-tuning on crops of the fixed mixed dataset recovered another 7.42 points. The screen and reading-region models, backbone and anchors stayed fixed. [Oracle crop results](ORACLE_LOCALISATION_DIAGNOSTICS.csv) · [Resolution sweep](INPUT_RESOLUTION_COMPARISON.csv)

This was a single-model development experiment. The same 24 integer-reading photographs informed checkpoint and threshold selection. Independent device generalisation, decimal recognition and real multi-device rejection remain unmeasured in this benchmark. The outputs are intended for OCR research and need to be verified against the display.

## Run the CLI

Follow the [installation instructions](../../README.md#installation-and-reproducibility). From the repository root, supply compatible, authorised RetinaNet checkpoints for the LCD, reading region and digit stages. The CLI emits the reading, selected boxes, rejection status and per-stage timing. The example uses CPU and runs on one local image.

```bash
python -m experiments.phase4c5.recognise \
  --image example.jpg \
  --screen /path/to/screen.pt \
  --reading /path/to/reading-region.pt \
  --digits /path/to/digits.pt \
  --preprocessing experiments/phase4c5/SELECTED_PREPROCESSING.json \
  --digit-policy experiments/phase4c5/SELECTED_DIGIT_POLICY.json \
  --unit mg/dL --device cpu
```

The released configuration sets height-based crop padding to 0.33, short/long digit resize edges to 384/576, cross-class digit NMS IoU to 0.30, and the additional score floor to 0.52. These settings were selected on the development cohort described above. Keep the baseline settings when comparing a different model or layout. The package contains the inference implementation, aggregate tables and fixture-based tests. Images, weight files and per-image evaluation records are provisioned separately.

Run the coordinate checks without datasets or weights.

```bash
python -m unittest -v experiments.phase4c5.coordinate_audit.CoordinateTests
```
