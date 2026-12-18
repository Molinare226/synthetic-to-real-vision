# PaddleOCR 2.6 Integration: Detection and Cropping Experiments

Date: 2026-12-16. The supplied `PaddleOCR-release-2.6.zip` contains PaddleOCR v2.6.1.0 source under Apache-2.0, without weights. Source is extracted locally into ignored `third_party/`. Default electricity inference remains **project-trained SSDLite localisation plus project-trained CNN or ViT recognition**, without an online OCR API.

## Current role

Paddle text detection is an optional crop-candidate generator; validation does not support replacing the default localiser. `predict.py --model paddleocr` retains an earlier experimental recognition backend and is not the default. Its architecture and training budget differ from the CNN/ViT baselines, so this is not a controlled backbone comparison.

## Full-image crop comparison

The fixed 19-image validation set comes from [YUVA EB v1](https://doi.org/10.17632/fnn44p4mj8.1). Paddle uses [official English PP-OCRv3 detection weights](https://paddleocr.bj.bcebos.com/PP-OCRv3/english/en_PP-OCRv3_det_infer.tar), SHA-256 `e740eb522521827cc83da3ba33e1c70ccfd9b3cf7d9a24a420ce4ca5ebb8794f`. Default detection settings select the largest text box without consulting ground truth. The SSDLite checkpoint is frozen; all crop routes feed the same trained CNN.

| Crop source | Images with IoU ≥ 0.5 | Mean IoU | CNN exact readings | CNN CER |
| --- | --- | --- | --- | --- |
| Project SSDLite | 19/19 | 0.909 | 9/19 | 15.6% |
| Largest Paddle text box | 13/19 | 0.609 | 6/19 | 34.4% |
| Paddle candidate matched to SSDLite, otherwise SSDLite fallback | 19/19 | 0.844 | 7/19 | 21.1% |

Fourteen of 19 images have at least one Paddle candidate at IoU ≥ 0.5. This is a ground-truth-assisted oracle bound, not an automatic localisation score. Failures include large text outside the display and splitting readings into several boxes. Different crops also change recogniser inputs. See [detection records](../../reports/paddle_detection_val.json) and [localiser comparison](../../reports/crop_locator_validation.json). Only validation images were used to choose cropping rules.

The project localiser remains the default. New devices, tilted displays and localisation failures may motivate further experiments, with fixed selection rules and retraining/evaluation of project recognisers before adoption.

## Source and environment setup

Upstream source is not bundled. Obtain the [release/2.6 archive](https://github.com/PaddlePaddle/PaddleOCR/archive/refs/heads/release/2.6.zip), retain its `PaddleOCR-release-2.6/` layout and save it as `PaddleOCR-release-2.6.zip` beside this project directory. Historical archive SHA-256: `431dc8d5f640e991be4db67cf29064fc4f8678b25ba07c26152170c28a135c62`. The upstream branch may have moved: a different digest is a different dependency revision, not an exact historical reproduction.

Use a separate Paddle environment. Historical experiments used Python 3.8 and PaddlePaddle GPU 2.6.2 on one available RTX 4090. The main PyTorch environment does not require Paddle. Consult [Paddle installation instructions](https://www.paddlepaddle.org.cn/install/quick) for platform/CUDA compatibility, then install dependencies from the upstream source in that separate environment.

Run preparation from the project root in the main environment after preparing YUVA data:

```bash
python scripts/prepare_paddleocr_2_6.py
python scripts/package_detection_validation.py --help
python scripts/benchmark_paddle_detection.py --help
python scripts/compare_crop_locators.py --help
```

Preparation exports 107 training and 19 validation crops, with a `0–9` and `.` dictionary; no test crops. It validates archive integrity/paths and records provenance. Configurations use project-root-relative paths. In the separate Paddle environment, from the project root:

```bash
# POSIX; on Windows set PYTHONPATH to third_party/PaddleOCR-release-2.6.
PYTHONPATH=third_party/PaddleOCR-release-2.6 python third_party/PaddleOCR-release-2.6/tools/train.py -c integrations/paddleocr_2_6/rec_meter_mv3_ctc.yml
```

For a deployment bundle, specify a dedicated destination:

```bash
python scripts/package_paddle_remote.py --remote-root /home/USER/instrument-display-ocr --source-zip ../PaddleOCR-release-2.6.zip
```

The local bundle includes source and train/validation crops, not credentials or test data, and is not a release asset. The [provenance record](provenance.json) describes the initial preparation stage: its `prepared_only` status does not supersede the completed experiments below.

## Exploratory recognition experiments

The CRNN architecture derives from upstream `rec_mv3_none_bilstm_ctc.yml`. Only training and validation data were used.

| Experiment | Epochs | Validation exact readings |
| --- | --- | --- |
| CRNN from scratch | 100 | 0/19 |
| Official English CRNN, rebuilt output layer | 50 | 0/19 |
| Retained digit output weights, new decimal class | 70 | 0/19; CER 47.7% |
| Previous variant with fixed-width input | 100 | 0/19 |
| Official English PP-OCRv3, no fine-tuning | 0 | 1/19; CER 51.6% |

[Official CRNN training weights](https://paddleocr.bj.bcebos.com/dygraph_v2.0/en/rec_mv3_none_bilstm_ctc_v2.0_train.tar): SHA-256 `e130d33b9869050dda2ebb05c6fe6d9524b249b47e740867fd06c11b42031cde`. [PP-OCRv3 recognition weights](https://paddleocr.bj.bcebos.com/PP-OCRv3/english/en_PP-OCRv3_rec_infer.tar): SHA-256 `94402088520ae3938c51eb8782da1cd7c1bc46d5531766de99f77ee9c2f23343`.

Variants: `scripts/remap_paddle_ctc_head.py`, `scripts/prepare_paddle_stretch.py`. See [CRNN results](../../reports/paddle_crnn_remapped_val.json) and [PP-OCRv3 results](../../reports/paddle_ppocrv3_val.json). Small-sample failure does not establish that PaddleOCR is generally unsuitable for seven-segment displays.

Checkpoints, logs and environment snapshots are retained outside the public repository. Decimal transcriptions need independent review; these display close-ups do not represent full distant devices in complex scenes. The original hold-out set was already inspected in the CNN/ViT pilot; future research requires a new device-isolated test set.

YAML configurations are modified Apache-2.0 derivatives of PaddleOCR templates, not relicensed under MIT. Changes include paths, dictionary, input width, optimisation and scheduling. The upstream licence is retained in [LICENSE-PaddleOCR](LICENSE-PaddleOCR). See [REFERENCES.md](../../REFERENCES.md).
