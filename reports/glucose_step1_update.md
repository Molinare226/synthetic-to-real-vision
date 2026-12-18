# Glucose Meter Recognition: First-Stage Update

Completed: 2026-12-17 (Asia/Shanghai). Local demonstration: <http://127.0.0.1:8766/>.

## Objective and changes from the electricity meter pilot

The input is a real glucose meter photograph. A local model detects the main reading's digits and decimal point and returns a candidate string and boxes. No synthetic photographs were generated, and unseen-device domain generalisation is not claimed.

The previous models were trained on **YUVA EB electricity meters**. Their failure on glucose meters reflects a change in device category and display appearance; failure alone does not establish overfitting. With the previous CNN frozen, three readable external glucose meter photographs returned no reading, while a fourth blurred photograph produced the incomplete candidate `7.`. See [previous external results](glucose_old_baseline_external.json).

The new model uses [GlucometerOCR v3](https://universe.roboflow.com/ta2-miykr/glucometerocr/dataset/3). Its publisher augmented real training photographs through rotation, shear and brightness changes. Original photograph groups do not cross training, validation and test splits, but physical device separation has not been established.

The exported COCO category names were shifted by one. Visual inspection found raw labels `7,0,4` on a displayed `6.3`. The importer explicitly corrects the mapping and preserves `raw_class`. See the [audit record](../data/glucose_real/audit.json). Label-example photographs are retained locally and are not redistributed.

The model is torchvision RetinaNet ResNet50 FPN v2, with focal classification loss, GroupNorm in the detection head and spatial dropout of 0.10 added to the task heads. Initialisation uses official COCO weights. Photograph augmentation applies only to training images. The API runs locally on `127.0.0.1:8766`, without a third-party OCR service. At this historical stage `reading` was a candidate string and `unit` was `null`; predictions must not be used directly for medical decisions.

## Dataset boundaries

The retained data contain 3,291 training files, 314 validation images and 156 test images. The original package had 1,568 original photograph groups; three training variants of `mmol_46_jpg`, incorrectly labelling a large region as a decimal point, were excluded as a group. Source annotations contain boxes for digits 0–9 and decimal points, not full strings, units or display boxes. Reading assembly selects the principal row by digit size and horizontal position. Product photographs and mobile photographs are mixed and vary in quality.

Five user-supplied photographs were excluded from training and validation. The first three have expected readings of 5.7, 5.8 and 7.0 mmol/L; the fourth has poor legibility, and the fifth is an electricity meter negative example.

## Training and evaluation

Implementation: [training](../src/segment_ocr/glucose_train.py), [data preparation](../scripts/prepare_glucose_real.py), [reading assembly](../src/segment_ocr/glucose_real.py) and [API](../src/segment_ocr/glucose_api.py). Checkpoint selection used validation digit-box F1 at IoU 0.5. Box F1 is not full-reading accuracy.

Five epochs on one available RTX 4090 took **407.2 seconds (approximately 6 minutes 47 seconds)**. Validation F1 selected **epoch 4**, after which weights and assembly rules were frozen. See [validation results](glucose_val_results.json), [test results](glucose_test_results.json) and [training history](training/glucose_real/history.json).

| Split | Full readings matching annotations | Digit-box F1 at IoU 0.5 |
| --- | --- | --- |
| Validation | 271/314 (86.3%) | 93.3% |
| Frozen test | **137/156 (87.8%)** | 93.2% |

Exact match includes decimal points; missed readings count as failures. These five external photographs were not used to train, tune thresholds or select the checkpoint at this stage.

| External photograph | Expected | Previous electricity CNN | Glucose v1 |
| --- | --- | --- | --- |
| Hand-held OMRON meter | 5.7 | No reading | **5.7** |
| White Yuwell meter | 5.8 | No reading | **5.8** |
| Orange-backlit meter | 7.0 | No reading | **7.0** |
| Blurred display in a clinical scene | No reliable reference | Incorrect `7.` candidate | No reading |
| Electricity meter negative example | Reject | No reading | No reading |

See [external predictions](glucose_new_external.json). Annotated photographs remain locally in `reports/glucose_external_previews/` and are excluded from publication. An improvement from 0/3 to 3/3 on three readable photographs does not demonstrate generalisation to arbitrary devices. Rejecting one electricity meter does not establish device-category rejection capability.

The 19 inconsistent frozen-test results comprise six missing readings, eight decimal-only string differences and five digit-string differences. See the [error summary](glucose_error_summary.json). Small digits, tilt, reflections and extra display icons remain problematic. Visual review found that horizontal sorting of annotation boxes for `mmol_343_jpg` reconstructs `.53`, illustrating imperfections in reconstructed ground truth. Test labels and scores were not retrospectively corrected.

On the local RTX 2000 Ada, inference on the first external photograph took approximately 1.1 seconds; the remaining four took approximately 45–117 ms. This is a small-sample timing observation, not a throughput benchmark. Historical checks covered real-image HTTP requests, JPEG preview decoding, invalid-image HTTP 400 and foreign-origin HTTP 403; see [API smoke results](glucose_api_smoke.json). Four data/reading regression tests passed at that stage.

The selected checkpoint SHA-256 is `cbd2d57b4aec8a234316c2581341baf6a64cc19b04d0a5e769319cfe3844d5db`, with size 146,463,124 bytes. The [historical dependency snapshot](training/glucose_real/requirements-remote.txt) is retained for reproducibility.

Configuration: five epochs, batch size 4, AdamW, initial learning rate 0.0002, weight decay 0.0001, cosine learning-rate decay, dropout 0.10 and seed 20261216. No automatic hyperparameter search or dropout/GroupNorm ablation was performed. Both data and model changed, so improvements cannot be attributed solely to regularisation. Electricity CNN/ViT checkpoints were retained; the glucose branch is a CNN detector.

Training used Python 3.12.4, PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121. From an installed source checkout:

```bash
python scripts/prepare_glucose_real.py --zip /path/to/GlucometerOCR.v3i.coco.zip
# Check availability before selecting a GPU on a shared machine.
CUDA_VISIBLE_DEVICES=1 python -m segment_ocr.glucose_train --epochs 5 --batch-size 4
CUDA_VISIBLE_DEVICES=1 python -m segment_ocr.glucose_evaluate --split test
```

Training refuses to overwrite an existing checkpoint directory. Full-reading references are reconstructed from publisher boxes and have not all been independently transcribed. Reported accuracy is annotation agreement, not error-free clinical reading accuracy.

## Historical API contract

With the v1 checkpoint at `artifacts/glucose_real/best.pt`, the original API accepted raw image bytes:

```powershell
curl.exe -X POST -H "Content-Type: application/octet-stream" --data-binary "@glucose-meter.jpg" http://127.0.0.1:8766/api/glucose/recognize
```

Responses contain `reading`, `digits`, `primary_digit_boxes`, `decimal_candidates`, `all_digit_boxes`, `status` and `latency_ms`. Decimal points require detected boxes; typical glucose values are not used to insert them. `/health` reports the model and checkpoint epoch. `?preview=1` includes a JPEG preview. Requests are raw bytes, not multipart uploads, with limits of 20 MB and 24 million pixels. Accepted candidates still have status `candidate_needs_review`; scores are not calibrated reading probabilities. Units were not learned and were returned as `null`.

The current API uses the refined v2.1 pipeline; see [v2](glucose_v2_update.md) and [v2.1](glucose_v21_update.md) for subsequent changes.

## Follow-up proposed at this stage

Collect and independently label real examples covering decimal points, distant displays, strong tilt, reflections and non-glucose devices. Synthetic data may target these failure modes in a controlled comparison with real-only training; this frozen test record remains unchanged. Larger ViT, domain-generalisation and automatic tuning experiments are future work, not completed results.
