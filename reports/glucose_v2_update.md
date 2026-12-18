# Glucose v2: Decimal Points, Tilt, Multi-Reading Rejection and Range Checks

Completed: 2026-12-17 (Asia/Shanghai). The orange-backlit 7.0 false rejection described below was subsequently addressed in [v2.1](glucose_v21_update.md). These v2 measurements remain historical records.

## Four feedback photographs

Original photographs were used, excluding webpage overlays, green boxes and JSON. They were not added to training. Having been used for debugging, they are regression examples rather than fresh independent acceptance samples.

| Original image | v1 screenshot | v2 result |
| --- | --- | --- |
| Tilted blue meter, `OIP-C (1).webp` | 18 | **118**; displayed unit is mg/dL |
| Multiple devices, `OIP-C (4).webp` | 6.6 | **Rejected**, `reading: null`; single-device request |
| Calendar background, `1922.jpg_wh860.jpg` | 122 | **122 retained**; displayed unit is mg/dL |
| Hand-held Sinocare meter | 79 | **7.9**; decimal detected and confirmed in enlarged crops |

See [HTTP verification](glucose_v2_api_verification.json) and [feedback predictions without supplied units](glucose_v2_feedback_final.json).

## Measurement-range policy

There is no universal maximum for every meter. Configurable defaults use common device upper limits: **33.3 mmol/L or 600 mg/dL**. [Accu-Chek Guide specifications](https://www.accu-chek.com.ph/meter-systems/guide/support) give 0.6–33.3 mmol/L or 10–600 mg/dL; [OneTouch Ultra2 specifications](https://www.onetouch.com/s/article/OneTouch-Ultra-2-Technical-Specifications) give 20–600 mg/dL. Only an upper-bound check is implemented. Device measurement limits are not physiological reference ranges.

- The user confirms the displayed unit. Automatic unit recognition has not been trained. Supply `unit=mmol%2FL` or `unit=mg%2FdL` to the API.
- Without a confirmed unit, a candidate may be returned with `range_check.checked=false`; the mmol/L limit is not assumed.
- Above the selected limit, the API returns `reading:null`, `status:out_of_range` and the candidate in `raw_reading`. It does not divide by 10/100 or insert a decimal point.
- `122 mg/dL` is below 600 and must not be changed to `1.22`. Selecting mmol/L instead causes rejection and a request to check the unit and decimal point.
- Defaults are defined in `MAXIMUMS` in [glucose_robust.py](../src/segment_ocr/glucose_robust.py). Verify them for the deployed device. Passing the check does not imply correct recognition or a medically normal reading.

## Training changes

The v1 checkpoint was refined for **four epochs**, using the existing 3,291 training files and 314 validation images. No user feedback photographs or generated synthetic images were added.

1. A 55% probability of cropping the real primary reading with surrounding context gives decimal points more input pixels.
2. A 60% probability of rotation within ±40° transforms all boxes consistently. No horizontal flipping is used.
3. Training photographs with a decimal point receive sampling weight 2, and others weight 1; integer readings remain represented.
4. Focal loss, GroupNorm and dropout 0.10 are retained; BatchNorm running statistics are frozen. AdamW learning rate is 0.00003, with seed 20261217.
5. Checkpoint selection uses the mean of all-class box F1 and decimal-point box F1. Epoch 0 retains the starting checkpoint as a fallback.

One available RTX 4090 was used. Training and per-epoch validation took **504.3 seconds (8 minutes 24 seconds)**; refinement **epoch 1** was selected. Validation decimal-point F1 increased from **75.4% to 77.5%**, and recall from **78.3% to 80.4%**. This modest gain does not imply that training alone solved missing decimal points. See [history](training/glucose_refined/history.json) and [training implementation](../src/segment_ocr/glucose_refine_train.py).

## Inference and rejection changes

Digit detection first runs on several rotated full-image views. Spatial grouping separates independent readings; distant devices on the same horizontal line should not be concatenated. Two or more separate, similarly sized primary reading regions cause immediate rejection, even if their values match. Smaller date/time rows are not treated as second primary readings.

The three highest-scoring orientation candidates each receive two enlarged crops with context. A candidate is retained only if both full crop strings agree and their digit string agrees with the full-image candidate at that orientation. A decimal requires a detected box; a lower-confidence dot can be accepted after agreement between both crops. Consistent positive dot evidence takes precedence over a missing detection in another view. Conflicting digits or decimal positions across orientations cause rejection; numerical plausibility is not used to choose a reading.

These are correlated views of one image, not independent votes or calibrated confidence estimates. Reading-region grouping is not a supervised device-count model: an undetected second device may be missed, while one device with several equally prominent stored readings may be rejected. Range checks do not eliminate these limitations.

## Full regression results

Evaluation did not supply units or infer them from mg/mmol filenames.

| Split | v1 exact matches | v2 exact matches / all images | v2 rejected | v2 accepted incorrectly |
| --- | --- | --- | --- | --- |
| Validation, 314 images | 271 | **297/314 (94.6%)** | 5 | 12 |
| Previously inspected test, 156 images | 137 | **146/156 (93.6%)** | 8 | 2 |

The old test set had already been inspected. This is regression evidence, not new independent generalisation evidence. References still derive from imperfect digit boxes, and physical device separation is unverified. See [validation results](glucose_v2_val_final.json) and [test regression](glucose_v2_test_regression.json).

On earlier external examples, 5.7 and 5.8 remained correct. The orange-backlit **7.0 regressed from correct to rejected**, because full-image and enlarged readings disagreed. The blurred photograph and electricity meter still yielded no reading. This regression was recorded rather than concealed through a photograph-specific exception. See [external regression](glucose_v2_original_external.json).

On the local RTX 2000 Ada, API requests took approximately 2.9 seconds initially, **1.4–1.5 seconds** for subsequent single-device inputs, and 0.22 seconds for early multi-device rejection. Rotated and enlarged detections add computation; these timings are not comparable to v1's single detector pass as equal-cost methods.

## API and verification

```powershell
curl.exe -X POST -H 'Content-Type: application/octet-stream' --data-binary '@meter.jpg' 'http://127.0.0.1:8766/api/glucose/recognize?unit=mmol%2FL'
```

The body remains raw image bytes. `?preview=1` returns an annotated preview. `/health` reports `pipeline_version:2` and `checkpoint_epoch:1`. The frontend shows the actual rejection reason. Windows uses exclusive port binding to prevent two service versions sharing a port.

Statuses are `multiple_devices` (request a single device), `out_of_range`, `uncertain_reading`, `no_reading` and `candidate_needs_review`. Rejected results have `reading:null`. For publication, the multi-device message is translated consistently to `Please provide a single device.`; machine-readable statuses are unchanged.

Entry point: [Start glucose API.cmd](../Start%20glucose%20API.cmd). Implementation: [policy](../src/segment_ocr/glucose_robust.py), [API](../src/segment_ocr/glucose_api.py). Refined checkpoint: `artifacts/glucose_refined/best.pt`, SHA-256 `dad860de2ad478ce12f04656e507123c2e2c6c7f94b91e2c0c763dc8f02d40cd`. Original v1 weights and results remain intact locally.

Fourteen data/policy/rotated-box regression tests passed at this historical stage. Restarted-service tests covered real-image requests, JPEG previews, invalid-image HTTP 400 and foreign-origin HTTP 403; see [API smoke record](glucose_v2_api_smoke.json). Local and remote checkpoint hashes matched, and the remote GPU was released after evaluation.

This stage improved training and inference around the existing detector; it did not add a ViT, automatic tuning or synthetic-data experiment. A new device-isolated confirmation set should cover decimal points, strong reflections, both display polarities, multiple-device negatives and units.
