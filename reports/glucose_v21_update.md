# Glucose v2.1: Recovering the Single-Device 7.0 Reading

Date: 2026-12-17 (Asia/Shanghai). Local interface: <http://127.0.0.1:8766/>.

## Failure and correction

For the orange-backlit `OIP-C (2).webp`, the unrotated full image produced digit string `70`, while its two enlarged crops produced `70` and `7.0`. At 15° and 30°, all four enlarged crops produced `7.0`, but the corresponding full-image predictions were `77`. The v2 policy required same-orientation full-image support and therefore rejected a reading with useful evidence across orientations.

v2.1 adds cross-orientation verification only when the original same-orientation verification yields no valid candidate. It requires:

1. At least two distinct rotation angles, each with agreement between both enlarged crop strings, including the decimal point.
2. The same complete string across every participating candidate; conflicts still cause rejection.
3. Pairwise IoU ≥ 0.5 between reading regions mapped back to the original image, preventing equal readings from different devices being merged.
4. At least one full-image view supporting both the digit string and the same physical region.

**Multi-device checks still run first; their thresholds and grouping logic did not change.** Conflicting valid candidates are not overridden by the new branch. No range-based decimal insertion, filename/hash lookup or special case for a particular value was added. Model weights and training data did not change.

The four enlarged results at 15° and 30°, supported by the unrotated digit evidence, recover **7.0**. `reading_verification: cross_view_crop_consensus` records this decision. These correlated views of one photograph do not constitute independent probability estimates.

## Historical verification

- The original orange-backlit image returned `reading: "7.0"`.
- The multiple-device photograph, rotated −10°, rotated +10° and resized to 70%: **4/4 rejected**, with `reading:null` and a single-device request. The public English message is `Please provide a single device.`.
- Ten previous validation/test rejection cases were retested: one correct reading recovered, zero new incorrect acceptances, and previous multi-reading rejections remained rejected. This was not a full benchmark rerun and does not establish a new overall accuracy.
- Twenty-one regression tests passed, including different regions with identical values, duplicate orientations, conflicting decimal positions, missing full-image evidence and priority of multi-device rejection.

Records: [targeted photograph](glucose_v21_targeted.json), [rejection regression](glucose_v21_rejection_regression.json) and [HTTP verification](glucose_v21_api_verification.json). Numeric records are preserved; human-readable messages are translated for publication.

## Usage and limitations

Refresh the local interface and upload the original photograph. `GET /health` should show `pipeline_revision: "2.1"`. The endpoint and unit parameters remain unchanged: raw image bytes to `POST /api/glucose/recognize`.

Implementation: [glucose_robust.py](../src/segment_ocr/glucose_robust.py). Tests: [test_glucose_policy.py](../tests/test_glucose_policy.py). Passing these limited examples does not imply that every clear single-device photograph will be recognised or every multi-device photograph rejected. Insufficient or contradictory evidence still causes rejection.
