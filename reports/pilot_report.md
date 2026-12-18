# Initial Real-Data Pilot Report

Date: 2026-12-15. The detector, CNN and ViT were trained, saved and reloaded. Inference takes an original photograph without consulting annotation boxes or filename-derived labels. These fixed group-held-out results **do not establish device-domain generalisation**.

## Recorded results

| Recogniser | Annotated-crop exact match | Automatic localisation exact match | End-to-end CER ↓ | Training wall time | Peak tensor memory | Warm end-to-end median latency |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | 55.6% | 13/27 (48.1%) | 10.9% | 25.83 minutes | 351 MiB | 118.9 ms |
| VIT | 0.0% | 0/27 (0.0%) | 53.0% | 36.80 minutes | 325 MiB | 121.3 ms |

Both branches share a frozen detector. On 27 held-out images, top-1 recall at IoU ≥ 0.5 was **100.0%**, with mean IoU **0.895** and a fixed detection threshold of 0.3. This is not COCO mAP or recall across multiple displays.

This ViT adaptation generalises poorly on the small real training set and is not a usable reader. Low training loss does not imply recognition of unseen strings. Character-level transfer, OCR pretraining and data coverage need investigation. This result concerns this DeiT-Tiny + BiLSTM/CTC recipe and does not show that ViTs are generally unsuitable for OCR.

Exact match includes decimal points and leading zeros: one incorrect character makes the entire reading incorrect. CER is the aggregate character edit error rate. These are single-seed results on a small split; no standard deviation or statistical significance is claimed.

Latency includes conversion to a tensor, localisation, cropping and recognition; it excludes initial checkpoint loading and web image encoding. Training images were used for warm-up before timing held-out images. Memory is PyTorch peak allocated memory, not total GPU utilisation. Data were cached in memory; download and annotation auditing time are excluded from training time.

## Real-data audit

- [YUVA EB v1](https://data.mendeley.com/datasets/fnn44p4mj8/1), CC0-1.0: 169 real seven-segment electricity meter photographs. Checksums of both source files were verified.
- COCO annotations cover 168 images and 977 digit boxes, with no decimal-point labels. The union of digit boxes defines the primary reading region. Full strings were visually transcribed separately, with audit contact sheets retained locally.
- Retained 153 images: 107 training, 19 validation and 27 test images in 71, 15 and 16 proxy groups. Eleven ambiguous/status-letter images and four exact duplicates were excluded; image 97 had no original annotation.
- Identical readings, file/pixel duplicates, perceptual near-duplicates and related views were grouped before splitting with seed 20261215. **Proxy groups are not verified physical device IDs**; same-device leakage cannot be excluded.
- Decimal points were visually transcribed with assistant assistance, not supplied by the dataset publisher. Independent annotation review is needed. Excluding ambiguous photographs favours readable examples; future evaluation should include rejection cases.
- Images largely show display close-ups and partial housings. They do not represent distant full devices in complex scenes, emissive LED displays, glucose meters or negative readings.

Original images and annotations were not modified. See the [transcription/exclusion record](../data/reading_review.json) and [audit JSON](data_audit.json). Preparation regenerates the local `data/processed/manifest.json`; its original SHA-256 is `fc3d0608138b19919869f1e5e126e973ae6419b4afd76b585412d279e92d70be`. The archived split metadata is in [training records](training/README.md).

## Models, training and selection

The CNN adapts ResNet-18; the ViT adapts non-distilled DeiT-Tiny/16, both initialised from official ImageNet-1K weights. Both use 64 × 384 inputs, 24 sequence positions, a 256-dimensional projection, a single BiLSTM with 128 hidden units per direction and greedy CTC decoding. Backbone parameter counts and pretraining recipes differ, so this is not a fully isolated causal comparison of architectures.

Both used real training images, AdamW, backbone learning rate 1e-4, head learning rate 1e-3 and weight decay 1e-4, with cosine decay to an absolute learning rate of 1e-5. Batch size was 16, with 2,000 updates and validation every 100 updates. The final batch contained 11 images, giving 30,575 image exposures per recogniser. Brightness, contrast and saturation augmentation preserved readings; no flipping, random stroke deletion or synthetic pretraining was used. CNN BatchNorm running statistics were frozen; the ViT does not use BatchNorm.

The detector trained first for 600 updates with batch size 8, loading compatible COCO parameters and rebuilding its classification output. Selection used validation recall at IoU ≥ 0.5, then mean IoU; step 400 was selected. Training took 99.9 seconds, with 779 MiB peak allocated memory.

CNN and ViT checkpoints were selected at steps 600 and 1000, respectively, using validation exact match, then CER; ties retained the earlier checkpoint. Validation exact match was 63.2% and 0.0%. Models were then frozen for this held-out evaluation, without further tuning against its scores.

The proposal originally used aspect-ratio-preserving resizing with padding. A long tilted reading in training image 101 had insufficient effective CTC steps. Both models therefore adopted fixed-size resizing before training, independent of inference labels. This distorts aspect ratio. Annotation and predicted crops also differ; crop perturbation training and perspective correction were not implemented in this pilot.

## Failure examples

The first six images, ordered by image ID, on which either model failed are shown below. Successes were not cherry-picked. `crop oracle` means recognition using the annotated region, helping separate some crop errors from recognition errors.

![Recorded electricity meter failures, derived from YUVA EB v1 (CC0-1.0)](failure_examples.jpg)

See [all 27 references and predictions](all_holdout_predictions.md) and [complete evaluation JSON](holdout_results.json). Annotated predictions remain locally in `artifacts/holdout/`. Failures include repeated digits, leading zeros, decimal points and tilted character shapes.

## Recorded cost and proposed follow-up

Hardware: NVIDIA RTX 2000 Ada Generation Laptop GPU, approximately 8 GB GPU memory; PyTorch 2.15.0+cu132. Combined recogniser training wall time was **62.6 minutes**. Forward/backward/optimiser/CUDA-synchronisation sections totalled 3.67 and 5.24 minutes. Wall time also includes full-resolution augmentation, data waiting, validation, saving and scheduling; it is not GPU kernel time.

At this unoptimised throughput, 12 Optuna trials for each backbone would take approximately **12.5 hours**, followed by **3.1 hours** for three final runs per backbone. This excludes domain rotations and additional method overhead. These are estimates, not completed searches or guaranteed runtimes.

Proposed follow-up, not implemented experiments:

1. Independently review labels and collect complete instrument photographs with device IDs, complex backgrounds, additional display types and no-reading negatives. Reserve a new confirmation set; repeatedly inspected hold-out images become development evidence.
2. Compare preprocessing caches, fixed crop perturbations and perspective correction under shared backbone conditions, separating preprocessing effects from domain-generalisation methods.
3. Start with three complete Optuna/TPE trials per backbone using training/validation only and a fixed budget. Expand to 12 after checking the search space; retain failed trials and use paired seeds for final runs.
4. Consider SWAD/weight averaging and MixStyle, with an explicit token adaptation for ViT, followed by real-plus-synthetic ablations. Reliable multiple training domains are currently unavailable; IRM, CORAL and DANN have not been run.

This historical stage completed the two baselines. No broad method search or GitHub publication had occurred at that point. Project contributions comprise data auditing, model adaptation and reproducible engineering; established algorithms and pretrained sources are credited in [REFERENCES.md](../REFERENCES.md).

## Historical entry-point verification

Five correctness checks passed; all three checkpoints were safely reloaded and dataset/checkpoint hashes matched. Photograph upload and invalid-image HTTP 400 were tested. The Edge demo displayed image 10 with CNN `7014.1`, ViT `1014.9` and detection boxes. The test service was stopped afterwards. Use `Start demo.cmd` to restart it. See the [verification record](verification.json).
