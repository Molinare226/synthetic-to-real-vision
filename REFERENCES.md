# Datasets, Research Papers, Source Code and Pretrained Weights

## 1. Glucose Meter v2: Range Validation and Pipeline Adaptations

- [Accu-Chek Guide — Manufacturer Specifications](https://www.accu-chek.com.ph/meter-systems/guide/support): 10–600 mg/dL or 0.6–33.3 mmol/L.
- [OneTouch Ultra2 — Manufacturer Specifications](https://www.onetouch.com/s/article/OneTouch-Ultra-2-Technical-Specifications): 20–600 mg/dL.

Measurement ranges depend on the specific device model. This project adopts commonly used upper measurement limits as configurable defaults. These limits do not represent normal physiological blood glucose ranges.

The following techniques introduced in v2 are engineering adaptations developed for this project:

- Reading-region cropping.
- Bounding box transformations during image rotation.
- Weighted sampling.
- Spatial grouping of numerical readings.
- Multi-view verification.
- Unit-dependent upper-bound validation.

The underlying model remains based on torchvision RetinaNet, focal loss, Group Normalisation and dropout, as described below.

These established techniques are not claimed as original algorithmic contributions.

## 2. Real-World Glucose Meter Recognition: Initial Stage

### Dataset

TA2, [*GlucometerOCR v3*, Roboflow Universe](https://universe.roboflow.com/ta2-miykr/glucometerocr/dataset/3).

**Publisher-declared licence:** CC BY 4.0. This declaration does not independently establish rights in every upstream photograph. Source photographs and checkpoints are not redistributed.

The downloaded COCO-format ZIP archive has the following SHA-256 checksum:

```text
45f90a1b43b5d699009fc6340fc9d2b75530497170ea6508f5be6c6ca8ebbc95
```

The training split contains real-world photographs and augmented variants involving rotation, shearing and brightness adjustments.

The test split is not used for checkpoint selection.

A one-position offset was identified in the exported category names. The original categories are preserved, together with visual verification records and an explicit category mapping.

See the [initial-stage update report](reports/glucose_step1_update.md) for further details.

### RetinaNet and Focal Loss

Lin et al., [*Focal Loss for Dense Object Detection*](https://openaccess.thecvf.com/content_ICCV_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html), ICCV 2017.

The project uses [torchvision RetinaNet ResNet50 FPN v2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.retinanet_resnet50_fpn_v2.html) with COCO-pretrained weights.

Decimal points are represented as bounding box categories in the dataset.

The model does not learn measurement units. Predicted readings require manual verification.

### Group Normalisation

Wu and He, [*Group Normalization*](https://arxiv.org/abs/1803.08494), ECCV 2018.

Group Normalisation is incorporated into the torchvision v2 detection head and is suitable for training with relatively small batch sizes.

### Dropout

Srivastava et al., [*Dropout: A Simple Way to Prevent Neural Networks from Overfitting*](https://jmlr.org/papers/v15/srivastava14a.html), JMLR 2014.

Spatial dropout with a probability of 0.10 is introduced into the newly configured classification head.

## 3. Additional OCR Backend

The supplied `PaddleOCR-release-2.6.zip` archive contains the source code of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) v2.6.1.0, distributed under the [Apache-2.0 licence](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.6/LICENSE).

This project evaluates the [official English PP-OCRv3 text detection weights](https://paddleocr.bj.bcebos.com/PP-OCRv3/english/en_PP-OCRv3_det_infer.tar) as an alternative method for generating candidate reading-region crops.

Recognition experiments were also conducted using the `rec_mv3_none_bilstm_ctc.yml` configuration provided in the source code.

The default recognition pipeline continues to use the CNN and ViT models trained within this project.

The source code archive itself does not contain pretrained model weights.

Archive checksums, integration details and evaluation results are documented in the [PaddleOCR integration report](integrations/paddleocr_2_6/README.md).

## 4. Research Foundations and Implementation References

This project represents an engineering integration and experimental adaptation of established techniques.

It does not claim to have invented CNNs, Vision Transformers, CTC, seven-segment display recognition or automated hyperparameter optimisation.

No unauthorised implementations have been copied from third-party instrument OCR repositories.

| Component | Original Source | Application in This Project |
|---|---|---|
| Real-world photographs and digit bounding boxes | K. Karthick and S. Kavaskar, *Data for: Text detection and Recognition in Raw Image Dataset of Seven Segment Digital Energy Meter Display*, 2019, v1. [DOI: 10.17632/fnn44p4mj8.1](https://doi.org/10.17632/fnn44p4mj8.1) | CC0-1.0. Original ZIP and JSON files and their checksums are preserved. Photographs and digit annotations originate from the dataset authors. Decimal point positions in complete reading strings are separately audited within this project. |
| ResNet | He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016. [Paper](https://arxiv.org/abs/1512.03385) | Uses torchvision ResNet-18 with modified horizontal downsampling and an additional sequence recognition head. |
| Vision Transformer | Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021. [Paper](https://arxiv.org/abs/2010.11929) | Provides the foundational Vision Transformer architecture. The actual lightweight model uses the DeiT implementation and pretrained weights described below. |
| DeiT | Touvron et al., *Training data-efficient image transformers & distillation through attention*, ICML 2021. [Paper](https://arxiv.org/abs/2012.12877), [Official models](https://github.com/facebookresearch/deit/blob/main/README_deit.md) | Uses non-distilled DeiT-Tiny weights pretrained on ImageNet-1K. Two-dimensional positional embedding interpolation, height-wise token aggregation and the shared CTC recognition head are project-specific adaptations. |
| CRNN | Shi, Bai and Yao, *An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition*, TPAMI 2017, preprint 2015. [Paper](https://arxiv.org/abs/1507.05717) | Adopts the sequence recognition approach of visual feature extraction, bidirectional recurrent modelling and CTC. This project does not claim to reproduce the original CRNN architecture exactly. |
| CTC | Graves et al., *Connectionist Temporal Classification*, ICML 2006. [Paper](https://www.cs.toronto.edu/~graves/icml_2006.pdf) | Uses PyTorch CTCLoss and decoding of blank tokens and repeated characters. No dictionary or numerical-value prior is used. |
| SSDLite / MobileNet | Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018. [Paper](https://arxiv.org/abs/1801.04381). Howard et al., *Searching for MobileNetV3*, ICCV 2019. [Paper](https://arxiv.org/abs/1905.02244) | Uses torchvision SSDLite320 MobileNetV3-Large with COCO initialisation. Output categories are adapted for reading-region detection. |
| torchvision | [Model API](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html), [Source code and BSD-3-Clause licence](https://github.com/pytorch/vision/blob/main/LICENSE) | Detection and ResNet implementations are accessed through library dependencies. Existing library implementations are not presented as original project code. |
| timm | Ross Wightman and contributors, [pytorch-image-models](https://github.com/huggingface/pytorch-image-models), [Apache-2.0 licence](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE) | Uses the DeiT and ViT implementations provided by timm 1.0.22. Pretrained weight provenance is documented separately. The source code licence does not automatically apply to all underlying training data. |
| AdamW | Loshchilov and Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019. [Paper](https://arxiv.org/abs/1711.05101) | Both recognition models use the same optimiser and learning rate schedule. |

## 5. Official Pretrained Weights

The following pretrained weight files are used in the electricity meter recognition experiments.

### ResNet-18

- [Official download](https://download.pytorch.org/models/resnet18-f37072fd.pth)
- Pretraining dataset: ImageNet-1K.

**SHA-256:**

```text
f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
```

### SSDLite320 MobileNetV3-Large

- [Official download](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth)
- Pretraining dataset: COCO.

**SHA-256:**

```text
a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2
```

### DeiT-Tiny/16

- [Official download](https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth)
- Pretraining dataset: ImageNet-1K.
- Non-distilled model.

**SHA-256:**

```text
a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97
```

## 6. Original Dataset File Integrity

The following SHA-256 checksums are recorded for the original electricity meter dataset files.

**Annotation JSON:**

```text
5b23d2380d433c218f2f26d800639c54dff51d74cb15ea9c842b0a552db3200b
```

**RAW IMAGES.zip:**

```text
d4dadbd2e51a8e85809a035afa390e8312d6c9206ae6bcd98e094fa61f623529
```

## 7. Planned Research and Experimental Methods

The [research roadmap](docs/ROADMAP.md) describes the current plan. The items below were considered during the preliminary domain generalisation planning. The Phase 1–3B inventory is in the [preliminary research index](docs/PRELIMINARY_RESEARCH.md).

The following methods have not yet been evaluated in the current pilot experiments:

- Optuna and Tree-structured Parzen Estimator (TPE).
- MixStyle.
- Stochastic Weight Averaging Densely (SWAD).
- Invariant Risk Minimisation (IRM).

These methods are historical research candidates. Completed experiments and results are indexed separately.
## 8. PaddleOCR integration provenance

See the [integration report](integrations/paddleocr_2_6/README.md) for official detection/recognition weight URLs, SHA-256 digests, validation results and the historical source archive digest. The two modified YAML configurations retain Apache-2.0 terms; the original project licence does not replace them.

## 9. Public release boundaries

Original engineering includes dataset auditing and mapping correction, model adaptation, local APIs and evidence-based reading verification. ResNet, DeiT, RetinaNet, CTC, focal loss, GroupNorm and dropout remain prior work. None of the reported results establishes strict unseen-device domain generalisation.

## 10. Few-shot generation and evaluation references

These sources motivate the proposed experiments. For implementation and release status, see the [roadmap](docs/ROADMAP.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

| Reference | Application to the proposed study |
| --- | --- |
| Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser and Björn Ommer. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR, 2022. [Paper](https://arxiv.org/abs/2112.10752) | Pretrained latent diffusion as a text-conditioned baseline. |
| Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Yael Pritch, Michael Rubinstein and Kfir Aberman. *DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation*. CVPR, 2023. [Paper](https://arxiv.org/abs/2208.12242) | Few-shot subject adaptation on authorised reference photographs. |
| Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR, 2022. [Paper](https://arxiv.org/abs/2106.09685) | The original low-rank parameterisation. Its use in diffusion subject fine-tuning is a proposed comparison. |
| Hu Ye, Jun Zhang, Sibo Liu, Xiao Han and Wei Yang. *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models*. arXiv preprint, 2023. [Paper](https://arxiv.org/abs/2308.06721) | Image-prompt conditioning for a frozen base generator. |
| Lvmin Zhang, Anyi Rao and Maneesh Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models*. ICCV, 2023. [Paper](https://arxiv.org/abs/2302.05543) | ControlNet as a candidate for edge or screen-layout conditioning. |
| Ishaan Gulrajani and David Lopez-Paz. *In Search of Lost Domain Generalization*. ICLR, 2021. [Paper](https://arxiv.org/abs/2007.01434) | Comparable model selection and domain generalisation baselines. |
| Pang Wei Koh, Shiori Sagawa, Henrik Marklund et al. *WILDS: A Benchmark of in-the-Wild Distribution Shifts*. ICML, 2021. [Paper](https://proceedings.mlr.press/v139/koh21a.html) | Evaluation design for real shifts, including group-level reporting. |
| Yonatan Geifman and Ran El-Yaniv. *Selective Classification for Deep Neural Networks*. NeurIPS, 2017. [Paper](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | Coverage and risk as complementary measures of a recogniser that can abstain. |
