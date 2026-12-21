# Third-Party Notices

## 1. Scope

This notice covers the third-party software, datasets, pretrained model weights and research methods used by the preliminary Instrument Display OCR implementations in Few-Shot Synthetic Vision.

The original project code is licensed under the MIT License.

Third-party components remain subject to their respective licences, copyright notices and distribution conditions. The MIT License of this repository does not supersede or replace any third-party licence.

## 2. Third-Party Software

| Component | Licence | Source |
|---|---|---|
| PyTorch | BSD-3-Clause | [Repository](https://github.com/pytorch/pytorch) |
| torchvision | BSD-3-Clause | [Repository](https://github.com/pytorch/vision) |
| timm (PyTorch Image Models) | Apache-2.0 | [Repository](https://github.com/huggingface/pytorch-image-models) |
| PaddleOCR v2.6.1.0 | Apache-2.0 | [Repository](https://github.com/PaddlePaddle/PaddleOCR) |

### PyTorch

Developed by the PyTorch contributors.

- Licence: BSD-3-Clause.
- [Original licence](https://github.com/pytorch/pytorch/blob/main/LICENSE).

PyTorch provides the underlying deep learning framework, tensor operations, optimisation and model training functionality.

### torchvision

Developed by the torchvision contributors.

- Licence: BSD-3-Clause.
- [Original licence](https://github.com/pytorch/vision/blob/main/LICENSE).

This project uses torchvision implementations of ResNet-18, RetinaNet and SSDLite MobileNetV3-Large.

### timm

Developed by Ross Wightman and contributors.

- Licence: Apache-2.0.
- [Original licence](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE).

This project uses timm for Vision Transformer and DeiT model implementations.

### PaddleOCR

Developed by the PaddlePaddle contributors.

- Version: 2.6.1.0.
- Licence: Apache-2.0.
- [Original licence](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.6/LICENSE).

PaddleOCR is evaluated as an alternative text detection and recognition backend.

Any redistributed PaddleOCR source code must retain its applicable copyright notices, licence text and NOTICE file, where required. Modified files must carry appropriate notices identifying the modifications.

## 3. Third-Party Datasets

### YUVA EB v1 — Electricity Meter Dataset

- Authors: K. Karthick and S. Kavaskar.
- Publication year: 2019.
- Licence: CC0-1.0.
- [Original dataset](https://doi.org/10.17632/fnn44p4mj8.1).
- [Licence information](https://creativecommons.org/publicdomain/zero/1.0/).

Original title:

*Data for: Text detection and Recognition in Raw Image Dataset of Seven Segment Digital Energy Meter Display.*

The original photographs and digit bounding box annotations originate from the dataset authors.

Additional reading transcriptions, decimal point annotations, dataset filtering and grouped data splits are project-specific adaptations.

### GlucometerOCR v3 — Glucose Meter Dataset

- Original creator: TA2.
- Platform: Roboflow Universe.
- Version: 3.
- Publisher-declared licence: CC BY 4.0 (not independent verification of every source photograph).
- [Original dataset](https://universe.roboflow.com/ta2-miykr/glucometerocr/dataset/3).
- [Licence information](https://creativecommons.org/licenses/by/4.0/).

This project uses the original photographs and digit bounding box annotations for glucose meter recognition experiments.

Project-specific modifications include:

- Category mapping corrections.
- Annotation auditing.
- Reading-region cropping.
- Bounding box transformations.
- Additional preprocessing and sampling strategies.

The original dataset creator retains attribution under CC BY 4.0. The use of this dataset does not imply endorsement by its creator.

## 4. Pretrained Model Weights

| Model | Original Provider | Pretraining Dataset |
|---|---|---|
| ResNet-18 | torchvision | ImageNet-1K |
| SSDLite320 MobileNetV3-Large | torchvision | COCO |
| RetinaNet ResNet50 FPN v2 | torchvision | COCO |
| DeiT-Tiny/16 | Facebook Research | ImageNet-1K |
| PP-OCRv3 | PaddleOCR | Provider-specific training data |

Pretrained model weights originate from their respective providers.

The licences of software implementations do not necessarily establish the redistribution rights of pretrained weights or their underlying training datasets.

Users should consult the applicable provider terms before redistributing original or fine-tuned model weights.

Download sources, model provenance and available integrity checksums are documented in [REFERENCES.md](REFERENCES.md).

## 5. Research Attribution

This project builds upon established research in computer vision and deep learning, including:

- ResNet.
- Vision Transformer (ViT).
- Data-efficient Image Transformers (DeiT).
- RetinaNet and focal loss.
- Group Normalisation.
- Dropout.
- CRNN.
- Connectionist Temporal Classification (CTC).
- SSDLite and MobileNet.
- AdamW.

Complete academic references are provided in [REFERENCES.md](REFERENCES.md).

This project does not claim ownership or invention of the underlying research methods or model architectures.

## 6. Manufacturer References and Trademarks

Manufacturer documentation from Accu-Chek and OneTouch is referenced for device-specific measurement ranges.

All third-party trademarks, product names and brand names remain the property of their respective owners.

This project is not affiliated with, sponsored by or endorsed by any referenced manufacturer, dataset provider or software developer.

## 7. Medical and Research Disclaimer

This project is intended for experimental computer vision research and software engineering purposes.

It is not a clinically validated medical device or a certified instrument-reading system.

Predicted readings must be independently verified against the original instrument display and must not be relied upon as the sole basis for medical decisions.

## 8. Licence Compliance

Redistribution of third-party software, datasets or model weights must comply with their respective licence conditions.

Where required, original copyright notices, licence texts, attribution statements and modification notices must accompany redistributed components.

See [LICENSE](LICENSE) for the licence applicable to the original project code and [REFERENCES.md](REFERENCES.md) for detailed source attribution.
## 9. Contents actually distributed in v0.1.0

This repository distributes original project source, numerical experimental records, original engineering documentation and the YUVA-derived electricity failure figure. It does not distribute raw datasets, downloaded/fine-tuned weights, vendored PaddleOCR source or external glucose photographs. The inspected local figure contains no EXIF/GPS metadata.

`integrations/paddleocr_2_6/rec_meter_mv3_ctc*.yml` are modified derivatives of PaddleOCR release/2.6 configuration templates. They retain Apache-2.0 terms, with changes marked in the file headers and the upstream licence preserved in [LICENSE-PaddleOCR](integrations/paddleocr_2_6/LICENSE-PaddleOCR). No separate upstream NOTICE file was present in the supplied source root. The original upstream source remains excluded and unmodified locally.

PyTorch, torchvision and timm are installed dependencies, not bundled copies. Their licences and upstream notices remain in their installed distributions. Additional direct dependencies are NumPy (BSD-3-Clause), Pillow (HPND/PIL licence) and PyYAML (MIT). Check the licences of exact installed versions and all transitive dependencies when redistributing an environment.

YUVA EB v1's publisher page declares CC0-1.0; the figure is attributed to KARTHICK K and Kavaskar S, with project-added prediction labels/layout. GlucometerOCR's CC BY 4.0 declaration is retained as source provenance, not a warranty of rights in stock/web images. No such photographs or model weights are release assets. Manufacturer trademarks and displayed commercial products are not endorsed by this project.

## 10. Proposed generator dependencies and assets

Pretrained diffusion models, DreamBooth, LoRA, IP-Adapter and ControlNet-style conditioning are research candidates. The current install does not bundle them or specify a diffusion checkpoint or adapter for distribution. The [research references](REFERENCES.md#10-few-shot-generation-and-evaluation-references) provide method attribution.

Record the exact upstream model and adapter revisions and review the terms for software, weights, training inputs and generated outputs before use or release. Review rights for subject reference photographs, any third-party logos or product imagery, derivative datasets and fine-tuned weights. Document approval for each asset intended for publication. See the [publication review](docs/PUBLICATION_REVIEW.md).
