# Experimental Records

These records describe completed experiments, including failures and limitations. They are not evidence of strict unseen-device generalisation.

For Phases 1–3B, the original README and reproducibility information, see the [preliminary research index](../docs/PRELIMINARY_RESEARCH.md).

- [Electricity pilot, 15 December 2026](pilot_report.md): CNN/ViT comparison and full failure analysis.
- [PaddleOCR integration, 16 December 2026](../integrations/paddleocr_2_6/README.md): crop comparison and exploratory recognition results.
- [Glucose v1, 17 December 2026](glucose_step1_update.md): 137/156 exact frozen-test readings.
- [Glucose v2, 17 December 2026](glucose_v2_update.md): 146/156 on the previously inspected test set, reported as regression.
- [Glucose v2.1, 17 December 2026](glucose_v21_update.md): targeted single-device recovery and multi-device rejection regression; no new full benchmark.
- [Training metadata](training/README.md): configurations, histories and archived electricity split.

JSON predictions preserve numerical values, references, IDs, seeds and historical hashes. Human-readable Chinese messages have been translated; machine-readable status values remain unchanged. `implementation_sha256.json` records the historical implementation, not the translated release source. Earlier `github_published:false` fields describe their original evaluation date.

Only the electricity failure contact sheet is published as a photographic figure (YUVA EB v1, CC0-1.0). Glucose/web photographs, contact sheets and image previews remain private local artefacts because underlying image rights were not independently established. Per-image numerical results remain available without embedded images.
