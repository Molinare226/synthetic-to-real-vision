# Research roadmap

## Completed preliminary work

The original instrument OCR has working glucose and electricity pipelines and recorded baseline results. Phases 1–3B added procedural synthesis, controlled training and reader diagnostics. See the [preliminary research index](PRELIMINARY_RESEARCH.md) for the scope of those results and the original reproduction recipes.

## 1. Design the protocol

Define the unit of generalisation before choosing data. A study of new captures from a referenced instrument can use separate sessions from the same subject. A study of unseen families needs families excluded from task-specific training, reference and generator calibration pools. Record device family, physical unit, capture session, provenance, data rights and confirmed transcription. Establish the primary exact-reading metric and incorrect-acceptance limit on validation before holding out the confirmation set.

**Ready when** the split rules and duplicate checks are specified, reference use is authorised, and a fixed familiar-device and held-out-family evaluation can be run without consulting the confirmation labels during development.

## 2. Compare few-shot generators

Start with procedural synthesis and a pretrained text-only diffusion baseline. Use the same candidate reference counts, subject pool and scene requests for DreamBooth-style fine-tuning, DreamBooth with LoRA and IP-Adapter. Compare a selected method with and without spatial conditioning. Keep a fixed generation-attempt budget for the quality/cost comparison and use matched accepted image counts for downstream training. If a generator falls short of the matched budget, report that separately. Record the base revision, adapter settings, seeds, generation time, rejection counts and reference similarity.

**Ready when** a small reviewed pilot measures subject fidelity, structural accuracy, legible digit labels, scene diversity and reference duplication. Pin the generator and data review protocol before scaling.

## 3. Establish the lightweight baseline

Use the verified three-stage RetinaNet hierarchy as the reference for controlled lightweight backbone comparisons. Phases 4C.4–4C.5 measured stage-level errors, oracle crops and batch-one latency on a single-model development set. Compare one stage at a time and hold the split, crop policy and reader settings fixed. [Hierarchical recognition results](../experiments/phase4c5/README.md)

**Ready when** fixed real-only and real-plus-augmentation baselines run on the same split and are reproducible, including per-stage diagnostics.

## 4. Run controlled synthetic-to-real comparisons

Compare synthetic-only, joint training and synthetic pretraining followed by real fine-tuning with the fixed real baselines. Treat substitution at equal updates and addition at equal real exposure as different contrasts. Record real and synthetic draws, compute, initial weights, tuned settings and model selection budgets. Predeclare the key comparisons and repeat them with at least three independent seeds if resources and the variance estimate support that budget.

**Ready when** exploratory validation supports a frozen set of candidate checkpoints, and the evaluation protocol specifies exact-match denominators, incorrect acceptance, rejection, point errors, intervals and device-level grouping.

## 5. Confirm on held-out real data

Evaluate all frozen candidates on the same locked real captures. Report per-device and pooled counts, uncertainty across devices and seeds, and paired failure transitions. Make the strength of any transfer claim match the available device provenance. Clear the publication of new data, figures, model weights and results before any release. [Publication review](PUBLICATION_REVIEW.md)
