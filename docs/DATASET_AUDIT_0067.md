# Dataset source audit 0067: MultiMed Vietnamese test overlap with VietMed

**Review date:** 2026-11-29

**Purpose:** Determine whether the public MultiMed Vietnamese test split supplies an unused independent medical-speech cohort for candidate 0064.

**Handling:** Reviewed the author dataset card, the author paper/poster statistics, the official VietMed paper, and the Gipformer model card. No data files were downloaded, no audio was played, and no gated access was attempted.

## Findings

The author-hosted `leduckhai/MultiMed` dataset card describes the Vietnamese configuration as medical ASR and reports 3,437 test examples. The authors' ACL 2025 poster gives this test split a duration of 6.02 hours. The official VietMed release used in experiment 0065 has the same 3,437-item test count and 21,680 seconds (6.02 hours); the VietMed paper describes its test as speaker-disjoint from train and development. MultiMed and VietMed are also published through the same author project. The MultiMed card lists only audio, text, and duration fields, with no speaker ID.

The exact match in row count and rounded duration is a strong duplicate-split fingerprint, but this audit did not compare item IDs or audio hashes. Treat the MultiMed Vietnamese test as the same or overlapping VietMed test until evidence proves otherwise. Candidate 0064 was already evaluated on the current VietMed test in experiment 0065, so the MultiMed test does not add an independent evaluation cohort.

The Hugging Face card labels MultiMed MIT, but that label does not establish a new source/speaker-held-out split. Gipformer's public model card also lists MultiMed as a benchmark, which further weakens its value as independent confirmation of the base checkpoint. These observations do not prove training leakage.

## Decision

Do not download or score the MultiMed Vietnamese test for candidate 0064. Do not count it as a new corpus or independent replication. Any future use of MultiMed training data would require a separate, narrowly scoped medical adaptation plan and verified train/test boundaries; it would not support a general replacement claim.

## Sources

- [Author-hosted MultiMed dataset card](https://huggingface.co/datasets/leduckhai/MultiMed)
- [MultiMed ACL 2025 paper](https://aclanthology.org/2025.emnlp-main.599/)
- [Authors' MultiMed statistics poster](https://people.cs.uchicago.edu/~hytruongson/posters/ACL_2025_MultiMed.pdf)
- [Official VietMed LREC-COLING 2024 paper](https://aclanthology.org/2024.lrec-main.1509.pdf)
- [Current VietMed dataset card](https://huggingface.co/datasets/leduckhai/VietMed)
- [Gipformer 1.5 model card](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
