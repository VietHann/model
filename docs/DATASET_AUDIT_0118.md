# Dataset audit 0118 — Gipformer 1.5 domain test sets

Date: 2026-11-30

## Scope

Metadata and benchmark documentation review of the four public domain datasets linked by G-Group AI Lab. No audio or transcript content was opened, played, or downloaded.

## Findings

Gipformer 1.5 links public Vietnamese test sets for technology, education, finance, and public administration. The technology card lists a single `test` split with 508 utterances, about 0.49 hours, and a CC BY-NC 4.0 tag. The public-administration card similarly exposes a single `test` split (515 rows). The model card reports WER for all four domain sets across numerous ASR systems, including Gipformer 1.5, so the benchmark has already been exposed for model comparison and selection.

The dataset cards identify the domains and provide reference-transcript fields, but the public metadata checked here does not establish source-level permission for each original recording, a human transcript QA procedure, speaker/session/source-cluster IDs, or a held-out protocol independent of Gipformer's model selection. The CC BY-NC tag supports non-commercial use as stated by the publisher, but does not by itself establish that underlying recordings were authorized for redistribution or that the data are an untouched test for this project.

## Decision

These are useful public domain-specific benchmark resources, but not eligible fresh independent evaluation sets for this project: they are public, their results have already informed a published model comparison, and independence and reference QA are undocumented. Do not use them to tune or claim a new untouched result. Keep their published metrics as context only.

## Sources

- [Gipformer 1.5 benchmark model card](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
- [Gipformer project README](https://github.com/ggroup-ai-lab/gipformer)
- [Technology test-set card](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-tech-test)
- [Education test-set card](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-edu-test)
- [Finance test-set card](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-finance-test)
- [Public-administration test-set card](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-pubadmin-test)
