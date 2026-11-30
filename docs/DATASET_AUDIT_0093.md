# Dataset audit 0093: VietPrism follow-up

Date: 2026-11-30  
Status: promising metadata lead; not cleared for acquisition or evaluation

## Question

Does the VietPrism paper now provide a usable, rights-clear Vietnamese conversational ASR evaluation source?

## Findings

The authors' [arXiv paper](https://arxiv.org/abs/2609.30005), submitted 2026-09-24, describes 993.4 hours of bona fide audio, 403,941 utterances, 1,262 verified speakers, five dialect groups, and naturally occurring Vietnamese-English code-switching. It says the audio was collected from 8,388 real-world YouTube videos. These characteristics make the corpus a strong potential match for this project's current evidence gap.

The paper describes a partly automated annotation pipeline: Gemini 2.5 Pro produces initial transcripts, segmentation, diarization, and metadata; Montreal Forced Aligner supports timestamp alignment; disagreements exceeding two seconds were manually corrected; and Qwen3-Omni screens samples. The paper also reports recruiting nine adult native Vietnamese annotators for annotation and screening tasks. This is useful provenance detail, but it does not establish transcript accuracy or speaker-label reliability for an ASR benchmark.

The paper calls the corpus open, but the reviewed arXiv record and paper do not identify a dataset download URL, repository, or license for the underlying audio and transcripts. The paper also does not document whether the source-video rights permit redistribution or independent ASR evaluation. Its description of processing therefore does not clear the corpus for this use.

## Decision

Do not download, reconstruct, or score VietPrism audio yet. Keep it on the high-value pending-clarification list. Before use, obtain an authoritative release URL and license, permission for independent ASR evaluation and publication, source-video provenance, split and speaker-group definitions, and documentation of transcript and speaker-label quality. Check checkpoint pretraining overlap if the owners provide enough source lineage.

This follow-up rechecks the open-corpus claim and details the paper's stated data pipeline, while the access and rights questions recorded in audit 0092 remain unresolved. No audio was accessed and no inference was run.

## Sources

- Hoang and Le, [VietPrism: A large-scale Vietnamese speech and deepfake corpus with diverse dialects and code-switching](https://arxiv.org/abs/2609.30005), arXiv:2609.30005 (2026).
- Previous project review: [`DATASET_AUDIT_0092.md`](DATASET_AUDIT_0092.md).
