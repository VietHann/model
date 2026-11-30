# Dataset audit 0113 — ViNonverbal ASR benchmark

Date: 2026-11-30

## Scope

Metadata and methods review of the ViNonverbal paper. No audio, demo clips, transcript rows, or dataset archives were opened, played, or downloaded.

## Findings

The [APSIPA 2026 paper](https://v-nhandt21.github.io/files/apsipa-2026-vi-nonverbal-paper.pdf) describes 4,693 short segments (about 10 hours) built from YouTube movie-dialogue audio, plus a separate 500-sample manually annotated benchmark. The 4,693 segment transcripts are generated with a fine-tuned Qwen3-ASR teacher and reviewed by annotators; the paper does not give a full audit protocol, annotator agreement, or a source-level license for the underlying movie audio. It reports WER and non-verbal event metrics on the 500-sample benchmark, and says that benchmark was used to choose the teacher model. This makes the human-labeled subset useful for the paper's narrow non-verbal task, but already exposed and used for model selection rather than an untouched test for this project.

Although the paper says the dataset and demo are publicly available, it does not state a dataset license or explicit rights to evaluate unrelated ASR systems and publish aggregate metrics. It describes diarization metadata, but does not publish a speaker/source-level held-out protocol or demonstrate the minimum number of independent clusters required here. The larger 4,693-segment set has pseudo-labels and cannot substitute for human-reference evaluation.

## Decision

ViNonverbal is a potentially useful non-verbal ASR/TTS research resource, distinct from VLSP's ViNV-TTS task corpus. It is not an eligible independent ASR benchmark for this project: the 500-sample benchmark is published and used to select a teacher, the larger set is pseudo-labeled, and rights and independent clustering are unspecified. Do not use it for model selection or claim fresh general conversation performance. No data were accessed.

## Sources

- [ViNonverbal: The First Vietnamese Nonverbal Speech Dataset with Scalable Pseudo-Labeling, APSIPA ASC 2026](https://v-nhandt21.github.io/files/apsipa-2026-vi-nonverbal-paper.pdf)
- [Author publication page](https://v-nhandt21.github.io/publication/2026-vi-nonverbal)
- [Related but distinct VLSP 2026 ViNV-TTS corpus audit](DATASET_AUDIT_0108.md)
