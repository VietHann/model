# Dataset audit 0109 — Dolly-Audio Vietnamese corpus

Date: 2026-11-30

## Scope

Metadata-only review of the Dolly-Audio dataset card and its published split summary. No dataset rows, transcript previews, or audio were opened, streamed, or downloaded; no access request or maintainer contact was made.

## Findings

The [Dolly-Audio Hugging Face card](https://huggingface.co/datasets/dolly-vn/dolly-audio-1000h-vietnamese) advertises nearly 1,000 hours, 152 speakers, several transcript domains including conversational speech, and CC BY-NC-SA 4.0 terms. It describes the audio as professionally cleaned and noise-free, and estimates near-zero WER based on manual sampling without stating the sample size, selection method, annotator process, or confidence interval. It also says institutional email is required for access approval.

The public card's dataset viewer reports 664,125 rows, with only a `train` split. It publishes no speaker-held-out or session/source-held-out evaluation partition, no separate reference QA report, and no metadata sufficient to establish which subset represents natural spontaneous conversation rather than other listed domains. `voice_id`/speaker counts alone do not establish independent recording-session clusters. The non-commercial share-alike license additionally limits transferability to other evaluation settings.

## Decision

Dolly-Audio is not a new independent ASR test set in its current public metadata state. Its scale and non-commercial research terms make it a possible training/adaptation corpus lead, subject to a separate rights and provenance review, but there is no untouched test split and the conversational slice and transcript-validation claims are not sufficiently specified for a reproducible conversation evaluation. Do not use it for evaluation or model selection on the basis of the train split. Continue seeking an explicitly held-out corpus with stable speaker/session/source clusters and documented human-reference QA.

## Sources

- [Dolly-Audio dataset card](https://huggingface.co/datasets/dolly-vn/dolly-audio-1000h-vietnamese)
- [Dolly-Audio corpus use in a later ASR fine-tuning report](https://jst.vn/index.php/ssad/article/download/1348/1433/5585) (context only; its reported evaluation uses VIVOS, not a Dolly-Audio held-out split)
