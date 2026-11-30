# Dataset audit 0116 — mu-bench Vietnamese subset

Date: 2026-11-30

## Scope

Metadata, paper, and published license/access terms only. No access request was made; no gated files, audio, or transcript rows were opened or downloaded.

## Findings

The mu-bench paper reports 975 Vietnamese utterances from 50 phone conversations (about 1.21 hours) with an AI banking agent. Native-speaking annotators transcribed each caller turn and a second annotator independently verified/corrected it. Callers gave informed consent for public release and used fictional customer information. The dataset is conversational telephony audio, but its narrow domain is form-field collection for a banking voice agent.

The complete benchmark has one split and evaluation uses all data; the paper publishes a leaderboard with results from six ASR providers. It is therefore already exposed and cannot be treated as an untouched final test for this project. The dataset is gated. Its CC BY-NC 4.0 license file is supplemented by access terms restricting use to transcription-quality testing, prohibiting redistribution, and requiring secure deletion at completion or within 10 days. Aggregate-metric publication is not expressly addressed. At 50 conversation clusters, the Vietnamese subset also falls short of the project's minimum target of 60 independent speaker/session/source clusters.

## Decision

mu-bench is a useful existing, narrow-domain conversational benchmark for work conducted under its access conditions, but it is not eligible as a fresh independent test here: all items are already used by the public benchmark, it has too few conversation clusters, and access is gated with short-retention terms. Do not request access or use its published scores as new evaluation evidence.

## Sources

- [mu-bench paper](https://arxiv.org/abs/2609.32082)
- [mu-bench dataset card](https://huggingface.co/datasets/sierra-research/mu-bench)
- [mu-bench license and access terms](https://github.com/sierra-research/mu-bench/blob/main/LICENSE)
- [mu-bench project instructions](https://github.com/sierra-research/mu-bench)
