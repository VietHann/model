# Dataset audit 0106 — VLSP 2020 and 2021 ASR-T2 recheck

Date: 2026-11-30

## Scope

Metadata-only follow-up to audit 0079. Reviewed the official VLSP task/resource pages and the published VLSP 2021 challenge paper. No dataset, sample, audio, or transcript was opened or downloaded; no form was filled or signed and no contact was made.

## Findings

### VLSP 2020 ASR-T2

The [official task page](https://vlsp.org.vn/vlsp2020/eval/asr) calls T2 a noisy and spontaneous speech task and says the test set was released in 2020. However, public exposure is substantial: the task concluded with result submissions, a Vietnamese ASR review tabulates 18,843 utterances and 1,358 speakers for the T2 test, and a published wav2vec2 model card reports T2 WER scores. Those counts are secondary-source metadata, not an official VLSP manifest. The public task page does not establish T2-specific transcript QA, speaker-ID availability, consent/provenance, or terms for a new independent evaluation. The [VLSP resource hub](https://vlsp.org.vn/index.php/resources) currently requires users to complete and sign a general access form; the linked historical agreement on the task page is specifically for T1 and does not establish T2 terms.

### VLSP 2021 ASR-T2

The [official 2021 task page](https://vlsp.org.vn/vi/vlsp2021/eval/asr) describes spontaneous real-world scenarios such as meeting conversation and lecture speech; the organizer provided no T2 training data. The [challenge paper](https://jcsce.vnu.edu.vn/index.php/jcsce/article/download/356/133) says the T2 private test was released to participants shortly before submission, with a seven-hour result window; nine teams submitted T2 systems and the paper publishes per-clip results. It reports ten evaluated clips in its figure, but no total hours/utterance count, speaker/session manifest, transcript-QA method, source/consent detail, or reusable T2-specific license. Thus it is a previously benchmarked challenge test, not a fresh holdout.

## Decision

Both T2 releases remain relevant historical noisy/spontaneous benchmarks, but neither qualifies as a fresh independent test set on current public evidence. VLSP 2020 T2 has additional public score exposure and incomplete access/rights evidence; VLSP 2021 T2 has clearer scenario descriptions but no public cluster, transcript-QA, or rights manifest and its private challenge test was scored by multiple teams. Do not acquire either without an eligible adult/institutional reviewer, exact source-specific terms, and evidence for authorized evaluation and aggregate reporting. Do not use either for tuning. Keep searching for an authorized, human-reference conversational set with speaker/session/source clusters and an untouched test partition.

## Primary references

- [VLSP 2020 ASR task page](https://vlsp.org.vn/vlsp2020/eval/asr)
- [VLSP 2021 ASR task page](https://vlsp.org.vn/vi/vlsp2021/eval/asr)
- [VLSP 2021 challenge paper](https://doi.org/10.25073/2588-1086/vnucsce.356)
- [VLSP dataset resources and access form](https://vlsp.org.vn/index.php/resources)
- [Vietnamese ASR review with VLSP T2 inventory counts](https://www.sciencedirect.com/science/article/pii/S1947820824000102)
- [Public wav2vec2 model card reporting VLSP T2 scores](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h)
