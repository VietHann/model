# Dataset audit 0107 — VLSP 2025 ASR/SER and Qovia low-resource corpus

Date: 2026-11-30

## Scope

Metadata-only follow-up on one recent shared task and one newly surfaced commercial listing. No audio was opened, streamed, or downloaded; no samples were requested and no vendor contact was made. Opening Qovia's listing rendered example objects that include transcript fields; those examples were not used to assess reference quality. The listing's displayed text-language labels appear inconsistent, so the page is treated as metadata only.

## Findings

### VLSP 2025 ASR/SER

The [official VLSP page](https://vlsp.org.vn/index.php/vi/node/189) states that training data and a public test were released on July 1, 2025, while the private test and private scores were released on August 14, 2025. The official metric is syllable error rate for ASR plus emotion accuracy. A [published participant report](https://aclanthology.org/2025.vlsp-1.5.pdf) reports WER on both tests and a fourth-place result; it describes tuning on the VLSP 2023 training set and designing post-processing rules from public-test predictions. This confirms benchmark exposure, not a new corpus for independent confirmation. The public pages do not provide a speaker/session/source manifest, transcript QA evidence for the test sets, or a reusable source-specific license for an independent ASR evaluation.

### Qovia Vietnamese low-resource ASR corpus

The [Qovia listing](https://www.qovia.ai/datasets/ds-audio-20260824-103520-580/) advertises 100 hours of audio from everyday conversations, interviews, and movie/TV dialogue, with SNR ≥10 dB and a claimed 97% word-accuracy rate. It says delivery is “OSS,” while pricing is by inquiry; it does not explain whether “OSS” refers to data licensing. The page provides no count of speakers or sessions, age coverage, source-media/consent details, split design, transcript-annotation procedure, or independent audit behind its accuracy figure. The illustrative records shown on the listing are language-labeled as Vietnamese but display English text; this mismatch means the page's examples do not validate Vietnamese transcript quality. No example text or audio is reproduced here.

## Decision

Neither source clears the independent-test gate. VLSP 2025's public/private scores and public-test adaptation make it an already exposed benchmark, and permissions for new evaluation remain unclear. Qovia remains a low-confidence commercial lead until its inventory, actual license, adult speaker clusters, reference QA, and evaluation/reporting terms are independently documented through an appropriate adult/institutional process. Do not request samples, access data, or contact the vendor.

## Sources

- [Official VLSP 2025 ASR/SER task page](https://vlsp.org.vn/index.php/vi/node/189)
- [Published VLSP 2025 ASR/SER participant report](https://aclanthology.org/2025.vlsp-1.5.pdf)
- [Qovia Vietnamese low-resource ASR listing](https://www.qovia.ai/datasets/ds-audio-20260824-103520-580/)
