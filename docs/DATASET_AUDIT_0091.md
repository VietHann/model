# Dataset audit 0091: PhoASR evaluation-set independence

Date: 2026-11-30

## Question

Can the PhoASR dataset or its published test split serve as a new, independently usable Vietnamese ASR benchmark for this repository?

## Findings

The 2026 EACL Findings paper reports a 502.67-hour processed PhoASR corpus: 468.60 hours train, 18.70 validation, and 15.37 test. It aggregates eleven existing sources, including VSV-1100, viVoice, BUD500, VLSP 2020, Vietnam-Celeb, ViMD, LSVSC, FOSD, VietMed-L, VIVOS, and CMV-vi-14. The paper lists mixed terms: for example, viVoice and BUD500 are CC BY-NC-SA 4.0, ViMD is CC BY-NC-ND 4.0, VLSP2020/Vietnam-Celeb/FOSD are custom, and others have different terms. The paper says the sources allow research use. The official code repository's BSD-3-Clause-Clear license applies to the published code/model assets, not by itself to the underlying audio. Each source's own terms and access conditions would still need to be followed.

The official [Qualcomm PhoASR repository](https://github.com/Qualcomm-AI-research/PhoASR) publishes a data-processing pipeline and model checkpoints, not the merged PhoASR audio/test set. It asks users to provide their own audio directory and manifest. Reproducing the benchmark would therefore require separately obtaining every relevant source under its own access and use terms.

Transcript quality filtering is partly ASR-derived: for Vietnam-Celeb, PhoWhisper-large and ChunkFormer-large-vie transcripts are compared and rows with WER >=5% are discarded; for other sources, PhoWhisper output is compared with the supplied transcript and similarly filtered. The paper's manual audit reports that 20 examples per component dataset were checked against newly created references, not that the full test set received independent human verification. The 15.37-hour test mix therefore is not a uniformly human-verified ground-truth set.

The paper's test mixture includes VIVOS, FOSD, and VietMed-L, sources this project has evaluated in other releases or splits. Exact item overlap with PhoASR was not checked, so this is an overlap risk rather than proof of duplicate test audio. The paper reports source-specific totals, but the released repository does not provide a ready-to-use, source-pinned, speaker-disjoint test manifest or evidence that all other components are novel to this model's pretraining.

## Decision

Do not treat PhoASR's aggregate test as a new independent benchmark or reassemble it for a new aggregate claim. It is a potentially useful ASR data-cleaning pipeline reference, but its published test is not a ready-to-use, demonstrably independent cohort for this project. If one of its source datasets is considered later, assess that source's original terms, exact split, speaker/source grouping, transcript provenance, prior project use, and model-pretraining overlap separately; preregister only a source-specific, genuinely unspent cohort.

No audio was accessed or downloaded. The finding is based on the paper and official code repository. The parent model remains default and candidate 0064 remains provisional.

## Primary references

- Vu, Nguyen, and Nguyen. 2026. [Vietnamese Automatic Speech Recognition: A Revisit](https://aclanthology.org/2026.findings-eacl.345.pdf), Findings of EACL 2026.
- [Qualcomm AI Research PhoASR code and data pipeline](https://github.com/Qualcomm-AI-research/PhoASR).
