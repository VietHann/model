# Dataset source audit 0063: ViToSA toxic-speech ASR test

**Review date:** 2026-11-29  
**Purpose:** Screen ViToSA as a possible narrow robustness diagnostic for frozen candidate 0008.  
**Handling:** Reviewed the official dataset card and Interspeech paper only. No gated terms were accepted, no account or access request was made, and no audio or data files were accessed.

## Findings

ViToSA 1.0 contains manually transcribed Vietnamese audio, with a 2,000-item test split balanced between toxic and non-toxic speech. The paper says the test set was created before the training data and was manually transcribed; it also reports a quality-control review process. Audio was collected from social platforms, including Facebook, YouTube, and TikTok. The official card labels the release CC BY-NC-ND 4.0, limits use to non-commercial research and education, prohibits raw-data redistribution, and says the full agreement is provided through a gated access form.

The public documentation does not state that the test set is held out by speaker or source video. The topic is narrow and may overweight toxic vocabulary, so any score would describe this specific content slice rather than natural-speech ASR quality overall. The card also reports offensive material in the audio; no examples are reproduced here.

A ViToSA 2.0 collection appeared in the project's Hugging Face collection in September 2026, but the public pages found in this review do not provide a searchable card with license, split, source, and speaker-provenance details sufficient to supersede the 1.0 documentation.

## Decision

ViToSA is a possible future, narrowly scoped stress-test, but it is **not available for this project now**: its access is gated by additional terms, its speaker/source split is undocumented, and the raw-source rights require review. Do not request or accept the access agreement, download the audio, or use it for candidate decisions. If an authorized, eligible research process later establishes access and terms, preregister it as a separate toxic-vocabulary robustness diagnostic and do not pool it with broad-domain evaluation.

Candidate 0008 remains provisional. No experiment was registered and no model weights changed.

## Sources

- [Official ViToSA 1.0 dataset card](https://huggingface.co/datasets/UIT-ViToSA/ViToSA-1.0)
- [ViToSA Interspeech 2025 paper](https://www.isca-archive.org/interspeech_2025/do25b_interspeech.pdf)
- [ViToSA Research dataset collection](https://huggingface.co/UIT-ViToSA/datasets)
