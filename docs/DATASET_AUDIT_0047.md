# Dataset source audit 0047: VietSpeech/VSV-1100 and Vietnam-Celeb

**Review date:** 2026-11-29  
**Purpose:** Follow up on natural-speech corpora that appear to offer Vietnamese speaker diversity and transcripts.  
**Handling:** Reviewed dataset-provider pages, the source repository, and primary/official release documentation. No gated terms were accepted; no audio, codes, or transcript tables were downloaded; no inference was run.

## Candidate screening

| Source | Evidence of fit | Unresolved access/evaluation conditions | Decision |
|---|---|---|---|
| VietSpeech / VSV-1100 | The source card reports 1,026,047 samples, about 1,100 hours, social-source speech, transcripts, and regional/style diversity. Its Hugging Face card labels the release Apache-2.0. | The current Hugging Face page says access requires accepting conditions and sharing Hugging Face account information. The card shows one `train` split and does not document speaker IDs or a speaker-disjoint test. The source description does not establish independent human verification or per-source rights/provenance for its social-media recordings. | Do not access under the current gate or treat the license badge alone as resolving source provenance and evaluation design. Revisit only if an authorized release provides clear source rights, a stable human-verified test reference, and defensible source/speaker grouping. |
| NobleX-AI VSV-1100 Mimi-code derivative | This separately published derivative is publicly listed under Apache-2.0 and contains 1,005,381 clips with word timings. It provides encoded speech rather than ordinary audio files. | Its maintainer says each transcript is a fusion of the source corpus transcript and outputs from Qwen3-ASR-1.7B and Gipformer-1.5; clips with disagreement among all voters were dropped. Using those labels to evaluate Gipformer-1.5 would not provide an independent reference. The release has no speaker IDs and no held-out evaluation split. The codes are a lossy representation requiring decoding. | Not a valid accuracy benchmark for this Gipformer checkpoint. A new independently human-verified reference and source-aware grouping would be needed; no such work was done here. |
| Vietnam-Celeb | The Interspeech 2023 paper describes 87,140 utterances from 1,000 Vietnamese speakers, with speech collected from YouTube and speaker/dialect metadata. That speaker scale could be useful for grouped analysis. | It is a speaker-recognition corpus rather than an ASR set; the paper describes text labels in its construction, but the current public artifacts reviewed do not establish an independently usable transcript-and-audio test release. A later primary research paper lists its license as custom. | Do not use as ASR evaluation data without a direct authorized release that includes usable verified references and explicit terms. The speaker count alone is insufficient. |

## Conclusion and next action

VietSpeech/VSV-1100 remains a plausible source for training research, but the current gated route, absent speaker/test protocol, and uncertain reference provenance do not support a clean evaluation here. The public NobleX derivative is especially unsuitable as a test set for this model because its fused references include Gipformer-1.5 outputs. Vietnam-Celeb has useful speaker coverage but no confirmed ASR evaluation package and custom terms. No data were accessed.

Keep 0008 provisional. Prioritize an independently licensed test set with human-verified text, versioned audio, and speaker or source grouping. Do not use machine-generated labels that incorporate the evaluated model as ground truth.

## Sources

- [VietSpeech official dataset card, access conditions and license declaration](https://huggingface.co/datasets/NhutP/VietSpeech)
- [VietSpeech source repository](https://github.com/NhutP/VietSpeech)
- [NobleX-AI VSV-1100 Mimi derivative card, data format and transcript construction](https://huggingface.co/datasets/NobleX-AI/vi-stt-mimi-vsv1100)
- [Vietnam-Celeb Interspeech 2023 paper](https://www.isca-archive.org/interspeech_2023/pham23b_interspeech.pdf)
- [Primary research table listing Vietnam-Celeb's custom license and no transcripts](https://aclanthology.org/2026.findings-eacl.345.pdf)
