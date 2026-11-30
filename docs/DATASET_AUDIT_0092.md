# Dataset audit 0092: 2026 Vietnamese speech leads

Date: 2026-11-30

## Question

Do newly visible 2026 Vietnamese speech resources provide an authorized, transcript-backed cohort for a fresh frozen-model ASR diagnostic?

## Findings

### Vietnamese YouTube Speech Corpus (`yt2026_batch03_10kh`)

The Hugging Face card describes a large raw-audio crawl (36,088 files, 13,204.7 hours, and 702 YouTube channels) restricted to videos published in 2026. Its manifest is described as containing video/channel IDs, upload dates, durations, and checksums. The card explicitly says there are no transcripts; future transcription is listed as a roadmap item. It also says channel-level licensing varies and items inherit the rights held by the original creator.

The Hub marks the repository `research-only` and gates file access behind acceptance of its conditions. Those conditions ask users to follow YouTube's Terms of Service and applicable copyright law, but do not provide item-level permission from video creators. The card's research-only label does not itself establish rights to download, process, or evaluate the underlying recordings. The corpus is therefore not a transcript-backed evaluation set and its access/rights basis is unresolved for this project.

### VietPrism

The September 2026 arXiv preprint claims an open corpus of 993.4 hours and 403,941 bona fide utterances from 1,262 speakers across 8,388 videos, including speaker, dialect, and transcript annotations. The paper describes YouTube-sourced audio; Gemini 2.5 Pro produces initial transcripts, segmentation, diarization, and metadata; Qwen3-Omni filters unusable samples; and human review is described for alignment disagreements and manual speaker clustering. The paper reports that 2.4% of timestamp disagreements exceeding two seconds were manually corrected. It does not identify a dataset repository or state a dataset license/access terms. Thus the claimed release could not be independently located or legally cleared from the official paper at this review. The paper's arXiv posting license covers the paper, not the underlying recordings.

## Decision

Neither lead is cleared for this project. Do not download or score either corpus. Revisit the YouTube crawl only if it gains transcripts and clear creator/source rights or a documented permission basis. Revisit VietPrism if the authors publish an official data location, applicable audio rights and access terms, and enough source/split information to check overlap and transcript provenance. Even if cleared, any evaluation must be preregistered before inspecting the cohort and account for model-pretraining overlap; the corpus's own claims of speaker identity and scale do not establish independence from this checkpoint.

No audio or dataset files were accessed, downloaded, or played. This audit used public repository-card text and the arXiv paper only. No access conditions were accepted and no scores were produced. The parent remains default and candidate 0064 remains provisional.

## Primary references

- [Vietnamese YouTube Speech Corpus dataset card](https://huggingface.co/datasets/SalmonAI123/yt2026_batch03_10kh)
- [VietPrism arXiv paper](https://arxiv.org/abs/2609.30005)
