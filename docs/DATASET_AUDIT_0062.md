# Dataset source audit 0062: ViCocktail speaker-held-out conversational test

**Review date:** 2026-11-29  
**Purpose:** Check whether ViCocktail can provide an independent natural-speech comparison for frozen candidate 0008.  
**Handling:** Reviewed the dataset card and the authors' paper only. No audio or dataset files were downloaded or played, and no maintainers were contacted.

## Findings

ViCocktail is an audio-visual speech corpus collected from YouTube talk shows and vlogs. The paper reports 269 hours of training data and a 2-hour test set with 1,167 utterances from 36 speakers. It states that test speakers are excluded from train and that all test text labels were manually annotated. The setting includes background noise, simultaneous speech, and environmental noise, making it a closer match to the unresolved natural-speech evaluation need than FLEURS or prompted command datasets.

The public Hugging Face card exposes the dataset and reports the train/test sizes, but does not declare a license. The paper and card do not establish redistribution or local model-evaluation rights for the YouTube audio. The test's manually annotated transcript protocol is described in the paper, but the exact test release/version and audio hashes still need pinning before any evaluation. The data are public to browse/download, which by itself is not permission to use the underlying source recordings.

## Decision

ViCocktail is a high-priority lead, but **not cleared for evaluation yet**. Do not download or score the audio until the dataset authors or source documentation provide a clear rights basis for local research evaluation and a pinned test release. If rights are documented, preregister the frozen parent-versus-0008 comparison before accessing test audio or references, verify the 36 speaker IDs and split provenance, and retain only aggregate results.

Candidate 0008 remains provisional. No experiment was registered and no model weights changed.

## Sources

- [ViCocktail dataset card](https://huggingface.co/datasets/nguyenvulebinh/ViCocktail)
- [ViCocktail paper](https://arxiv.org/abs/2506.04635)
- [Interspeech 2025 paper PDF](https://www.isca-archive.org/interspeech_2025/nguyen25d_interspeech.pdf)
