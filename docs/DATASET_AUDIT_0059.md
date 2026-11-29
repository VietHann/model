# Dataset source audit 0059: VietPrism public preview follow-up

**Review date:** 2026-11-29  
**Purpose:** Recheck VietPrism after a small public Hugging Face preview appeared, and determine whether it supports a licensed, human-reference, speaker-held-out ASR comparison.  
**Handling:** Reviewed the paper and the preview card/sample metadata. No repository files or audio were downloaded or played; no contact or access request was made.

## Findings

- The paper describes a large natural Vietnamese corpus with code-switching, speaker and dialect metadata. It reports 993.4 hours from 1,262 speakers across 8,388 videos. Audio was collected from YouTube. The paper's pipeline uses Gemini for initial transcription, segmentation, diarization, and metadata extraction; disagreement-based timestamp corrections were manually reviewed, but the paper does not establish that every transcript was independently human-verified against audio.
- A public Hugging Face preview, `hdnminh/vietprism-test`, now exists. It contains 94 rows and 75.5 MB, with a single `train` split. Its schema exposes audio, transcripts, video IDs, channel IDs, speaker names, and a `manual_check` flag. The preview page shows two video IDs and two speaker labels. This is a small format sample, not the full 993-hour corpus or a held-out test split.
- The preview page does not declare a dataset license or provide source-media permission terms. The paper's description of the corpus as open does not itself establish rights to redistribute or locally evaluate the underlying YouTube audio.
- Because rows are clustered under two source videos/speakers and no separate test protocol is present, this preview cannot support a useful independent generalization claim. Its transcript provenance also needs clarification before treating the text as gold.

## Decision

VietPrism remains a promising research lead, but is not cleared for evaluation or training. Do not download or score the preview until a clear license/source-rights basis and an authorized, stable, sufficiently large human-reference split are documented. Candidate 0008 remains provisional; no experiment was registered and no model weights changed.

This updates audit 0043: a small public preview is now visible, but it does not resolve the earlier rights, release-version, or split-provenance gaps.

## Follow-up: September 2026 preprint and current preview

The September 2026 arXiv preprint (v1, submitted 2026-09-24; listed as a preprint for ICASSP 2027) adds detail to the curation pipeline but does not resolve these gaps:

- The paper says Gemini 2.5 Pro generates initial transcripts, segmentation, diarization, and metadata. It says timing disagreements greater than two seconds (about 2.4% of segments) were manually corrected, then Qwen3-Omni filters unusable or multi-speaker segments. It does not state that every transcript was independently checked against audio by a human or report an inter-annotator transcript review rate.
- The paper says nine adult native Vietnamese annotators performed screening tasks, but does not connect that statement to full transcript verification.
- The paper describes collection from public YouTube videos, yet provides no explicit dataset license or source-media permission statement and no working full-corpus download location/data availability section. It calls the corpus “open,” which is not itself a grant of rights to redistribute or evaluate the underlying recordings.
- The current Hugging Face preview remains one `train` split of 94 rows over two video IDs and two speaker labels; it does not provide an independent held-out test protocol.

**Updated decision:** VietPrism is still not cleared for training or evaluation. The new paper strengthens the corpus description but does not establish per-utterance human references, source-media rights, or an accessible speaker/source-held-out split. No audio was downloaded or played, and no access request or contact was made.

## Sources

- [VietPrism paper (arXiv:2609.30005)](https://arxiv.org/abs/2609.30005)
- [VietPrism paper HTML, curation and annotation pipeline](https://arxiv.org/html/2609.30005)
- [VietPrism 94-row Hugging Face preview](https://huggingface.co/datasets/hdnminh/vietprism-test)
