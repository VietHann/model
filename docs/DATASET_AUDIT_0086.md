# Dataset audit 0086: Humyn and synthetic Vietnamese dialogue leads

Date: 2026-11-30

## Question

Do newly surfaced conversational ASR datasets provide a sufficiently sized and documented Vietnamese natural-speech cohort for independent evaluation?

## Humyn Labs Asian High-Fidelity ASR Dataset

The current Hugging Face dataset card declares CC BY 4.0 and describes natural, non-scripted, manually transcribed conversation with regional Vietnamese variants. The viewer currently exposes 242 total rows across four languages, all in one `train` split. Its preview shows three Vietnamese entries (`viet_1.wav` through `viet_3.wav`), all labeled `multi-speaker`. This is materially narrower than the card's broad description: the currently visible Vietnamese sample is too small to support a meaningful WER/CER comparison, and a train-only release is not evidence of a held-out test protocol.

The card describes 10–30 minute recordings and collection in Vietnam, but the visible preview does not provide stable speaker identities, source/session groups, a Vietnamese duration/inventory, or source-level recording provenance. The card asserts CC BY 4.0; this audit records that publisher-declared license but does not independently verify underlying contributor/source rights. The dataset is a lead for contacting the publisher, not a cleared evaluation set at its currently visible size. Ask for a full Vietnamese manifest, speaker/source grouping, release provenance, and confirmation that the published license covers all included recordings before considering use.

## OmniDistil

The Hugging Face viewer lists 346,000 Vietnamese rows and CC BY 4.0, but the schema contains `prompt`, `transcript`, `conversation_id`, `turn_index`, and `voice`, and the example prompts explicitly direct conversational style and voice characteristics. Its card describes an audio-to-audio/TTS training effort. This is generated dialogue speech, not evidence of naturally recorded Vietnamese conversation. It may support a separate synthetic-speech robustness diagnostic only after its generation provenance and terms are checked; it cannot replace a natural-speech held-out evaluation.

## Decision

Neither lead is ready for candidate selection. Humyn is worth a metadata/provenance inquiry because its published license and natural-speech claim are promising, but the public viewer exposes only three Vietnamese records and no held-out/source-group protocol. OmniDistil is not suitable as natural conversational audio because it is prompt-conditioned synthetic dialogue. No audio was downloaded and no evaluation was run. Keep the original parent as default and 0064 provisional.

## Sources checked

- Humyn Labs dataset card and viewer: https://huggingface.co/datasets/humyn-labs/Asian-High-Fidelity-ASR-Dataset
- OmniDistil dataset card and viewer: https://huggingface.co/datasets/ShiniChien/OmniDistil
- Earlier Humyn metadata audit: [`DATASET_AUDIT_0083.md`](DATASET_AUDIT_0083.md)
