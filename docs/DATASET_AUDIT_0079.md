# Dataset audit 0079 — Vietnamese conversational/noisy speech candidates

Date: 2026-11-30

## Question and scope

Find a legally usable, transcript-backed Vietnamese conversational or noisy speech source for a future frozen-model diagnostic. This was a metadata and terms review only. No audio, transcript rows, dataset archives, samples, or gated content were downloaded or requested; no messages or access applications were sent.

## Findings

| Source | Evidence from source owner | Limitation for this project | Decision |
|---|---|---|---|
| [VLSP 2020 ASR](https://vlsp.org.vn/vlsp2020/eval/asr) | The official task page describes ASR-T2 as noisy and spontaneous and says an evaluation set was released. The VLSP resource hub requires a signed form for access. | The linked 2020 agreement is specifically for ASR-T1, so it does not establish T2 terms. The separate ASR-T2 rights, access conditions, speaker metadata, and suitability for a one-time external frozen-model evaluation must be confirmed. Do not download or score it based on the T1 agreement. | Best public-interest lead to review next, conditional on the correct signed terms and provenance. Keep the official test evaluation-only; never tune on it. |
| [VietSpeech](https://huggingface.co/datasets/NhutP/VietSpeech) | The card describes 1,026,047 samples / 1,100 hours from social resources and claims broad regional coverage; its metadata lists Apache-2.0. | Files require accepting access conditions. The card does not provide item-level source provenance or speaker IDs, and the stated software-style license does not resolve rights for underlying social recordings. It is not currently suitable for an independently clustered diagnostic. | Do not access until audio rights and usable speaker/source metadata are clear. |
| [VIET_BUD500](https://huggingface.co/datasets/linhtran92/viet_bud500) | The card lists 7,500 validation and 7,500 test items and topics including podcasts; it reports regional coverage. | The repository gate requires accepting conditions. Hugging Face metadata labels the dataset CC BY-NC-SA, while the card text reproduces Apache-2.0 terms; the card also warns that copyrighted material may be included inadvertently. The card does not establish speaker IDs or source-level rights for audio. | Do not download or use until the owner clarifies the governing license, source rights, and evaluation-split provenance. |
| [SpeechData.ai Vietnamese conversational speech](https://huggingface.co/datasets/SpeechDataAI/vietnamese-conversational-speech) | The card-only listing describes 2,000 hours, 200 speakers, dual-channel conversations, human-verified aligned transcripts, speaker metadata, and commercial consent. | Audio is not hosted publicly; the vendor lists a commercial price of $65/hour and offers samples by request. No purchase or request was made. | Strong technical fit, but not an accessible no-cost research source. Revisit only if a properly authorized budget and license become available. |
| [VietSuperSpeech](https://arxiv.org/abs/2603.01894) | The paper describes 52,023 casual-speech items sourced from YouTube channels and labeled through Zipformer pseudo-labeling. | This project already used a small VietSuperSpeech comparison against pseudo-labels; that is not an independent human-reference evaluation. YouTube sourcing also does not itself establish redistribution rights. | Do not reuse as new independent reference evidence. |

## Recommendation

Review the official VLSP resources and obtain the exact ASR-T2 terms from the organizer before any access. The official resource hub says VLSP datasets require a signed access form; the ASR-T1 agreement restricts the data to research and non-commercial use, but that agreement is not a substitute for the ASR-T2 terms. If access and rights are confirmed, preregister a frozen parent-versus-candidate evaluation before viewing any item-level test data, pin the source and checksums, and publish aggregate-only results. If not, keep the current model unchanged and continue searching for a clearly licensed corpus.

No source in this audit was acquired or used for inference. The parent remains the default; candidate 0064 remains provisional.

## Primary references

- [VLSP 2020 ASR task page](https://vlsp.org.vn/vlsp2020/eval/asr)
- [VLSP resource access instructions](https://vlsp.org.vn/resources)
- [VLSP 2020 ASR-T1 agreement PDF](https://vlsp.org.vn/sites/default/files/2025-03/Agreement-ASR-T1-2020-vi.pdf)
- [VietSpeech dataset card](https://huggingface.co/datasets/NhutP/VietSpeech)
- [VIET_BUD500 dataset card](https://huggingface.co/datasets/linhtran92/viet_bud500)
- [SpeechData.ai dataset card](https://huggingface.co/datasets/SpeechDataAI/vietnamese-conversational-speech)
- [VietSuperSpeech paper](https://arxiv.org/abs/2603.01894)
