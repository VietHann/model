# Dataset source audit 0054: newly surfaced Vietnamese ASR sources

**Review date:** 2026-11-29  
**Purpose:** Check newly surfaced datasets for an authorized, human-reference, speaker/source-disjoint evaluation or useful training data.  
**Handling:** Reviewed public dataset cards only. No data were downloaded or streamed, no terms were accepted, and no provider was contacted.

## Candidate screening

| Source | Publicly documented fit | Unresolved conditions | Decision |
|---|---|---|---|
| DongLaoAudio-Vi-5000h | The card states Apache-2.0, 5,052.1 hours of synthetic Vietnamese speech, 4,998 synthetic speakers, and a speaker-disjoint 12.6-hour test split with 50 synthetic speakers. It describes spoken-form transcripts and automatic quality filtering. | All audio is machine-generated; this cannot measure performance on natural voices. The text is sourced from filtered Vietnamese news, and the card explicitly says Apache-2.0 does not by itself clear third-party rights in that text. The card is a dataset description, not a peer-reviewed paper. | Do not use for training or evaluation until the publisher clarifies text rights and use permissions. If clarified, consider only a separately labeled synthetic-speech diagnostic; it cannot substitute for natural conversational or dialect evidence. |
| Bud500 | The current card states Apache-2.0 and reports train, validation, and test portions, with approximately 500 hours and broad topics/accents. | The same card says the material comes from free public audio and warns that copyrighted material may inadvertently be included. The documented schema has no speaker IDs or source-level split provenance. Its "research purposes only" note and source-media rights need clarification. | Do not treat the card's repository license as sufficient authorization for a speaker-independent evaluation. Reconsider only after source rights, human-reference provenance, and speaker/source split design are documented. |
| VietSpeech (`NhutP/VietSpeech`) | The card describes social speech with varied styles and regional accents. | The repository currently requires accepting access conditions after login; the terms are not visible on the public card. It exposes only a train split in the documented loader and gives no license or speaker-separated evaluation protocol. | Do not accept conditions or access files. Reconsider only if terms and a usable authorized evaluation split become public. |
| SpeechDataAI Vietnamese conversational speech | The card describes spontaneous dual-channel conversation with human-verified transcripts and speaker metadata. | Commercial license; audio is not hosted publicly. The card lists a price of USD 65 per hour and requires contacting the seller. | Not accessible for this project. No purchase or contact. |

## Conclusion

No newly surfaced source clears the current requirement for directly authorized, human-reference, speaker/source-disjoint evaluation. DongLaoAudio-Vi-5000h is a possible synthetic diagnostic only after text-rights clarification; Bud500 lacks source-level rights/split documentation; VietSpeech is gated; and SpeechDataAI is commercial. Keep candidate 0008 provisional and continue searching for an openly documented natural-speech source. No third-party data were accessed.

## Sources

- [DongLaoAudio-Vi-5000h dataset card](https://huggingface.co/datasets/DongLao/DongLaoAudio-Vi-5000h/blob/main/README_en.md)
- [Bud500 dataset card](https://huggingface.co/datasets/linhtran92/viet_bud500)
- [VietSpeech dataset card](https://huggingface.co/datasets/NhutP/VietSpeech)
- [SpeechDataAI Vietnamese conversational speech card](https://huggingface.co/datasets/SpeechDataAI/vietnamese-conversational-speech/blob/main/README.md)
