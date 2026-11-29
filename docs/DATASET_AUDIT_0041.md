# Dataset source audit (0041)

Audit date: 2026-11-29. This is a source and access review only; no dataset files were downloaded and no new split was evaluated. The public leaderboard viewer showed previews from the FLEURS test split already evaluated in 0040; those rows were not used for analysis. This audit does not change candidate 0008.

## Findings

| Candidate source | What the source currently says | Decision |
|---|---|---|
| Mozilla Common Voice Vietnamese | Mozilla Data Collective lists Common Voice Scripted Speech 27.0 Vietnamese as CC0-1.0, about 462 MB. Mozilla's terms say datasets are available exclusively through Mozilla Data Collective and ask users not to post, distribute, or mirror a Common Voice dataset elsewhere. The current terms also specify account/participation conditions. | Potential future read-speech source, but use only through the official Data Collective under its current access terms. Do not use third-party Hugging Face mirrors. No data accessed in this audit. |
| `zohuyhieuzo03/open-asr-leaderboard-vietnamese` | The card's `fleurs_vi` config is the same 857-row FLEURS vi_vn test split used in experiment 0040. Its `mcv_vi` config is Common Voice 22.0 from a third-party mirror. | `fleurs_vi` is a duplicate of a spent test; `mcv_vi` is a rehosted Common Voice version. Do not treat either as a fresh source. |
| `SpeechDataAI/vietnamese-conversational-speech` | Dataset card describes 2,000 hours of spontaneous, two-person Vietnamese conversation, 200 speakers, human-verified transcripts, commercial terms, and a listed price of $65/hour. The audio is not hosted on Hugging Face; samples are available by request. | Strong domain fit on paper, but paid access and license details need to be reviewed before use. No purchase or contact initiated. |
| `davidai-labs/DAI-ASR-I18N` | Card describes about two public evaluation hours per language including Vietnamese, unscripted two-speaker conversations, separate channels, human-verified speaker-attributed transcripts, and stable pseudonymous speaker IDs. Access is gated by a custom evaluation-only DUA; the full agreement requires authorized access to read. | Strongest conversational benchmark candidate. Do not request access or accept terms here. Future use must be under an authorized agreement, evaluation only, with no training or redistribution; retain aggregate metrics only. |
| `speechcolab/gigaspeech2-test` | Official card says Vietnamese public test has 11 hours and professional human annotations. Audio is sourced from YouTube; SpeechColab says it does not own the underlying audio copyrights. Terms restrict use to non-commercial research/education and include researcher responsibility/indemnity. | Potential large conversational test, but the access terms and source rights require an authorized adult/institutional review. No request, acceptance, or download made. |
| `thivux/phoaudiobook` | Card describes a speaker-disjoint unseen-speaker test (0.4 hours / 20 unseen speakers) for a research/education-only Vietnamese audiobook dataset. It is gated by a user agreement that prohibits redistribution and requires paper citation. | Potential additional read-speech evaluation if access is already authorized; lower priority than a conversational test and speaker/source overlap with Gipformer pretraining is unknown. No access request or download made. |
| `NhutP/VietSpeech` | Card describes 1,100+ hours from social sources, tags Apache-2.0, and gates files behind sharing Hugging Face account information. The card does not document a held-out evaluation split, speaker IDs, or item-level source rights/provenance. | Not ready for an independent test. Access is gated and the card lacks the split and speaker provenance required for clustered evaluation. Do not download pending clarification. |
| `linhtran92/viet_bud500` | Card describes approximately 500 hours with podcast/travel/book/food domains and regional accents, plus 7,500 test rows (~5.46 hours). Files require agreeing to share Hugging Face account information. The dataset metadata tags CC-BY-NC-SA-4.0, while the card's license text reproduces Apache-2.0 language and separately warns that copyrighted material may be included inadvertently. | Do not download or evaluate until dataset-level rights, test provenance, and consent/terms are clarified by the maintainers. The current public card is internally inconsistent. |
| `fsicoli/common_voice_22_0` | Third-party Common Voice 22.0 mirror tagged CC0-1.0. Mozilla's current terms say access should take place only through Mozilla Data Collective and ask users not to mirror or distribute Common Voice data elsewhere. | Do not use the mirror, even though its card says CC0. A license label does not override the source's access and stewardship terms. |

## Next valid evidence path

Current public sources reviewed here do not provide a clearly accessible, fresh, human-labeled, speaker-clustered Vietnamese conversational test set ready for this run. Future evaluation should use a dataset obtained directly under its applicable terms, with documented transcript quality, split provenance, and speaker IDs when available. A user-provided corpus can be evaluated locally if the user confirms they have rights to use it for this research. Do not reuse any already-spent test set for tuning.

## Sources

- [Mozilla Common Voice Vietnamese dataset page](https://commonvoice.mozilla.org/vi/datasets)
- [Mozilla Common Voice legal terms](https://commonvoice.mozilla.org/terms/en.html)
- [Mozilla Common Voice dataset documentation](https://common-voice.github.io/common-voice-docs/en/datasets/)
- [Vietnamese Open ASR leaderboard dataset card](https://huggingface.co/datasets/zohuyhieuzo03/open-asr-leaderboard-vietnamese)
- [SpeechDataAI Vietnamese conversational dataset card](https://huggingface.co/datasets/SpeechDataAI/vietnamese-conversational-speech)
- [VietSpeech dataset card](https://huggingface.co/datasets/NhutP/VietSpeech)
- [Bud500 dataset card](https://huggingface.co/datasets/linhtran92/viet_bud500)
- [Common Voice 22.0 mirror card](https://huggingface.co/datasets/fsicoli/common_voice_22_0)

## Follow-up: strongest gated conversational candidate

`davidai-labs/DAI-ASR-I18N` is the strongest new-domain candidate found so far. Its card describes an evaluation-only multilingual benchmark with Vietnamese included, about two public evaluation hours per language, channel-separated unscripted two-person conversations, human-verified speaker-attributed transcripts, and a separate private held-out set. It gates the data under a custom Data Use Agreement: the card permits evaluation and non-commercial research, while prohibiting model training/optimization, re-identification, and redistribution. The public card exposes required account fields and the agreement, but opening the agreement text itself requires authorization.

No access request, agreement acceptance, or download was made. The public card is not a substitute for reviewing and accepting the full agreement. If a properly authorized local copy becomes available, the next study should freeze candidate 0008, use only the Vietnamese public evaluation split, score each speaker channel against its attributed transcript, retain only aggregate metrics, and never use the data to update weights. Record the dataset's exact commit SHA and its own benchmark normalization/scoring rules before download or inference. If those rules cannot be reproduced from the released scorer, stop before inference.

The official VLSP resource page is another possible route, but it requires completing, signing, and emailing a data-use form; no form was sent and no data were accessed.

- [DAI-ASR-I18N dataset card](https://huggingface.co/datasets/davidai-labs/DAI-ASR-I18N)
- [GigaSpeech2 official test dataset card](https://huggingface.co/datasets/speechcolab/gigaspeech2-test)
- [PhoAudiobook dataset card](https://huggingface.co/datasets/thivux/phoaudiobook)
- [DAI-ASR-I18N evaluation/scoring code](https://github.com/withdavid-ai/dai-asr-i18n)
- [VLSP dataset access instructions](https://vlsp.org.vn/resources)
