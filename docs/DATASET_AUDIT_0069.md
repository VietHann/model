# Dataset source audit 0069: newly surfaced Vietnamese speech releases

**Review date:** 2026-11-29  
**Scope:** Public dataset cards and papers only. No gated files or audio were accessed.

| Source | Public evidence | Assessment |
|---|---|---|
| `SalmonAI123/yt2026_batch03_10kh` | The card describes about 13,205 hours of 2026 YouTube audio from 702 channels, but explicitly says there are no transcripts. It requires accepting conditions to access files; the listed terms are research-only, prohibit redistribution, and leave rights with the original publishers. | Not an ASR evaluation set: no references, no speaker identities, and no clear blanket audio license. Do not accept the access gate or use it for model evaluation. |
| `davidai-labs/DAI-ASR-I18N` | The current public card describes roughly two hours per language, including Vietnamese, of channel-separated spontaneous conversation with human-verified speaker-attributed transcripts and stable pseudonymous speaker IDs. Access uses a custom DUA and gated request; the card prohibits all training, fine-tuning, and optimization, and restricts redistribution. | Strong technical fit for a frozen-model diagnostic, but no public license. Do not request or accept gated terms in this project. Any future access would need an appropriately authorized agreement and must remain evaluation-only. This source was already flagged in audit 0041; this review confirms the current gate rather than clearing it. |
| `speechcolab/gigaspeech2-test` | The official project describes an approximately 11-hour Vietnamese test set with professional human annotation. The public card shows an Apache-2.0 badge, while the project’s own terms and source description concern YouTube audio the authors do not own. | Already screened in audit 0041. The badge alone does not resolve rights in source recordings or the stated non-commercial research and researcher-responsibility terms. No download or re-evaluation. |

No candidate was evaluated and no weights changed. None of these sources currently clears the requirements for this project: usable human references, clear permission for the intended evaluation, and documented speaker/source grouping. Continue with existing authorized evidence while looking for a directly licensed, ungated natural-speech test release.

## Sources

- [SalmonAI123 corpus card](https://huggingface.co/datasets/SalmonAI123/yt2026_batch03_10kh)
- [DAI-ASR-I18N corpus card](https://huggingface.co/datasets/davidai-labs/DAI-ASR-I18N)
- [GigaSpeech 2 official repository](https://github.com/SpeechColab/GigaSpeech2)
- [GigaSpeech 2 official test release](https://huggingface.co/datasets/speechcolab/gigaspeech2-test)
- [Prior source audit 0041](DATASET_AUDIT_0041.md)
