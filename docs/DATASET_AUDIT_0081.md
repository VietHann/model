# Dataset audit 0081 — DataHive conversations and IARPA Babel Vietnamese

Date: 2026-11-30

## Question and scope

Screen two newly surfaced sources for an ASR diagnostic on spontaneous or telephone Vietnamese. This was a review of dataset-owner and catalog metadata only. No audio, transcripts, or dataset archives were downloaded or played; no application or contact was sent.

## Findings

| Source | Useful evidence | Limitation | Decision |
|---|---|---|---|
| [DataHive Multilingual Conversations sample](https://huggingface.co/datasets/datahiveai/multilingual-conversations-sample) | The creator describes unscripted calls between people who know each other, explicit participant consent, CC BY 4.0, separate caller/callee channels, and metadata about overlap and turn-taking. The sample contains 85 conversations in five languages. The dataset viewer lists eight Vietnamese conversations, about 3.45 hours total. | The creator explicitly says transcripts are not included. The preview has no stable speaker IDs and repeat speakers are only said to be limited. Therefore this sample cannot support a human-reference WER/CER evaluation or a speaker-cluster interval. | Not usable for the current ASR accuracy question. It could support a separate acoustic/turn-taking study, but that would not measure recognition accuracy. |
| [IARPA Babel Vietnamese, LDC2017S01](https://catalog.ldc.upenn.edu/LDC2017S01) | LDC describes about 201 hours of Vietnamese conversational and scripted telephone speech with transcripts, covering North, North-Central, Central, and Southern dialect regions. Audio is 8 kHz A-law. | This is distributed by LDC under specific member/non-member agreements, the catalog lists applicable fees, and the agreement requires a signed authorized user and prohibits redistribution. It is not a no-cost open corpus. The parent model's pretraining overlap is also unknown. | Strong technical fit, but do not acquire or use without an authorized LDC agreement and an appropriate research sponsor. No agreement was signed and no data were requested. |

## Recommendation

Neither source changes the current model decision. DataHive's sample is open but lacks reference transcripts; Babel has the labels and telephone domain but access is restricted and may involve fees and a signed institutional agreement. Keep the immutable parent as default and candidate 0064 provisional. Continue looking for an openly licensed Vietnamese speech evaluation set that includes authorized reference transcripts and stable speaker/source groups.

## Primary references

- [DataHive dataset card](https://huggingface.co/datasets/datahiveai/multilingual-conversations-sample)
- [IARPA Babel Vietnamese catalog record](https://catalog.ldc.upenn.edu/LDC2017S01)
- [IARPA Babel Vietnamese for-profit member agreement](https://catalog.ldc.upenn.edu/license/iarpa-babel-vietnamese-agreement-for-profit.pdf)
- [LDC data scholarship program](https://www.ldc.upenn.edu/language-resources/data/data-scholarships)
