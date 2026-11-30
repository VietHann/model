# Dataset lead audit 0084: newly surfaced Vietnamese conversational speech

Date: 2026-11-30

## Question

Did the current search surface a directly usable, clearly authorized conversational Vietnamese corpus for independent ASR evaluation?

## Findings

The search surfaced the SpeechData.ai Vietnamese Conversational Speech Dataset. Its Hugging Face card says it contains 2,000 hours of spontaneous two-person Vietnamese conversation, dual-channel audio, time-aligned human-verified transcripts, speaker metadata, and a commercial license. The card also explicitly says the audio is not hosted there and that samples are supplied on request. The vendor page quotes US$65 per hour and describes consent documentation. These are vendor claims, not independently verified provenance evidence.

This is a plausible future evaluation source if the owner supplies sample audio, references, speaker/source grouping metadata, and written terms that authorize this project's intended evaluation and result publication. It is not currently accessible as a public corpus, and no sample was requested or downloaded. A commercial offer is not equivalent to a research-use grant; do not access or score it until written terms are confirmed.

Other surfaced leads do not clear the same bar. Nexdata's 711-hour spontaneous speech listing is explicitly commercial. CALLFRIEND Vietnamese is a licensed LDC telephone corpus requiring an authorized-user agreement. Search snippets about Mozilla's new spontaneous-speech release did not establish a Vietnamese subset or its official terms, so it remains an unverified lead rather than evidence of an available corpus.

## Decision

No newly surfaced source is cleared for this experiment. Keep the parent checkpoint as default and candidate 0064 provisional. Do not tune either candidate on existing spent test splits. Next action, if pursuing this commercial lead, is to obtain the sample package and written evaluation/publication permission, then inspect its manifest for Vietnamese coverage, reference quality, source independence, and speaker-level grouping before preregistering any evaluation.

## Sources checked

- SpeechData.ai dataset card: https://huggingface.co/datasets/SpeechDataAI/vietnamese-conversational-speech
- Vendor specification and pricing: https://www.speechdata.ai/datasets/vietnamese
- Nexdata listing: https://github.com/Nexdata-AI/711-Hours-Vietnamese-Spontaneous-Speech-Data
- LDC CALLFRIEND Vietnamese catalog: https://catalog.ldc.upenn.edu/LDC96S60
- FOSD Mendeley record, surfaced as a control for open speech data: https://data.mendeley.com/datasets/k9sxg2twv4/4
