# Dataset audit 0105 — Shaip Vietnamese catalog

Date: 2026-11-30

## Scope

Metadata-only review of Shaip's public Vietnamese speech catalog and collection-services listing for possible independently held-out conversational ASR evaluation. No audio or transcript examples were accessed, no sample was requested, and no vendor contact was made.

## Findings

Shaip's [detailed Vietnamese catalog page](https://www.shaip.com/offerings/speech-data-catalog/vietnamese-dataset/) reports 577 h 51 m and 803+ speakers overall: 321 h 6 m / 314 speakers for general conversation and 256 h 45 m / 489 speakers for media data. A separate [Vietnamese catalog view](https://vi.shaip.com/offerings/speech-data-catalog/vietnamese-dataset/) advertises 7,700 hours in three listings (5,500 h general conversation, 1,000 h dual-channel general conversation, 1,200 h scripted monologue). The public pages do not explain this difference, so the inventories must not be combined.

Shaip's [speech-collection services page](https://www.shaip.com/offerings/speech-data-collection/) describes an 8 kHz, dual-channel Vietnamese general-conversation product as “unscripted, synthetic telephonic conversation” between agent and customer, with calls of 5–15 minutes. The adjacent `295` field is not defined. It is therefore unclear whether this offering is spontaneous recorded conversation or role-play/synthetic dialogue. Public pages do not document a held-out ASR test partition, speaker/session clusters, transcript QA protocol, Vietnamese-only test cluster count, or explicit terms for publishing aggregate ASR metrics.

## Decision

Commercial catalog lead only; not eligible as an independent test set on public evidence. A later eligible adult/institutional review would require a corrected, de-duplicated inventory, transcript QA and source/consent details, stable untouched test clusters, and written permission for evaluation and aggregate reporting. No inquiry or data access was initiated.

## Sources

- [Shaip Vietnamese speech dataset catalog](https://www.shaip.com/offerings/speech-data-catalog/vietnamese-dataset/)
- [Shaip Vietnamese catalog (Vietnamese-language page)](https://vi.shaip.com/offerings/speech-data-catalog/vietnamese-dataset/)
- [Shaip speech data collection services](https://www.shaip.com/offerings/speech-data-collection/)
