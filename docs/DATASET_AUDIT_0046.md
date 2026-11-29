# Dataset source audit 0046: VN-SLU and Tatoeba

**Review date:** 2026-11-29  
**Purpose:** Identify an authorized Vietnamese speech source with a usable speaker-independent evaluation design.  
**Handling:** Reviewed the original paper/repository and Tatoeba's official documentation and statistics. No dataset audio or transcript exports were downloaded; no access request was submitted; no inference was run.

## Candidate screening

| Source | Evidence of fit | Unresolved access/evaluation conditions | Decision |
|---|---|---|---|
| VN-SLU | The Interspeech 2024 paper reports 17,321 utterances from 240 speakers (20.7 hours). The described split has 14,867 training utterances from 172 speakers and 2,454 test utterances from 68 different speakers (3.36 hours). The task covers smart-home and virtual-assistant commands. | The paper and linked repository provide a Google Drive distribution route but no explicit dataset license or terms granting local ASR evaluation. The paper also describes a planned re-sampling using speaker/value constraints, so the split/version needs pinning and confirmation. | Strong technical fit for a narrow-domain speaker-independent check, but do not access or score until the authors publish/confirm permission, applicable terms, and a stable split/version. |
| Tatoeba Vietnamese audio | The official language statistics report 33,343 Vietnamese sentences. Tatoeba's official downloads include sentence/audio metadata, and its usage guide describes how to retrieve audio. This could support a small, reproducible read-speech diagnostic if enough permitted recordings exist. | Sentence count is not audio count. Each recording's license is chosen by its contributor; the official guide says to verify the contributor's audio license, and that an empty license means no reuse outside Tatoeba. The docs do not establish that uploader identity equals speaker identity, so contributor-based grouping cannot currently support a speaker-disjoint claim. Sentence quality and reading style also need review. | Do not build a benchmark yet. First establish available Vietnamese audio counts by license, confirm the exact reuse conditions and attribution format, and determine whether any defensible speaker identity metadata exists. Otherwise it can only be considered a per-recording licensed read-speech diagnostic, with no speaker-independence claim. |

## Conclusion and next action

Neither source is cleared for an experiment yet. VN-SLU is the more promising candidate for a speaker-independent diagnostic if the authors confirm permission and a stable release. Tatoeba has transparent per-recording license metadata, but licensing alone does not establish speaker provenance or a useful Vietnamese audio sample size. No data were accessed in this audit.

Keep candidate 0008 provisional. Continue with a source where permission, stable version, transcript quality, and speaker/source grouping can all be documented before preregistering any evaluation. Do not use contributor usernames as speaker IDs without source documentation that supports that interpretation.

## Sources

- [VN-SLU Interspeech 2024 paper](https://www.isca-archive.org/interspeech_2024/tran24b_interspeech.pdf)
- [VN-SLU official repository and linked distribution](https://github.com/tuyen-tran1/VN-SLU)
- [Tatoeba: using the corpus and audio-license guidance](https://en.wiki.tatoeba.org/articles/show/using-the-tatoeba-corpus)
- [Tatoeba official downloads and audio licensing notes](https://tatoeba.org/en/downloads)
- [Tatoeba official language statistics](https://tatoeba.org/en/stats/sentences_by_language)
- [Tatoeba official audio index](https://tatoeba.org/en/audio/index)
