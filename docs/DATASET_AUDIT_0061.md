# Dataset source audit 0061: new conversational and nonverbal leads

**Review date:** 2026-11-29  
**Purpose:** Screen newly surfaced Vietnamese conversational speech sources for a lawful, human-reference, speaker-aware evaluation of frozen candidate 0008.  
**Handling:** Reviewed public dataset cards, official task pages, and a conference paper only. No audio or dataset files were downloaded or played, no gated terms were accepted, and no provider or organizer was contacted.

## Candidate screening

| Source | Publicly documented fit | Unresolved conditions | Decision |
|---|---|---|---|
| ViNonverbal | A 2026 conference paper describes about 10 hours of in-the-wild Vietnamese dialogue, 4,693 segments with pseudo-labels, and a 500-sample manually annotated benchmark. It reports speaker-aware diarization, but the benchmark is relevant to conversational and nonverbal speech. | The paper describes source audio from YouTube movie dialogue. It does not state an audio/data license or establish rights to redistribute/evaluate the source recordings. The public showcase is not an explicit license or pinned release record. It does not document that its 500-item benchmark is split or sampled to prevent speaker/source overlap with model development data. | Promising lead, not cleared. Do not download or score until an authorized release, exact benchmark version, source rights, transcript protocol, and speaker/source split are documented. The pseudo-labeled 4,693-item set is not independent human-reference evidence. |
| VLSP 2026 ViNV-TTS | The official task page describes multi-speaker Vietnamese conversational clips from podcasts and talk shows, speaker IDs, inline nonverbal annotations, and public train/dev and public test portions. | The page gives no dataset license, corpus size, human verification protocol for lexical transcripts, or pinned download location. The general VLSP resources page says access requires a signed user agreement. Source media rights are not described. | Potentially useful later, but not cleared. Do not submit an access request or sign terms. Reassess only when public terms, source rights, and a usable held-out speaker/source protocol are available. |
| SpeechData.ai Vietnamese conversational corpus | Vendor card claims 2,000 hours of spontaneous two-person conversation, 200 speakers, dual-channel audio, human-verified aligned transcripts, speaker metadata, and commercial evaluation rights. | Audio is not publicly hosted; access is by sample/quote request. The listing prices data at $65/hour. The actual contract, license scope, dataset split, and exact speaker/source evaluation protocol are not publicly inspectable. This is a paid commercial source, not an open research corpus. | Strong fit on paper, but not actionable for this project without a substantial purchase and contract review. No contact or purchase was made. |
| DongLaoAudio-Vi-5000h | Public card states Apache-2.0, speaker-disjoint validation/test sets, and about 5,052 hours. | The corpus is machine-generated TTS, not natural human speech. The card says its text comes from filtered Vietnamese news and explicitly notes Apache-2.0 does not itself clear third-party text rights. Synthetic speech cannot answer the current natural-speech generalization question. | Do not use as evidence for conversational or human-speech robustness. It could support a separately defined synthetic-speech stress study after text provenance is resolved; that is not the present priority. |

## Conclusion

No newly reviewed source clears the current evaluation bar. ViNonverbal is the best research lead because it describes a small manually annotated in-the-wild benchmark, but rights and speaker/source independence are unresolved. ViNV-TTS appears to provide a test split and speaker IDs, but access is agreement-gated and source-media rights remain unclear. The commercial corpus is expensive and not publicly inspectable. DongLao is synthetic and does not address the natural-speech gap.

Keep candidate 0008 provisional. Continue using only already authorized data unless a source publishes clear rights, a fixed human-reference cohort, and speaker/source grouping. Do not register or run a new comparison based on these leads.

## Sources

- [ViNonverbal 2026 paper](https://v-nhandt21.github.io/files/apsipa-2026-vi-nonverbal-paper.pdf)
- [ViNonverbal paper summary and demo link](https://v-nhandt21.github.io/publication/2026-vi-nonverbal)
- [Official VLSP 2026 ViNV-TTS task page](https://vlsp.org.vn/vlsp2026/eval/vinvtts)
- [VLSP dataset access instructions](https://vlsp.org.vn/resources)
- [SpeechData.ai Vietnamese conversational dataset card](https://huggingface.co/datasets/SpeechDataAI/vietnamese-conversational-speech)
- [DongLaoAudio-Vi-5000h dataset card](https://huggingface.co/datasets/DongLao/DongLaoAudio-Vi-5000h)
