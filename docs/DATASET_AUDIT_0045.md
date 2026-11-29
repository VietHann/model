# Dataset source audit 0045: Common Voice 27, LSVSC, PhoASR, and ViNV-TTS

**Review date:** 2026-11-29  
**Purpose:** Find an authorized, reproducible Vietnamese evaluation source that can add speaker-independent evidence beyond the completed read-speech and narrow-domain tests.  
**Handling:** Reviewed primary documentation and dataset cards only. No data were downloaded, no account or access request was submitted, and no inference was run.

## Candidate screening

| Source | Evidence of fit | Unresolved access/evaluation conditions | Decision |
|---|---|---|---|
| Mozilla Common Voice Scripted Speech 27.0 Vietnamese | Mozilla Data Collective currently lists the Vietnamese release as CC0-1.0 and about 462 MB. Mozilla's documentation states that official train/dev/test subsets are split so a speaker does not appear in more than one subset. This is the clearest currently documented speaker-disjoint public option found in this search. | Scripted read speech, not natural conversation. Downloads are now exclusive to Mozilla Data Collective and require following its current account/access terms. The release includes accumulated older contributions, and the model's pretraining exposure to Common Voice is unknown; this limits any independence claim. Do not attempt to identify speakers. | Best next read-speech option if accessed through the official Data Collective under its terms. Before inference, pin the exact release, inspect only its official manifest/split metadata, remove any known candidate-fit text overlap, and preregister a one-time comparison. Treat it as speaker-disjoint within the release, not necessarily unseen by model pretraining. |
| LSVSC | The 2024 paper describes about 100.5 hours of manually transcribed speech from varied internet sources, including news, healthcare, traffic, tourism, and other topics. It links an official Google Drive folder. A later Hugging Face copy labels itself an unofficial mirror, reports 56,823 rows, and advertises train/validation/test files. | The paper does not state a dataset license, stable speaker IDs, or a speaker-disjoint split protocol. It says the audio was collected by crawling internet sources. The mirror's CC BY label does not establish rights to the underlying recordings or resolve those provenance gaps. The mirror's metadata has demographic/dialect labels but no speaker ID feature. | Do not use the mirror or infer authorization from its license field. The paper's open-access statement and Drive link alone are insufficient to clear audio rights or support speaker-clustered evaluation. Revisit only if the authors provide explicit rights/provenance and a speaker-aware split. |
| PhoASR | Qualcomm's 2026 paper describes a carefully filtered 502.67-hour dataset assembled from 11 Vietnamese sources and source-level train/validation/test partitions. Its test portion totals 15.37 hours across eight components; the paper identifies LSVSC among those components. The released repository provides pipeline code and model weights. | The public repository does not release a unified PhoASR audio/transcript corpus. Component source rights and splits remain separate. Several components overlap sources/tests already used in this project (including FOSD, VIVOS, and ViMD); the Common Voice component may also overlap the model's unknown pretraining data. LSVSC lacks documented speaker IDs and rights. The paper's aggregate PhoASR test is therefore neither an independently available new corpus nor a clean new source for this project. | Do not reconstruct or score the aggregate PhoASR test as a fresh benchmark. Audit individual components only against their original source terms and provenance; do not reuse already-spent test splits. |
| VLSP ViNV-TTS 2026 | The task page describes conversational audio from podcasts/talk shows, speaker IDs, and public train/dev/test plus a private test with unseen speakers. It may be relevant to future conversational speech work. | This is a TTS challenge corpus, not an ASR evaluation release. The current page does not provide finalized corpus counts, download terms/license, or a clear public audio/transcript access path; its listed 2026 task dates have passed. The test design is for synthesis and includes non-verbal tags, so ASR scoring would need a separately justified lexical reference protocol. | Do not use for ASR evaluation unless organizers publish an explicit data license, stable release, and permitted ASR use. Do not infer permission from the word “public.” |

## Conclusion and next action

Common Voice 27 is the strongest immediate candidate for a clean speaker-disjoint comparison, but it is scripted read speech and cannot resolve the broader conversational/generalization question. Continue to use only the official Mozilla Data Collective route and follow its current access terms; no data access was attempted in this audit. If an authorized release becomes available in the research environment, pin its immutable version and preregister before reading test rows or running inference. Report the source-domain and pretraining-overlap limits explicitly. Keep candidate 0008 provisional.

LSVSC, PhoASR, and ViNV-TTS do not currently provide a sufficiently clear combination of corpus rights, speaker-aware ASR test design, and directly accessible released data for this experiment. Do not use unofficial mirrors as a rights substitute or treat a TTS test split as an ASR corpus.

## Sources

- [Mozilla Common Voice dataset access, license, and split documentation](https://common-voice.github.io/common-voice-docs/en/datasets/)
- [Mozilla Data Collective's current Common Voice 27.0 Vietnamese listing](https://commonvoice.mozilla.org/vmw/datasets)
- [Mozilla Common Voice terms](https://commonvoice.mozilla.org/terms/en.html)
- [LSVSC original paper and data availability statement](https://www.mdpi.com/2079-9292/13/5/977)
- [LSVSC unofficial mirror card](https://huggingface.co/datasets/doof-ferb/LSVSC)
- [PhoASR paper](https://aclanthology.org/2026.findings-eacl.345/)
- [Qualcomm PhoASR pipeline repository](https://github.com/qualcomm-ai-research/PhoASR)
- [VLSP ViNV-TTS task page](https://vlsp.org.vn/node/210)
