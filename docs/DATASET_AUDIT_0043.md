# Dataset source audit 0043: VietPrism, CanVEC, and OpenBibleTTS

**Review date:** 2026-11-29
**Purpose:** Find a Vietnamese speech source with natural speech, speaker identities, transcript references, and a clearly authorized unused evaluation split for frozen candidate 0008.
**Handling:** Public descriptions and access instructions only. No audio or transcript corpus was downloaded, no access form was submitted, and no model inference was run.

## Candidate screening

| Source | Evidence of fit | Unresolved access/evaluation conditions | Decision |
|---|---|---|---|
| VietPrism | Its 2026 preprint describes 993.4 hours of bona fide speech, 403,941 utterances, 1,262 manually verified speakers, five dialect groups, transcripts, and Vietnamese-English code-switching. This is the strongest technical fit found so far for broad-domain, speaker-aware Vietnamese ASR evaluation. | The paper calls the corpus open but does not identify a dataset repository, downloadable release, data license, or a held-out ASR test protocol. Its audio was collected from public YouTube videos; original-media and redistribution rights need clear resolution. The described transcript pipeline uses Gemini for initial transcripts/diarization, manual correction for a subset of timestamp disagreements, then LLM filtering; this needs a task-specific quality and reference audit before treating labels as verified ASR ground truth. | Do not download, reconstruct, or evaluate yet. Revisit only when an official release provides explicit access terms, source-media rights, a stable version, split/speaker provenance, and sufficient transcript-quality documentation. |
| CanVEC | The original LREC paper describes about 10 hours of natural Vietnamese-English speech from 45 bilingual speakers, with transcriptions and code-switch annotation. This could probe natural speech and English insertions that read-speech tests miss. | The maintainers' current repository says recordings are being anonymized and directs access requests to a form. The repository contains a sample text but no audio release, license terms for the recordings, versioned test split, or reproducible ASR scoring protocol. The corpus was built for sociolinguistic research, so its clauses and mixed-language references need to be checked for compatibility with this ASR comparison. | Promising if access and research permissions are clarified. Do not submit the form or use the sample text as a substitute for audio-level evaluation. |
| OpenBibleTTS Vietnamese (author release) | The 2026 paper says processed data are released under CC BY-SA 4.0 and describes a multi-speaker train/test setup. The authors' Hugging Face repo has a pinned Vietnamese test split and transcript/audio metadata. | The exact author release at revision `7fbf0a1fea60bea76dc93a9f82156fdda2ddcac7` reports 1,523 test verses, with two diarization-generated speaker IDs (1,459/64); both IDs also occur in train (6,924/312). It is a verse-held-out split, not speaker-disjoint evidence. The test is strongly dominated by one narrator and consists of biblical read speech. A separate `multilingual-tts/open-bible` release has a different row count and only one published split; do not mix the two releases. | Suitable only for a preregistered, aggregate-only read-speech diagnostic on the exact author test split. Report point estimates and cluster counts, with no speaker bootstrap or generalization claim. |

## Conclusion and next action

VietPrism and CanVEC are not cleared for the planned model comparison. VietPrism has strong reported scale and speaker metadata, but the primary paper does not provide enough release, rights, or split information to authorize a reproducible evaluation. CanVEC's paper describes research availability, while the maintainers' current repository makes access conditional on contacting them; do not infer that a research-purpose statement by itself grants access to the recordings. OpenBibleTTS is directly available under the source's stated CC BY-SA 4.0 terms and has an official test split, but the exact author release has only two diarization speaker IDs that overlap the training split. It can support a limited held-out-verse diagnostic only, not speaker-level evidence. No access agreement or contact was sent.

Experiment 0044 was preregistered before test audio/transcript rows were read, then completed once on the exact author release and its full test split. It is a narrow held-out-verse diagnostic only; the 2-speaker overlap and imbalance prevent a speaker-independent claim. Future evaluation should continue to prioritize sources with larger speaker-disjoint test data. Do not tune on any test split.

## Sources

- [VietPrism preprint (arXiv:2609.30005)](https://arxiv.org/abs/2609.30005)
- [CanVEC original LREC 2020 paper](https://aclanthology.org/2020.lrec-1.507/)
- [CanVEC maintainer repository and current access instructions](https://github.com/Bak3rLi/CanVEC)
- [OpenBibleTTS paper and licensing statement](https://arxiv.org/abs/2606.09553)
- [OpenBibleTTS author dataset release](https://huggingface.co/datasets/davidguzmanr/open-bible-resources)
- [OpenBibleTTS dataset statistics API](https://datasets-server.huggingface.co/statistics?dataset=davidguzmanr%2Fopen-bible-resources&config=Vietnamese&split=test)
- [Open Bible resource-processing repository](https://github.com/davidguzmanr/open-bible-resources)
