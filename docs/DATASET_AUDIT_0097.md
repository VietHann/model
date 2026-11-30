# Dataset audit 0097: Vietnamese Speech Web Crawl

Date: 2026-11-30  
Status: not cleared for ASR evaluation; source-level rights and transcript validity are unresolved

## Findings

The [Hugging Face card](https://huggingface.co/datasets/Leo-Nguyen/vi-speech-crawl) describes 25,251 original audio files from 44 public sources, totaling about 5,311 hours. It reports text for 10,180 files, but the `text_kind` field covers scripts, accompanying articles, book text, publisher captions, and course stenography. The card says the text is not aligned or verified; only some kinds are close to what was spoken. It also warns that some captions may be translations, language is not checked item by item, and duplicate recordings may appear across sources. Every subset is a `train` split, with no speaker IDs or held-out evaluation groups.

The dataset's Hub license tag is `original-publishers-rights`. The card says rights remain with publishers, grants no license, and directs users to check each source's terms. This does not establish permission to download, retain, or evaluate the audio and text as a pooled corpus. The card also says the crawl and packing scripts were not published, and the source labels were not reviewed.

The four-row `academic` subset is a possible small natural-speech lead, but it does not resolve these issues. Its sources include interviews from the COSV Vietnamese spontaneous-speech corpus and a Pangloss archive. The [COSV site](https://cosv.ortolang.fr/) describes the material as freely consultable for scientific research; its [corpus page](https://cosv.ortolang.fr/le-corpus/) reports manually transcribed interviews and detailed participant metadata. No explicit audio/transcript license or model-evaluation permission was identified on the reviewed pages. The public pages expose identifying interview and participant information, so this is privacy-sensitive material and should not be copied into a project corpus without clear authorization and safeguards. No audio or transcript was downloaded.

## Decision

Do not use the aggregated web crawl for model training or evaluation under its current terms. It cannot serve as a reference-based benchmark because most text is not a verified transcript, and it has no speaker-disjoint split. Keep the COSV/Pangloss academic subset as a source-level lead only; require documented reuse rights, privacy/consent basis, and stable speaker/source grouping before any access. The Hub card and its public preview were reviewed, but no dataset files or audio were downloaded.

## Sources

- [Vietnamese Speech Web Crawl Hub card, schema, provenance, and limitations](https://huggingface.co/datasets/Leo-Nguyen/vi-speech-crawl).
- [COSV official site](https://cosv.ortolang.fr/), which describes free consultation for scientific research.
- [COSV corpus description](https://cosv.ortolang.fr/le-corpus/), which describes its interviews and manually produced transcripts.
- [COSV project presentation](https://cosv.ortolang.fr/presentation/), which describes the spontaneous interview collection.
