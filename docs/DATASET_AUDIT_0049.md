# Dataset source audit 0049: ViVoice-34

**Review date:** 2026-11-29  
**Purpose:** Screen a newly listed multi-province Vietnamese speech release for ASR evaluation suitability.  
**Handling:** Reviewed only public dataset documentation and metadata files. No audio or transcript table was downloaded; no inference was run.

## Candidate screening

| Source | Evidence of fit | Unresolved access/evaluation conditions | Decision |
|---|---|---|---|
| `anonymous-vivoice34/ViVoice34` | The Hugging Face card describes Vietnamese audio and transcripts with anonymized speaker IDs, province, gender, age group, duration, and topic/source code. The preview page reports 381 rows and says it is a preview subset. The repository contains a 29.5 GB package, but its relationship to the preview rows is not documented clearly. | The license is inconsistent across the same release: the card says CC-BY-4.0, while its Croissant metadata says Apache-2.0. That metadata also lists source corpora under CC-BY-NC 4.0 and CC-BY-NC-ND 4.0, alongside a custom-recorded component and 500 synthetic speakers. No row-level source attribution, component-level rights mapping, or handling rule for synthetic speech is documented on the reviewed page. The dataset builder exposes only a `train` split, so it provides no untouched evaluation split. The preview includes an `Adolescent` age-group value; no audio was accessed. | Do not download, evaluate, or redistribute while the license and source provenance conflict remains unresolved. Do not treat the single train split or a dataset-level license badge as proof of independent human-reference test rights. Reconsider only after the publisher documents component-level rights, filtering of synthetic rows, transcript provenance, and a defensible held-out speaker/source split. |
| `anonymous-vivoice34/Representative_Samples` | The card reports audio in train/validation folders organized by speaker and a CC-BY-4.0 badge. | It describes speaker-recognition samples, not transcript-bearing ASR evaluation data; the viewer is unavailable and the reviewed card does not identify audio provenance or human reference text. | Not suitable for ASR accuracy evaluation on the available documentation. No data were accessed. |

## Conclusion and next action

ViVoice-34 appears promising for regional ASR analysis on paper, but the public release metadata conflicts about both licensing and composition. In particular, CC-BY-4.0 on the card does not resolve the more restrictive source licenses listed in its own provenance metadata. The release also combines custom recordings, source datasets, and synthetic speakers without a documented row-level evaluation subset. Keep this as a lead for a future documentation-only follow-up; do not access its audio until the publisher resolves these issues and documents a usable speaker-disjoint human-reference split.

## Sources

- [ViVoice-34 dataset card](https://huggingface.co/datasets/anonymous-vivoice34/ViVoice34)
- [ViVoice-34 repository files and package size](https://huggingface.co/datasets/anonymous-vivoice34/ViVoice34/tree/main)
- [ViVoice-34 Croissant metadata](https://huggingface.co/datasets/anonymous-vivoice34/ViVoice34/blob/main/croissant_rai_ViVoice34.json)
- [ViVoice-34 dataset builder and train-only split](https://huggingface.co/datasets/anonymous-vivoice34/ViVoice34/blob/main/vivoice34.py)
- [Representative_Samples dataset card](https://huggingface.co/datasets/anonymous-vivoice34/Representative_Samples)
