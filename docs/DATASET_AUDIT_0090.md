# Dataset audit 0090: ViVoice-34 preview

Date: 2026-11-30

## Question

Does the newly surfaced ViVoice-34 release provide a usable, rights-cleared speaker-disjoint Vietnamese ASR cohort?

## Findings

The [Hugging Face dataset card](https://huggingface.co/datasets/anonymous-vivoice34/ViVoice34) presents ViVoice-34 as a Vietnamese speech resource under CC BY 4.0 and exposes a 381-row `train` preview with transcript, anonymized speaker ID, province, gender, age group, duration, and topic/source code. The viewer summary shows 22 province values and 57 distinct transcript values in the preview. The repository also contains a 29.5 GB `ViVoice34_figshare_package.zip`; its full contents were not downloaded or inspected. The card says its repository contains a preview subset, so the 381 rows should not be treated as the size or composition of the full package.

The repository's [Croissant metadata](https://huggingface.co/datasets/anonymous-vivoice34/ViVoice34/blob/33abe1f/croissant_rai_ViVoice34.json) conflicts with the card: its `license` field says Apache-2.0, while the card says CC BY 4.0. More importantly, the same metadata describes an aggregate of VoxVietnam, ViMD, ViSEC, and VietMed, plus new crowd-sourced recordings and 500 synthetic speakers. It names VoxVietnam as CC BY-NC 4.0 and ViMD as CC BY-NC-ND 4.0; the [VoxVietnam source card](https://huggingface.co/datasets/hustep-lab/VoxVietnam-Dataset) and [ViMD source card](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) independently show those terms. The metadata does not explain how source-specific terms are carried through the combined package, identify which files derive from which source, or clarify rights for its generated speech. A blanket CC BY card alone does not resolve those lineage questions.

The metadata further says the collection combines public web videos, custom recordings, and commercial TTS-generated speakers. That mixture is not a clean natural-conversation cohort, and source-level transcript/audio pairing and speaker provenance are not sufficiently established for this project's evaluation. No paper or named institutional data owner is cited in the card; the listed citation points back to the same Hugging Face dataset.

## Decision

Do not download, extract, score, or use ViVoice-34 for model selection. Keep it as an uncleared lead. Reconsider only after the maintainer supplies a file-level source/rights map, resolves the CC BY versus Apache-2.0 metadata conflict, documents authorization for each derived and synthetic component, and identifies a natural human-speech subset with checked references and source/speaker-held-out groups. Do not infer that a platform badge establishes rights for every upstream component.

No audio, archive, or transcript file was downloaded; review was limited to public dataset-card and metadata pages. The parent model remains default and candidate 0064 remains provisional.
