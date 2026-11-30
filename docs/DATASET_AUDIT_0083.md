# Dataset audit 0083 — refreshed conversational-source review

Date: 2026-11-30

## Question and scope

Recheck two public leads that could add conversational Vietnamese evidence: the current VietSuperSpeech release and the Humyn Labs Asian High-Fidelity ASR sample. This review used the papers, dataset cards, metadata previews, and repository revision identifiers only. No dataset archive, transcript file, or audio was downloaded or played; no account, access request, or contact was made.

## Findings

| Source | Evidence from current public records | Remaining limitation | Decision |
|---|---|---|---|
| [VietSuperSpeech](https://huggingface.co/datasets/thanhnew2001/VietSuperSpeech), revision `cbf624ae9b30e1c2793a27e95b262115c69601f3` | The paper describes 52,023 YouTube-derived conversational clips and explicitly says transcripts are Zipformer pseudo-labels. Its limitations section acknowledges label noise and says the work is intended for non-commercial research. | The current Hub card has no dataset YAML metadata and shows an MIT label, but the prose inventory says 32,267 rows while the viewer reports 67,405, and the paper reports 52,023. The available schema exposes a source video/file field but no speaker IDs; the paper says the split uses a fixed random seed, not a speaker-held-out protocol. The paper's fair-use statement does not establish rights for independent evaluation or redistribution of source media. This project already ran experiment 0037 against pseudo-labels from this pinned revision, so it is neither a new corpus nor a human-reference replication. | Do not reuse it as independent accuracy evidence or as a human-reference benchmark. Keep experiment 0037 explicitly labeled as pseudo-reference agreement only. |
| [Humyn Labs Asian High-Fidelity ASR](https://huggingface.co/datasets/humyn-labs/Asian-High-Fidelity-ASR-Dataset), revision `9d640c7c6a94cd21641d0934591da7870e00c9b5` | The current card declares CC BY 4.0, describes natural conversation and manual transcription reviewed by native speakers, and shows a public preview with three Vietnamese rows containing multi-speaker transcripts. The card lists 242 total rows across four languages and a total hosted size of 1.9 GB. | The public preview does not establish the full Vietnamese row count or a speaker-disjoint design. The card does not provide stable speaker identities across recordings, and the 242-row total is across multiple languages. A metadata-only dataset-viewer request failed because its Parquet scan exceeded the service limit, so the Vietnamese inventory could not be independently enumerated without downloading shards. | Better as a possible small conversational pilot than audit 0058 could establish, but not enough documented evidence for a speaker-clustered candidate decision. Do not download or evaluate until a metadata-only Vietnamese inventory and source/consent details can be established. |

## Recommendation

Neither source supplies new, defensible speaker-independent human-reference evidence for candidate selection today. VietSuperSpeech's prior comparison remains useful only as a model-to-model pseudo-label agreement result. Humyn merits a metadata-only follow-up if a reliable per-language inventory becomes available; it should not be represented as a broad benchmark based on the current three-row Vietnamese preview. Keep the immutable parent as default and candidate 0064 provisional. No model weights changed and no experiment was registered.

## Primary references

- [VietSuperSpeech paper](https://arxiv.org/abs/2603.01894)
- [VietSuperSpeech Hugging Face dataset card](https://huggingface.co/datasets/thanhnew2001/VietSuperSpeech)
- [Humyn Labs Asian High-Fidelity ASR dataset card](https://huggingface.co/datasets/humyn-labs/Asian-High-Fidelity-ASR-Dataset)
