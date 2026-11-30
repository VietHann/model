# Dataset audit 0080 — VinBigdata–VLSP2020 100-hour speech corpus

Date: 2026-11-30

## Question and scope

Check whether the VinBigdata–VLSP2020 100-hour release can provide the next conversational Vietnamese diagnostic. This was a review of public descriptions and license metadata only. No archive, mirror shard, sample, transcript row, or audio was downloaded or opened.

## Source evidence

VinBigdata's own [release announcement](https://vinbigdata.com/en/news/vinbigdata-shares-100-hour-data-for-the-community) says it shared the corpus for the Vietnamese speech research community and links a public download. It describes 100 hours total: about 20 hours of prepared reading and about 80 hours of spontaneous speech crawled from open sources and manually transcribed, with stated 96% accuracy. The original announcement does not state a specific license, permitted downstream evaluation uses, a test split, or speaker/source metadata.

An [unofficial Hugging Face mirror](https://huggingface.co/datasets/doof-ferb/vlsp2020_vinai_100h) labels itself CC BY 4.0 and reports 56,427 rows, but its card explicitly identifies it as an unofficial mirror. An [Open Science Portal record](https://openscience.vn/chi-tiet-du-lieu/bo-du-lieu-giong-noi-tieng-viet-vinbigdata-vlsp2020-11618) labels a copy CC0, but identifies a third-party uploader rather than VinBigdata. These two different license labels are not evidence that the data owner granted those licenses. Neither is used here to determine the corpus license.

The official VLSP 2020 page says this corpus was prepared for ASR-T1 training. VLSP's ASR-T1 participant agreement imposes contest-specific restrictions, including research-only/non-commercial use and rules against additional data for the T1 competition. Those rules do not establish general permissions for a separate later evaluation, and the agreement is explicitly for ASR-T1. The [VLSP resource hub](https://vlsp.org.vn/resources) now says access requires a signed form; that access process should not be treated as a substitute for a clear license.

## Assessment

This is the strongest technical lead found so far for conversational speech, because the owner's description includes spontaneous speech and manual transcripts. It is **not cleared for project use** yet:

- The data owner's announcement does not publish a specific license or clarify whether stand-alone external model evaluation is allowed.
- The spontaneous portion is described as crawled from open sources, but the announcement does not document source-level permissions.
- The release is described as a training set for VLSP 2020, not an untouched evaluation corpus.
- The official description does not give speaker IDs, source-channel group IDs, or a held-out split. The unofficial mirror schema exposes only audio and transcript; that is not sufficient proof of the original archive's complete metadata.
- Pretraining overlap with the released Gipformer parent is unknown.

## Decision and next step

Do not download, evaluate, or train on this corpus until the owner-published terms or an authorized written grant clearly permits the intended non-commercial research use, including evaluation. If permission is established later, first inspect only the authorized archive's metadata and provenance, then decide whether a non-overlapping source/speaker group exists. Do not describe a sample from this training corpus as an independent test without that evidence.

No model artifact or default decision changes. The immutable parent remains default and candidate 0064 remains provisional. Audit 0080 adds VinBigdata's community release as a follow-up lead to audit 0079, but does not clear it for use.

## Primary references

- [VinBigdata's original announcement](https://vinbigdata.com/en/news/vinbigdata-shares-100-hour-data-for-the-community)
- [VLSP 2020 ASR task description](https://vlsp.org.vn/vlsp2020/eval/asr)
- [VLSP 2020 ASR-T1 participant agreement](https://vlsp.org.vn/sites/default/files/2025-03/Agreement-ASR-T1-2020-vi.pdf)
- [VLSP dataset access instructions](https://vlsp.org.vn/resources)
