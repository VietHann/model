# Dataset inventory and boundaries

## FLEURS Vietnamese (`vi_vn`)

- Source: [Google FLEURS dataset card](https://huggingface.co/datasets/google/fleurs); it lists CC-BY-4.0 and the dataset paper. Local `train.tsv` has 2,994 rows; official dev evaluation has 361 utterances from 149 speaker IDs. Every dev row is labeled male in the metadata.
- The workspace uses 59 train utterances for fitting, 20 for discovery, and two speaker-disjoint confirmation groups (79 and 77 utterances). The manifests were built to avoid speaker overlap across these subsets.
- The complete official test split was used once in frozen-candidate experiment 0040 (857 utterances, 347 speakers); it is now spent and must not be used for tuning. Audio and transcript-bearing files remain local. FLEURS is read speech and does not cover telephone audio, noise, spontaneous conversation, or a balanced regional-accent panel. The Gipformer model card reports FLEURS results, so pretraining overlap is possible and unknown.
- Experiment 0052 used 60 additional vi_vn train utterances from 30 previously unused speakers, excluding prior FLEURS filenames and normalized references for a read-only parent activation trace. This is discovery-only descriptive analysis; no candidate was evaluated and no audio, labels, IDs, or item traces are in the repository. The official dev and test splits were not accessed for 0052.

## VIVOS (`vietnamese_asr` HF mirror of AILAB/HCMUS VIVOS)

- The [original VIVOS record on Zenodo](https://zenodo.org/records/7068130) says CC BY-NC-SA 4.0 and academic-purpose use; it describes 11,660 train utterances from 46 speakers and a separate 760-utterance test set from 19 speakers. It is quiet, prepared read speech. The sample source is the [Hugging Face mirror](https://huggingface.co/datasets/duymanh1606/vietnamese_asr), which keeps train and test in separate Parquet files.
- The initial subset used `data/train-00000-of-00003.parquet`: 447,437,250 bytes, 3,887 train rows and 15 train speaker IDs. A later fresh-speaker check downloaded `data/train-00001-of-00003.parquet` and `data/train-00002-of-00003.parquet` (616,772,234 and 656,491,530 bytes) to sample 200 utterances from 20 speakers not present in earlier manifests. The downloaded train parquet shards were deleted after extraction. The official VIVOS test shard was accessed later once for frozen-candidate experiment 0036; it contained 760 rows from 19 speakers and is recorded in a separate test manifest. No VIVOS test data were used to tune the patch.
- A deterministic subset of 10 utterances per speaker was extracted: 150 utterances, 15 speakers, 528.44 seconds of audio. Source path, speaker, transcript, audio SHA-256, license and seed are recorded in `datasets/manifests/vivos-vi-external-regression.jsonl`.
- This subset is an external regression check, not a final held-out test. The original Gipformer training mixture is undocumented; because the model card reports VIVOS results, overlap with the released model's pretraining is possible.
- A second public derivative, `SMEW-TECH/asr-vi`, labels itself “MCP Cloudwords VIVOS Processed.” At pinned revision `bff525761ff9c97f0f88fd585b79b26b1c1d6c69`, its file paths show 760 test utterances across 19 VIVOSDEV speakers (40 each), matching the already-spent official VIVOS test's counts; the 159-file train tree contains only VIVOSSPK01. Audio identity was not checked, and no data were downloaded. Do not treat this derivative as a fresh test corpus; see [source audit 0051](DATASET_AUDIT_0051.md).

## Privacy and evaluation rules

All audio is processed locally. No audio or transcripts from these corpora are sent to an external LLM. The official FLEURS test split was evaluated once in experiment 0040 and must not be reused for tuning. The VIVOS official test split was used once in experiment 0036; it must not be reused for tuning. The DNU-ViSpeech and VietMed test splits were each used once for preregistered frozen-candidate evaluation. The VIVOS license is non-commercial/share-alike; use this dataset only for academic research under its stated terms.

## FPT Open Speech Dataset (FOSD), official Mendeley version 4

- Source: [official Mendeley Data record](https://data.mendeley.com/datasets/k9sxg2twv4/4), DOI `10.17632/k9sxg2twv4.4`. The record declares CC BY 4.0 and describes 25,921 Vietnamese clips compiled from three sub-datasets (about 30 hours). Cite FPT Corporation and the DOI when using the corpus.
- Experiment 0042 preregistered a full-release comparison of frozen candidate 0008 against its parent before downloading the official archive. Preparation verifies the official archive SHA-256, checks all transcript/audio inventory links, confirms duplicate archive entries are byte-identical, and materializes one local audio file per transcript row. The release has no held-out test split or speaker IDs, so report full-corpus point estimates only and make no speaker-level uncertainty claim.
- This mixed-source release is a diagnostic, not independent speaker-disjoint test evidence. Data quality and model pretraining overlap are unknown. Do not tune or promote candidate 0008 from this one-time comparison. Audio, transcripts, and per-item hypotheses remain local; the repository contains only source hashes and aggregate metrics.

## Additional source candidates screened in audit 0043

- **VietPrism:** The preprint reports natural multi-domain speech with 1,262 verified speakers, transcripts, dialect labels, and Vietnamese-English code-switching. It calls the data open, but the paper does not identify an official download, data license, or a held-out ASR evaluation split. The recordings come from public YouTube videos; source-media rights and transcript quality need review. No data were downloaded. See `docs/DATASET_AUDIT_0043.md`.
- **CanVEC:** The original paper describes about 10 hours of natural Vietnamese-English speech from 45 bilingual speakers, while the current maintainer repository says recordings are being anonymized and directs access requests through a form. No audio archive, recording license, or frozen ASR test protocol was available from the sources reviewed. No access form was sent and no data were downloaded. See `docs/DATASET_AUDIT_0043.md`.
- **OpenBibleTTS Vietnamese:** The paper states that the source audio and transcripts use CC BY-SA 4.0 and the authors publish train/test splits. The pinned author release has a Vietnamese verse test set with 1,523 rows, but only two automatically diarized speaker IDs; both are also present in train. This is read scripture with severe speaker imbalance, not a speaker-disjoint benchmark. Experiment 0044 is a one-time test-split diagnostic only; no confidence interval or generalization claim will be made. A separate release has different row counts and a single published split; experiment 0044 pins the author release instead. See `docs/DATASET_AUDIT_0043.md`.
- Experiment 0072 extended the complete-split point-estimate diagnostic to frozen candidate 0064; the comparison was new only for that candidate. CER delta was −0.055 pp and WER delta +0.078 pp. It is still verse-held-out only, with both highly imbalanced diarization labels shared with train; no speaker-level interval is reported. Do not tune or promote 0064 based on this narrow result.


- Experiment 0031 preregistered checking shard 00000 for additional fresh speakers. It contained 3,887 rows across 15 speakers, all represented in prior manifests; no new speaker cohort was selected. The temporary shard download was deleted without extracting audio.


## DNU-ViSpeech (`TrangLe2108/DNU-ViSpeech`)

- The [dataset card](https://huggingface.co/datasets/TrangLe2108/DNU-ViSpeech) describes release DNU-ASR-v1.1, 31,070 read-speech utterances from 26 anonymized speakers, CC BY-NC 4.0, and distinct train/validation/test speakers. Test is documented as verified/reviewed, with speaker identity and recording configuration confounded. Its v1.1 normalizer and scorer scripts are included in the dataset release.
- For the one-time final evaluation 0034, only `data/test/metadata.csv` and the 3,345 test audio items were downloaded. Every file SHA-256 matched its metadata entry. All four test speakers and 25,518.145 seconds (7.09 hours) were evaluated; 3,315 labels are prompt-confirmed and 30 human-corrected, with all rows marked `verified` and accepted/corrected/reviewed by the dataset's metadata fields.
- Audio remains local under `datasets/dnu_vispeech_test_audio/` and must not be redistributed. The split is spent for this frozen candidate and must not be used for further tuning or selection. No DNU train or validation audio was downloaded; validation metadata inspection found `verification_level=none`, so experiment 0033 was cancelled before audio download/inference.


## VietMed (`leduckhai/VietMed`)

- The [current Hugging Face dataset card](https://huggingface.co/datasets/leduckhai/VietMed) declares MIT and exposes train/dev/test splits. It notes that an October 2026 revision fixed audio/transcript mismatches; prior paper scores may not exactly reproduce with the updated data. The paper describes 16 hours of labeled medical speech split by speaker across train/dev/test and manual transcript quality checks. Source-media and consent provenance remain caveats; this is for non-clinical research only.
- Experiment 0035 used only `data/test-00000-of-00001.parquet` (3,437 rows; 21,680 seconds) and the frozen candidate. Audio was Ogg/Opus, decoded locally and resampled by the inference pipeline. The manifest uses generated filenames and opaque speaker cluster IDs; original `speaker_name`, `utterance_id`, and ICD-10 metadata were not retained. No audio or transcript was sent to external services or redistributed. Treat this test split as spent for this candidate.


- Experiment 0036 evaluated the complete official VIVOS test shard: 760 utterances, 19 speakers, 40 utterances per speaker, with zero speaker overlap against existing train manifests. Audio hashes are recorded in the manifest. The split is now spent for candidate 0008; it is not a future tuning set.


## VietSuperSpeech (`thanhnew2001/VietSuperSpeech`)

- The [Hugging Face dataset card](https://huggingface.co/datasets/thanhnew2001/VietSuperSpeech) declares MIT and exposes train/validation splits. Its card describes an older 32,267-row inventory while the current viewer lists 67,405 rows; experiment 0037 pinned revision `cbf624ae9b30e1c2793a27e95b262115c69601f3` and used only the 6,749-row validation split metadata. The [accompanying paper](https://arxiv.org/abs/2603.01894) describes YouTube-derived casual speech, Zipformer-generated pseudo-transcripts, and non-commercial research use. The license/provenance statements are not fully aligned; treat the result as non-commercial research and do not redistribute audio or transcripts.
- Experiment 0037 selected 240 clips from 60 source-video clusters by a preregistered hash-based rule. Audio was processed locally, hashed, and removed after inference. Only aggregate metrics and the selection code are retained for reporting; pseudo-transcripts and per-clip hypotheses are not part of the public release. This is not a human-verified benchmark, and speaker identities are unavailable.

## Speech-MASSIVE Vietnamese (`FBK-MT/Speech-MASSIVE`, `vi-VN`)

- The [official dataset card](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE) declares CC BY-NC-SA 4.0 and describes a public validation split with audio, text, `speaker_id`, and `is_validated` fields. It lists 2,033 validation rows, 1,978 human-validated rows, and 28 speakers (counts include the full split). The [Interspeech 2024 paper](https://www.isca-archive.org/interspeech_2024/lee24i_interspeech.pdf) says recordings are prompted readings of SLU commands, not spontaneous conversation, and cautions that some audio may not match its reference perfectly.
- Experiment 0048 preregistered and completed a one-time frozen parent-vs-0008 comparison using every validation row marked `is_validated=true` from revision `ff792febc16187a21e5bca38fb02a55daf91dc05`. The source hashes matched; the selected set contained 1,978 rows from 28 speaker IDs. The separate test repository, which requires accepting provider conditions, was not accessed; `train_115` was not used or inspected.
- Experiment 0071 later compared frozen candidate 0064 with the parent on the same exact validation cohort, with source and manifest hashes verified. CER delta was −0.110 pp (95% speaker-cluster CI [−0.241, −0.004]); WER delta was +0.006 pp (CI [−0.067, +0.080]). This is a narrow one-time diagnostic for 0064; the split was previously evaluated for 0008 and is not a final test. Keep all row-level data local and do not tune or promote 0064 from it.
- The set produced WER +0.011 pp (speaker-cluster 95% CI [−0.065, +0.093]) and CER −0.121 pp (CI [−0.253, −0.013]) for candidate 0008. This is validation evidence on prompted commands, not spontaneous conversation or a final test. Keep data and per-item outputs local; publish aggregate scores and required attribution only. Use the source under its noncommercial/share-alike terms. Pretraining overlap is unknown; no speaker-independence claim is made.


## ViMD multi-dialect speech (`nguyendv02/ViMD_Dataset`)

- The [dataset card](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) declares CC BY-NC-ND 4.0 and provides `train`, `valid`, and `test` splits. The [EMNLP paper](https://aclanthology.org/2024.emnlp-main.426/) describes broadcast-station speech from 63 provinces and semi-automatic transcripts followed by manual verification. The license permits non-commercial research under its terms; this release does not redistribute the source audio or text.
- Experiment 0039 pinned repository revision `3a5b30157034e7eadd5c75fae1a820c6f9383398`, downloaded and verified all 14 test shards, then selected 120 clips from 60 held-out test speakers balanced across North, Central, and South. It excluded exact normalized references from the candidate's 59-utterance FLEURS fit set. The sample was used once for frozen-candidate evaluation and is now spent.
- The public repository contains only shard hashes, code, preregistration, and aggregate metrics. The selected audio, transcript-bearing manifest, and per-item outputs remain local.


- Experiment 0038 used a further FLEURS vi_vn train cohort from 60 speakers, excluding speakers/files in prior FLEURS train manifests and exact normalized texts in candidate 0008's fit manifest. The cohort and its labels were used only for the registered frozen comparison; no audio, transcript, or per-item output is in the public release. See experiment 0038.


- Experiment 0040 pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` and evaluated all 857 official vi_vn test utterances from 347 speaker IDs. The source archive matched its SHA-256; only aggregate metrics and integrity hashes are published. Audio, metadata, transcript-bearing manifests, and per-item hypotheses remain local. The split is spent for candidate 0008.
- Experiment 0053 used 240 additional FLEURS vi_vn train clips from 120 speakers, selected after excluding prior train speakers, filenames, and normalized references. The 240 audio files passed hash, sample-rate, and duration checks; audio and the transcript-bearing manifest remain local. The official dev/test splits were not accessed. Analyses 0055 and 0056 use only those already-local cohort outputs and publish aggregate statistics.

## Newly surfaced sources reviewed in audit 0054

The newly surfaced DongLaoAudio-Vi-5000h card describes a large Apache-2.0 synthetic Vietnamese corpus with a speaker-disjoint synthetic test split, but it states that the source news-text rights are not cleared by the dataset license; do not access it for this project until that is clarified. Bud500's card lists Apache-2.0 but warns that copyrighted public-source material may be included and gives no speaker-level test provenance. VietSpeech currently gates access behind unreviewed conditions, and SpeechDataAI's conversational audio is commercial. None adds an authorized natural-speech evaluation source today. See [`docs/DATASET_AUDIT_0054.md`](DATASET_AUDIT_0054.md).

Tatoeba's public API currently reports 33,334 Vietnamese sentences but zero with audio; its audio search endpoint is marked unstable, and the audio metadata export does not contain language. Availability and contributor-to-speaker provenance are unresolved, so no experiment is registered. See [`docs/DATASET_AUDIT_0057.md`](DATASET_AUDIT_0057.md).

Audit 0058 screened Humyn Labs Asian High-Fidelity ASR, YodaLingua-Vietnamese, LibriSEA, VietENT-Speech, and vkyc-data. Humyn's public preview shows only three Vietnamese rows and does not establish its total Vietnamese count or a speaker-disjoint split; YodaLingua access is gated and its card says labels are ASR-generated; LibriSEA uses third-party Bible audio and LLM-corrected ASR labels; VietENT is cloned speech; and vkyc-data lacks a clearly documented recording-rights basis and speaker-held-out ASR split. None adds independent natural-speech evidence. See [`docs/DATASET_AUDIT_0058.md`](DATASET_AUDIT_0058.md).

VietPrism follow-up audit 0059 found a 94-row public preview from two videos, but the page has no dataset license or source-media permission statement and the preview is not a held-out split. The paper's transcripts begin with LLM transcription and only reports manual correction for timestamp disagreements, so full human-reference quality is not established. Do not use until source rights and an authorized held-out cohort are documented. See [`docs/DATASET_AUDIT_0059.md`](DATASET_AUDIT_0059.md).

## G-Group AI Lab domain test sets (source audit 0066)

Four small test-only releases cover technology (508 items), education (495), finance (529), and public administration (515). Their cards state CC BY-NC 4.0 and describe real-world topic speech, but list no speaker IDs or source-held-out protocol, and do not explain reference verification or source-media/consent provenance. The Gipformer 1.5 model card, from the same publisher, already lists all four benchmarks and publishes its WER results on them. This does not prove training leakage, but prevents treating these data as independent confirmation of the base checkpoint. No audio was downloaded or played. Do not use for candidate selection unless provenance and annotation details are clarified; if cleared, report only as narrow domain diagnostics. See [`docs/DATASET_AUDIT_0066.md`](DATASET_AUDIT_0066.md).

## MultiMed Vietnamese test and VietMed overlap (source audit 0067)

The author MultiMed card and ACL 2025 statistics list 3,437 Vietnamese test items over 6.02 hours. The current VietMed test already used in experiment 0065 has 3,437 items and 21,680 seconds (6.02 hours). This exact count/duration match and shared author project strongly suggest the same or overlapping test split; row-level audio hashes were not checked. Do not treat MultiMed's Vietnamese test as new independent evidence or rescore it for 0064. See [`docs/DATASET_AUDIT_0067.md`](DATASET_AUDIT_0067.md).
