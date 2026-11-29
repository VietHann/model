# Implementation plan

## Phase A — establish reproducible baseline

1. Freeze source/model hashes and generate a full checkpoint inventory.
2. Reconstruct the exact inference stack from upstream source and pinned dependencies; verify strict state-dict loading (zero unexplained missing/unexpected keys).
3. Run a smoke decode on a licensed/public sample and record audio preprocessing, decoder settings, latency, memory and output.
4. Acquire a small licensed discovery/validation/regression corpus with split and speaker provenance; implement raw and normalized WER/CER plus S/D/I and domain slices.
5. Benchmark unchanged decoding variants before parameter edits.

## Phase B — research toolkit

Implement small read-only inspection first: architecture/config inventory, per-tensor statistics, activation/logit hooks, transcription error alignment, and profiler. Add experiment manifests and candidate snapshots before exposing mutation APIs. Weight edits should be patch-based and reversible; architecture edits must specify shape migration and strict load expectations.

Initial toolkit now includes checkpoint inventory, FP32/INT8/PyTorch baseline runners, transcript metrics, and reversible joiner-bias patch application. First direct-weight experiment was not promoted; see `docs/FINDINGS.md`.

## Phase C — controlled experiments

Use one hypothesis per experiment, fixed data/sample IDs, reproducible seeds, time/resource caps, and a predeclared metric panel. Keep discovery separate from validation. Record failed experiments. Use paired bootstrap over utterances for uncertainty. Maintain a Pareto set for accuracy, latency, memory and size instead of an arbitrary scalar score.

## Phase D — freeze and final evaluation

Freeze candidate and code before held-out evaluation. Run the evaluator outside the research agent's writable/readable workspace where practical. Export only after checking numerical/output equivalence and deployment runtime behavior.

## Immediate blockers

- PyTorch inference dependencies are installed in `.venv-pytorch` using the existing Torch 2.11/CUDA 13, a matching k2 wheel, CPU kaldifeat, and a sparse Icefall checkout. Model inference and strict filtered state loading were verified on a Tesla T4.
- FLEURS dev and two additional speaker-disjoint validation subsets exist; the official held-out test has not been downloaded. FLEURS overlap with Gipformer pretraining is unknown.
- The local setup differs from the author's pinned Torch 2.8/CUDA 12.8 stack. The selected inference configuration works, but training-stack equivalence is not yet established.
- The original checkpoint is present and must remain unchanged.

## Current evidence and next research actions

- Candidate `models/candidates/0008-gradient-joiner-bias-lr002` remains a provisional Pareto candidate, not a general replacement. Experiment 0053 added 240 new speaker- and reference-disjoint FLEURS train utterances; its CER point change was −0.049 pp and WER +0.071 pp, with both speaker-cluster intervals including zero. Post-hoc pooling in 0055 across all four eligible full-strength fresh-speaker cohorts (480 utterances/240 speakers) found CER −0.124 pp (95% CI [−0.204, −0.049]) and WER −0.007 pp (CI [−0.098, +0.083]); leave-one-cohort-out checks retained a favorable CER interval each time, with WER still uncertain. This supports a modest same-source CER signal only; these post-hoc summaries are not fresh independent validation, and overall quality remains uncertain. Pretraining overlap is unknown. Next priority: obtain independently licensed conversational/noisy/regional Vietnamese audio before any broader improvement claim.
- The full joiner projection update (experiment 0009) did not improve discovery WER and was rejected. The blank-preserving ablation (0010) removed the CER gain; the learned blank and token biases interact at decoder decisions.
- A read-only joiner-logit trace and 19 different-speaker, duration/reference-length-matched unchanged-transcript controls are recorded in experiment 0012. Local counterfactual argmax flips occurred in both groups, so the first flip is not a specific marker of final transcript changes. Follow-up experiment 0052 instrumented every encoder block and predictor output on 60 new speaker- and transcript-disjoint FLEURS train utterances. Later-block and predictor RMS summaries differed descriptively between exact and non-exact outputs, but the groups were not matched for duration, transcript length, or phonetic content. A post-hoc within-speaker check found only 3 usable mixed-outcome pairs, with paired intervals spanning zero; this weakens the unmatched association but is too small to settle it. Treat the trace as a hypothesis lead, not a mechanism or tuning target. Any next candidate work still requires new data, preregistration, and untouched speaker groups.
- Broaden validation beyond read speech, ideally with licensed telephone/noisy/regional Vietnamese data or user-provided audio kept local. VIVOS has now been evaluated on both a fresh train-speaker subset and its official test split. The train subset favored 0008, but the official 19-speaker test had slightly worse WER/CER point estimates. Possible pretraining overlap is unknown; the test is spent and must not be used for tuning. The official FLEURS test was used once for the preregistered frozen-candidate comparison in experiment 0040 and is now spent.


- Decoder-sensitivity analysis 0032 repeated the same 200-sample VIVOS fresh-speaker evaluation with modified beam search (beam size 4). Point estimates again favored patch 0008, but speaker-cluster CIs crossed zero. This reused sample adds no independent evidence; keep the candidate provisional. Shard 00000 contains no fresh speakers after exclusions, so the next evidence should come from a different accessible source or a truly unused cohort. The attempted public conversation dataset is still not usable for the preregistered sample: a follow-up single-row API check confirmed three Vietnamese rows at indices 0–2, then returned HTTP 429 before the eligible set could be verified. No audio was downloaded and no inference was run; retain the original selection rule rather than switching to a smaller sample. See experiment 0030.


- Frozen patch 0008 completed its preregistered one-time evaluation on the full DNU-ViSpeech v1.1 test split using the dataset's official normalizer/scorer. Point estimates improved by 0.029 pp WER and 0.040 pp CER, but paired four-speaker cluster CIs include zero. The test also confounds unseen speaker and recording configuration, so it does not establish broad robustness. Do not tune 0008 against this split; retain its provisional Pareto status and use a newly sourced corpus or new untouched speakers for any future candidate.


- Frozen candidate 0008 was also evaluated on the current VietMed medical-speech test split. It had a small favorable CER point estimate but a small unfavorable WER point estimate; both 27-speaker paired bootstrap CIs include zero. This reinforces the existing CER/accuracy tradeoff rather than a general gain. Keep 0008 provisional and do not tune against either the DNU or VietMed final test split.


- Experiment 0036 completed the one-time official VIVOS test for frozen 0008. WER and CER point estimates were slightly worse, with speaker-cluster CIs touching/crossing zero. This weakens the case for generalizing the positive VIVOS train-subset result. Keep 0008 as a limited provisional CER tradeoff; future candidates need a new untouched cohort. A post-hoc summary found fewer deletions but more substitutions and insertions across all three final tests; treat this only as a descriptive pattern, not a tuning target. Do not use the spent VIVOS, DNU, or VietMed test splits for further candidate work.

- Experiment 0037 adds a preregistered 240-clip VietSuperSpeech validation check. Against its Zipformer pseudo-labels, 0008 has nearly unchanged WER and lower CER; this is an agreement signal only, not a human-reference accuracy claim. Keep 0008 provisional and do not tune on this split.


- Experiment 0038 added 120 FLEURS train clips from 60 fresh speakers, also excluding exact fit-transcript overlap. Candidate 0008 again had lower CER and slightly lower WER point estimates, but both speaker-cluster intervals included zero. This modestly supports repeatability on FLEURS read speech without resolving the broader generalization question. Keep the candidate provisional. A genuinely new corpus still has higher value. Dataset audit 0041 found Common Voice is now distributed exclusively through Mozilla Data Collective, third-party mirrors should not be used, and the best-fit conversational alternative found is commercial. Bud500 needs rights and provenance clarification before any access. DAI-ASR-I18N is the best conversational test candidate on paper (human-verified, channel-separated, speaker-attributed) but is gated by an evaluation-only Data Use Agreement; the full agreement must be reviewed and authorized before access. GigaSpeech2 has a larger human-annotated conversational test but its YouTube audio rights are not held by the authors and terms require non-commercial research with researcher indemnity. PhoAudiobook has a small speaker-disjoint read-speech test under a gated research-only agreement. VLSP datasets require a signed agreement form. Prefer a direct, clearly authorized source with speaker IDs.


- Experiment 0039 evaluated frozen 0008 once on a balanced ViMD test sample from 60 speakers across North, Central, and South. Equal-region macro WER/CER point estimates were slightly worse for the candidate; both stratified speaker-bootstrap intervals included zero. South WER was the largest adverse regional point estimate and its unadjusted interval was above zero, so do not promote 0008 as dialect-robust. The test split is spent. Any next candidate needs a different untouched corpus; prioritize a source with transparent human labels, speaker IDs, and a license that permits local non-commercial research.


- Experiment 0040 completed a full official FLEURS test comparison of frozen 0008: CER improved by 0.124 pp (speaker-cluster 95% CI [−0.190, −0.058] pp), while WER increased by 0.050 pp (CI [−0.053, +0.162] pp). This confirms a same-source CER/WER tradeoff only; the candidate remains provisional and the split cannot be reused. Prioritize genuinely new licensed conversational, noisy, or regional data for future independent evidence.


- Dataset source audit 0041 screened Common Voice, a public leaderboard mirror, a commercial conversational source, Bud500, and VietSpeech. It downloaded no data. No new corpus is currently cleared for an independent speaker-clustered evaluation. DAI-ASR-I18N is a strong candidate contingent on authorized DUA access; the full agreement is not publicly readable without access. See `docs/DATASET_AUDIT_0041.md`.

- Experiment 0042 completed the frozen 0008 comparison on all 25,921 items in the FOSD v4 release. Full-release CER and WER point estimates improved by 0.106 pp and 0.035 pp, respectively; this source has no speaker IDs or held-out test split, so it adds no speaker-independent test evidence and no confidence interval is claimed. Keep 0008 provisional and do not tune on this release. The next evidence should come from a direct, authorized source with speaker IDs and an untouched evaluation split.

- Dataset source audit 0043 screened VietPrism and CanVEC. VietPrism is a high-fit potential source but lacks an official release/license/split path in the paper, and its audio is derived from public YouTube recordings. CanVEC is natural 45-speaker Vietnamese-English speech, but the maintainers currently gate recordings through an access form and publish no audio split or scoring protocol in the repository. Neither is cleared for evaluation today. Do not download or submit access requests without clear terms. See `docs/DATASET_AUDIT_0043.md`; continue searching for an official, directly licensed speaker-disjoint corpus.

- Audit 0043 also identified an accessible OpenBibleTTS Vietnamese author-release test split under CC BY-SA 4.0. It has 1,523 verses, only two diarization speaker IDs, both shared with train, and one speaker dominates. Experiment 0044 was preregistered and completed as a narrow scripture-domain diagnostic; it cannot establish speaker-independent performance. Continue looking for broader speaker-disjoint evidence in parallel.

- Experiment 0044 completed the frozen 0008 comparison on the full pinned OpenBibleTTS Vietnamese test split. CER improved by 0.031 pp while WER worsened by 0.106 pp; this is verse-held-out but not speaker-held-out, with only two overlapping and imbalanced diarization labels. No uncertainty interval is claimed. Keep 0008 provisional; next seek a clearly licensed natural-speech test with more speakers and speaker-disjoint provenance.

- Dataset source audit 0045 screened Common Voice 27, LSVSC, PhoASR, ViNV-TTS, VietSpeech, vi-speech-crawl, and YODAS v3. Common Voice has a speaker-disjoint split and CC0 dataset listing, but Mozilla Data Collective currently requires an account and age 18+; it is unavailable for this project under current eligibility constraints. YODAS v3 is a promising natural-speech source, but has weak captions, no speaker/test split, and a mismatch between the paper's CC BY 3.0 statement and the Hub's CC BY 4.0 badge. The other sources lack clear rights, direct release, speaker-aware test provenance, or verified references. No data were accessed. See `docs/DATASET_AUDIT_0045.md`; next seek a clearly authorized corpus or source-specific human references with speaker/video grouping, and keep 0008 provisional.

- Dataset source audit 0046 screened VN-SLU and Tatoeba. VN-SLU reports a 68-speaker test split separate from 172 training speakers, but the linked release has no explicit data license and its split/version needs confirmation. Tatoeba reports 33,343 Vietnamese sentences, but audio licensing is per recording and the public documentation does not establish speaker identity from contributor accounts. No data were accessed. See `docs/DATASET_AUDIT_0046.md`; keep 0008 provisional and require confirmed permission, pinned data, and usable source/speaker provenance before registering another experiment.

- Dataset source audit 0047 screened VietSpeech/VSV-1100 and Vietnam-Celeb. VietSpeech remains behind an access-acceptance gate and lacks a documented speaker-disjoint test; the public NobleX Mimi-code derivative uses a fused reference that includes Gipformer-1.5 output, making it unsuitable for evaluating this model. Vietnam-Celeb has 1,000 speakers but no confirmed ASR test package and is listed with custom terms. No data were accessed. See `docs/DATASET_AUDIT_0047.md`; keep 0008 provisional and require independent human references and explicit source rights.

- Dataset source audit 0048 found a usable public validation split in Speech-MASSIVE: CC-BY-NC-SA-4.0, 1,978 provider-validated vi-VN examples across 28 speaker clusters. Experiment 0048 completed the preregistered frozen comparison: WER +0.011 pp (95% CI [−0.065, +0.093]), CER −0.121 pp (CI [−0.253, −0.013]). This is prompted SLU command reading, not spontaneous conversation or a final test. Keep 0008 provisional; do not tune or promote it based on this validation result.

- Dataset source audit 0049 screened ViVoice-34 and its Representative_Samples release. ViVoice-34's card says CC-BY-4.0, while its Croissant metadata says Apache-2.0 and lists upstream sources under CC-BY-NC 4.0 and CC-BY-NC-ND 4.0; it also mixes custom recordings and 500 synthetic speakers without row-level provenance. The builder exposes only a train split. Do not access audio until rights, provenance, and a defensible human-reference test split are clarified. See `docs/DATASET_AUDIT_0049.md`.

- Dataset source audit 0050 found the most promising new lead in NIDiT's official multi-dialect read-speech listing: 420 hours, transcripts, and stated quality checks. The page marks access conditional and does not publish the agreement, speaker IDs, or held-out split details. Do not request or accept access terms; no data were accessed. UniData's telephone-speech listing is commercial, has no documented reference transcripts or license, and contradicts itself on language. See `docs/DATASET_AUDIT_0050.md`.

- Dataset source audit 0051 screened `SMEW-TECH/asr-vi`, a processed VIVOS mirror. Its pinned test tree contains 760 utterances in 19 VIVOSDEV speaker folders, matching the already-evaluated official VIVOS test split by count and naming; audio bytes were not compared. Its train tree has only 159 files from one speaker. Treat it as a duplicate/incomplete derivative, not new evaluation evidence. See `docs/DATASET_AUDIT_0051.md`.

- Experiment 0053 compared frozen 0008 on 240 new FLEURS train utterances from 120 fresh speakers. WER increased by 0.071 pp and CER decreased by 0.049 pp; both speaker-cluster intervals include zero. This does not change the candidate's provisional status. Dataset audit 0054 screened newly surfaced synthetic, gated, and commercial data sources; none currently clears the requirements for natural-speech evaluation. Continue seeking explicitly authorized conversational or regional references with speaker/source grouping.

- Post-hoc analysis 0055 pooled all four eligible full-strength fresh-speaker FLEURS comparisons (0017, 0027, 0038, 0053). CER decreased by 0.124 pp (stratified speaker-bootstrap CI [−0.204, −0.049]); WER change was −0.007 pp (CI [−0.098, +0.083]). This narrows the same-source CER estimate, not the cross-domain generalization gap; candidate 0008 remains provisional. See its frozen inclusion/analysis plan and aggregate report.

- Influence analysis 0056 omitted each 0055 cohort in turn. CER remained favorable with every 95% interval below zero (point estimates −0.201 to −0.100 pp); WER intervals included zero in all cases. This supports that the pooled FLEURS CER estimate is not driven by one cohort, but adds no new samples or independent-domain evidence.
