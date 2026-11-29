# Evidence summary for candidate 0008

**As of:** 2026-11-29  
**Purpose:** Summarize the frozen candidate's comparable, completed evaluations without pooling different datasets or treating diagnostics as independent test evidence. All deltas are candidate minus parent in percentage points (pp); negative values favor candidate. Candidate 0008 is unchanged throughout the evaluations listed here.

## Human-reference final evaluations

| Evaluation | Items / clusters | WER delta (95% paired cluster CI) | CER delta (95% paired cluster CI) | Scope note |
|---|---:|---:|---:|---|
| FLEURS official test, exp. 0040 | 857 / 347 speakers | +0.050 [−0.053, +0.162] | **−0.124 [−0.190, −0.058]** | Read speech; same corpus used in development; test split spent. |
| VIVOS official test, exp. 0036 | 760 / 19 speakers | +0.091 [0.000, +0.208] | +0.037 [−0.009, +0.086] | Read speech; test split spent; model pretraining overlap is unknown. |
| DNU-ViSpeech v1.1 test, exp. 0034 | 3,345 / 4 speakers | −0.029 [−0.052, 0.000] | −0.040 [−0.085, +0.005] | Four clusters limit uncertainty estimates; recording setup and speaker shift are confounded. |
| VietMed test, exp. 0035 | 3,437 / 27 speakers | +0.034 [−0.038, +0.112] | −0.058 [−0.125, +0.014] | Medical domain; test split spent. |
| ViMD multi-dialect test sample, exp. 0039 | 120 / 60 speakers | +0.158 [−0.019, +0.335] | +0.069 [−0.107, +0.245] | Equal-region macro result; broadcast speech; test sample spent. |

The point estimate for WER is lower on one of these five evaluations. CER is lower on three; only the FLEURS CER interval excludes zero. None of these evaluations establishes a general WER improvement. The positive FLEURS CER result is limited to the same read-speech corpus, and the other human-reference results have intervals that include zero. Do not pool these intervals: the datasets, split designs, scoring protocols, cluster counts, and domains differ.

## Other evidence (not counted among the final human-reference evaluations)

| Evidence | Result | Interpretation boundary |
|---|---|---|
| Fresh FLEURS train-speaker cohort, exp. 0038 | 120 items / 60 speakers; WER −0.062 pp (CI [−0.235, +0.064]); CER −0.120 pp (CI [−0.334, +0.029]). | New speakers, but same dataset/domain; both intervals include zero. |
| Speech-MASSIVE Vietnamese validation, exp. 0048 | 1,978 provider-validated prompt recordings / 28 speaker clusters; WER +0.011 pp (CI [−0.065, +0.093]); CER −0.121 pp (CI [−0.253, −0.013]). | Public validation split, not a final test. Prompted SLU command reading, not spontaneous conversation; the paper notes some recordings may not fully match references. |
| Fresh FLEURS train speakers, exp. 0053 | 240 utterances / 120 speakers; WER +0.071 pp (CI [−0.044, +0.198]); CER −0.049 pp (CI [−0.132, +0.039]). | New speaker- and reference-disjoint samples, but same FLEURS read-speech source; both intervals include zero. |
| Post-hoc pooled fresh FLEURS confirmations, exp. 0055 | 480 utterances / 240 speakers; WER −0.007 pp (CI [−0.098, +0.083]); CER −0.124 pp (CI [−0.204, −0.049]). | Combines experiments 0017, 0027, 0038, and 0053; overlaps those rows/cohorts and is not independent evidence. WER remains uncertain; CER favors 0008 on the same read-speech source. |
| Fresh FLEURS speaker replication, exp. 0060 | 480 utterances / 240 new speakers; WER +0.022 pp (CI [−0.066, +0.113]); CER −0.108 pp (CI [−0.187, −0.033]). | Preregistered new speakers, filenames, and normalized references relative to all scanned earlier FLEURS train manifests. Independently confirms a same-source CER reduction; WER remains uncertain. Does not establish cross-domain generalization. |
| FOSD v4 full release, exp. 0042 | 25,921 pairs; WER −0.035 pp; CER −0.106 pp. | No held-out split or speaker IDs; descriptive full-release comparison only, no interval. |
| OpenBibleTTS Vietnamese test, exp. 0044 | 1,523 verses; WER +0.106 pp; CER −0.031 pp. | Verse-held-out, but two diarization labels overlap train and are highly imbalanced; no interval. |
| VietSuperSpeech validation, exp. 0037 | 240 clips / 60 source-video clusters; WER +0.020 pp (CI [−0.386, +0.383]); CER −1.129 pp (CI [−1.919, −0.479]). | Agreement with Zipformer pseudo-labels, not human-reference accuracy. |

Speech-MASSIVE adds a second human-validated read-speech result with a CER interval below zero and no clear WER change. Its narrow prompt style and validation status limit the claim; it does not change the candidate decision.

The larger, speaker-disjoint FLEURS train replication in experiment 0053 also leaves both WER and CER uncertain. Its slight CER-favorable and WER-unfavorable point changes are consistent with the candidate's modest tradeoff, but add no clear evidence of a reliable improvement.

Post-hoc pooling of four eligible fresh-speaker FLEURS cohorts (0055) estimates a small CER reduction with an interval below zero and no clear WER change. The pooled result shares the same FLEURS source and includes cohorts already used in earlier decisions, so it strengthens only the same-domain CER signal; it does not resolve overall quality or generalization.

The leave-one-cohort-out check (0056) kept the CER interval below zero for all four omissions, while all WER intervals still included zero. It reuses the same cohorts as 0055 and is an influence check, not additional independent evidence.

The separately preregistered fresh-speaker cohort (0060) also had a CER interval below zero, with WER unchanged within uncertainty. This is new evidence for the same FLEURS read-speech CER effect, not evidence that 0008 is generally better. The candidate remains provisional pending independent natural-speech evidence.

## Decision

Keep `0008-gradient-joiner-bias-lr002` as a **provisional CER-focused Pareto candidate**. Do not label it the overall best or a general replacement. Preserve the original checkpoint as the default. Candidate promotion requires a preregistered evaluation on a newly available, authorized corpus with independent human references, speaker/source grouping, and a predeclared WER/CER acceptance rule. Do not tune against the spent test splits summarized above.

## Source records

- FLEURS official test: [`experiments/0040-preregistration-fleurs-official-test-0008.json`](../experiments/0040-preregistration-fleurs-official-test-0008.json), [`reports/fleurs-test-0040-aggregate.json`](../reports/fleurs-test-0040-aggregate.json)
- VIVOS official test: [`experiments/0036-preregistration-vivos-official-test-0008.json`](../experiments/0036-preregistration-vivos-official-test-0008.json)
- DNU-ViSpeech v1.1 test: [`experiments/0034-preregistration-dnu-vispeech-final-test-0008.json`](../experiments/0034-preregistration-dnu-vispeech-final-test-0008.json)
- VietMed test: [`experiments/0035-preregistration-vietmed-test-0008.json`](../experiments/0035-preregistration-vietmed-test-0008.json)
- ViMD multi-dialect sample: [`experiments/0039-preregistration-vimd-multidialect-test-0008.json`](../experiments/0039-preregistration-vimd-multidialect-test-0008.json), [`reports/vimd-test-0039-aggregate.json`](../reports/vimd-test-0039-aggregate.json)
- FLEURS train cohort: [`reports/fleurs-fresh-0038-aggregate.json`](../reports/fleurs-fresh-0038-aggregate.json)
- Post-hoc pooled FLEURS train confirmations: [`experiments/0055-posthoc-pooled-fleurs-full-strength-0008-plan.json`](../experiments/0055-posthoc-pooled-fleurs-full-strength-0008-plan.json), [`reports/fleurs-0055-pooled-aggregate.json`](../reports/fleurs-0055-pooled-aggregate.json)
- Leave-one-cohort-out sensitivity: [`experiments/0056-posthoc-fleurs-pooled-leave-one-cohort-out-plan.json`](../experiments/0056-posthoc-fleurs-pooled-leave-one-cohort-out-plan.json), [`reports/fleurs-0056-cohort-influence.json`](../reports/fleurs-0056-cohort-influence.json)
- Fresh FLEURS speaker replication: [`experiments/0060-preregistration-frozen-0008-fleurs-fresh-240-speakers.json`](../experiments/0060-preregistration-frozen-0008-fleurs-fresh-240-speakers.json), [`experiments/0060-frozen-0008-fleurs-fresh-240-speaker-results.json`](../experiments/0060-frozen-0008-fleurs-fresh-240-speaker-results.json), [`reports/fleurs-0060-aggregate.json`](../reports/fleurs-0060-aggregate.json)
- FOSD: [`reports/fosd-0042-aggregate.json`](../reports/fosd-0042-aggregate.json)
- OpenBibleTTS: [`reports/openbible-0044-aggregate.json`](../reports/openbible-0044-aggregate.json)
- VietSuperSpeech: [`reports/vietsuperspeech-validation-0008-paired-analysis.json`](../reports/vietsuperspeech-validation-0008-paired-analysis.json)
