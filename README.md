# Vietnamese Gipformer 1.5 research release

This repository records a reproducible research program around the MIT-licensed Gipformer 1.5 68M Vietnamese RNN-T checkpoint. It includes a provisional experimental checkpoint, its small weight patch, experiment plans, code, documentation, and aggregate results.

## Current conclusion

Candidate `0008-gradient-joiner-bias-lr002` edits only `joiner.output_linear.bias` (2,000 parameters) and is a **provisional CER-focused Pareto candidate**, not a generally better model. The complete official FLEURS test (0040) showed lower CER by 0.124 pp (95% speaker-cluster CI [−0.190, −0.058] pp) with a small uncertain WER increase of 0.050 pp (CI [−0.053, +0.162] pp); this is a same-source tradeoff and the split is spent. Official VIVOS, DNU-ViSpeech, VietMed, and multi-dialect ViMD evaluations show mixed results. A separate Speech-MASSIVE validation (0048) showed CER −0.121 pp (speaker-cluster CI [−0.253, −0.013]) and WER +0.011 pp (CI [−0.065, +0.093]) on prompted SLU commands; it is not spontaneous-conversation evidence or a final test. Post-hoc pooling of four fresh FLEURS train cohorts (0055; 480 utterances, 240 speakers) found CER −0.124 pp (stratified speaker-bootstrap CI [−0.204, −0.049]) and uncertain WER −0.007 pp (CI [−0.098, +0.083]); leave-one-cohort-out checks retained a favorable CER interval each time, but add no new evidence. A new preregistered cohort (0060; 480 utterances, 240 previously unused speakers) found CER −0.108 pp (speaker-bootstrap CI [−0.187, −0.033]) and uncertain WER +0.022 pp (CI [−0.066, +0.113]); it repeats only the same-source FLEURS read-speech signal. FOSD (0042) and OpenBibleTTS (0044) are limited diagnostics; VietSuperSpeech (0037) measures agreement with pseudo-labels, not human-reference accuracy. Across the five human-reference final evaluations, only one WER point estimate is favorable and only the FLEURS CER interval excludes zero. Candidate 0008 remains provisional, not a general replacement. See the [candidate evidence summary](docs/CANDIDATE_0008_EVIDENCE.md), [`docs/FINDINGS.md`](docs/FINDINGS.md), and [`docs/ROADMAP.md`](docs/ROADMAP.md) before using it.

Experiment 0064 adds compact patch `artifacts/candidates/0064-joiner-output-bias.pt` as a second **provisional same-source CER-focused Pareto candidate**. On 480 new FLEURS train utterances from 240 speakers it lowered CER by 0.088 pp (95% speaker-cluster CI [−0.175, −0.010]) and raised WER by 0.066 pp (CI [−0.014, +0.153]); the preregistered retention gate passed. The original parent remains the default. This result does not establish broad generalization. See [`experiments/0064-more-data-joiner-bias-results.json`](experiments/0064-more-data-joiner-bias-results.json) and [`reports/fleurs-0064-aggregate.json`](reports/fleurs-0064-aggregate.json).

A one-time frozen external evaluation (0065) then compared 0064 with the parent on VIVOS, VietMed, DNU-ViSpeech, and a fixed ViMD sample. Results were mixed: no clear change on VIVOS; small CER reduction on VietMed; small WER reduction on four-speaker DNU; and unfavorable point estimates on the small ViMD sample. These do not establish general superiority, so the parent remains default. See [`experiments/0065-frozen-0064-external-results.json`](experiments/0065-frozen-0064-external-results.json) and the [reproduction notes](scripts/0065-external-eval-notes.md).

The full candidate 0064 evidence summary includes its later FOSD, Speech-MASSIVE, and OpenBibleTTS diagnostics, with limitations and checkpoint reproduction steps: [`docs/CANDIDATE_0064_EVIDENCE.md`](docs/CANDIDATE_0064_EVIDENCE.md). None changes the parent-default decision.

## Contents

- `models/candidates/0008-gradient-joiner-bias-lr002/`: full PyTorch checkpoint, tokenizer, config, and candidate metadata.
- `models/candidates/0013-vivos-last-stack-joiner/`: experimental VIVOS fine-tune with checkpoint metadata and separate CC BY-NC-SA 4.0 terms; it has no ASR evaluation and is not recommended as default.
- `patches/` and `artifacts/candidates/`: compact candidate patches and research variants.
- `experiments/`: preregistrations and aggregate experiment records. These do not include source audio, transcripts, or per-utterance hypotheses.
- `reports/`: selected aggregate-only diagnostics and paired analysis.
- `scripts/`: research and evaluation code.
- `vendor/gipformer/`: upstream PyTorch inference entry point and upstream project README.
- `docs/`: baseline, data provenance, findings, roadmap, and methods.
- `docs/MODEL_AUDIT_0096_VIETASR.md`: structural comparison of the public VietASR Iteration 3 checkpoint with the local inference model.
- `docs/MODEL_AUDIT_0098_VIETASR_WEIGHT_GEOMETRY.md`: parameter-space comparison of VietASR and the Gipformer parent, without audio evaluation.
- `reports/0096-vietasr-runtime-smoke.json`: strict-load and synthetic-decode smoke evidence for VietASR and the Gipformer parent.

## Reproduce the candidate checkpoint

The parent checkpoint is available from the upstream Hugging Face model repository under MIT terms. Download it to `gipformer1.5-68M-rnnt/model.pt`, then run:

```bash
python scripts/materialize_bias_candidate.py \
  --model-dir gipformer1.5-68M-rnnt \
  --patch patches/joiner-bias-gradient-fit59-lr02.pt \
  --output-dir /tmp/0008-gradient-joiner-bias-lr002
```

The script verifies expected parent and candidate hashes. The released candidate checkpoint is included directly. See `models/candidates/0008-gradient-joiner-bias-lr002/candidate.json` for hashes and summary metrics.

Candidate 0064 is distributed as the compact patch `artifacts/candidates/0064-joiner-output-bias.pt`. To materialize its full checkpoint, use the same script with that patch and a new output directory:

```bash
python scripts/materialize_bias_candidate.py \
  --model-dir gipformer1.5-68M-rnnt \
  --patch artifacts/candidates/0064-joiner-output-bias.pt \
  --output-dir /tmp/0064-larger-data-joiner-output-bias
```

The parent remains the default; see [`docs/CANDIDATE_0064_EVIDENCE.md`](docs/CANDIDATE_0064_EVIDENCE.md) before using candidate 0064.

To verify a materialized 0064 checkpoint against the parent and patch, run:

```bash
python scripts/verify_materialized_candidate.py \
  --parent gipformer1.5-68M-rnnt/model.pt \
  --patch artifacts/candidates/0064-joiner-output-bias.pt \
  --candidate /tmp/0064-larger-data-joiner-output-bias/model.pt
```

The verifier checks the recorded checkpoint hash and confirms that only `joiner.output_linear.bias` changed. See [`reports/0074-materialization-verification.json`](reports/0074-materialization-verification.json).

## Data and usage notes

No third-party audio, transcripts, or per-item outputs are included. FLEURS, VIVOS, DNU-ViSpeech, VietMed, VietSuperSpeech, and Speech-MASSIVE retain their own terms and limitations; read [`docs/DATASETS.md`](docs/DATASETS.md). Candidate 0013 was fine-tuned using VIVOS and is separately distributed for non-commercial academic research under CC BY-NC-SA 4.0; its model card documents attribution and limitations. The DNU-ViSpeech metadata review (0076) found too little verified validation coverage to support checkpoint selection, so no DNU adaptation was run. VietSuperSpeech comparison is against model-generated pseudo-labels, with non-commercial and provenance caveats. Speech-MASSIVE experiment 0048 is preregistered on its public validation split under CC-BY-NC-SA-4.0; its separate test split will not be accessed. Dataset access and use must follow each source's terms.

## License

Model and project license: MIT, see [`LICENSE`](LICENSE). The vendored inference entry point comes from [ggroup-ai-lab/gipformer](https://github.com/ggroup-ai-lab/gipformer); see [`vendor/gipformer/UPSTREAM-README.md`](vendor/gipformer/UPSTREAM-README.md). Dataset terms remain separate.

Experiment 0068 adds a preregistered FOSD v4 diagnostic for frozen candidate 0064 across the full 25,921-item release. Candidate-minus-parent point deltas were −0.0309 pp WER and −0.1078 pp CER. FOSD has no documented held-out split or speaker IDs, so this does not establish broad generalization; the parent remains the default and 0064 provisional. See [`experiments/0068-frozen-0064-fosd-results.json`](experiments/0068-frozen-0064-fosd-results.json) and [`reports/fosd-0068-aggregate.json`](reports/fosd-0068-aggregate.json).

A later one-time Speech-MASSIVE validation comparison (0071) checked frozen 0064 on the same 1,978 prompted SLU utterances used for 0008 in 0048. CER decreased by 0.110 pp (95% speaker-cluster CI [−0.241, −0.004]); WER increased by 0.006 pp (CI [−0.067, +0.080]). This is narrow validation evidence, not spontaneous-conversation or final-test evidence; the parent remains default and 0064 provisional. See [`experiments/0071-frozen-0064-speech-massive-results.json`](experiments/0071-frozen-0064-speech-massive-results.json).

Experiment 0072 also checked frozen 0064 on the complete 1,523-verse OpenBibleTTS Vietnamese test split (previously evaluated for 0008). CER decreased by 0.055 pp and WER increased by 0.078 pp. The split has only two automatic speaker labels, both present in train; these are verse-level diagnostic point estimates, not speaker-independent evidence. The parent remains default and 0064 provisional. See [`experiments/0072-frozen-0064-openbible-vietnamese-results.json`](experiments/0072-frozen-0064-openbible-vietnamese-results.json).

Read-only analysis 0073 found that the centered 0008 and 0064 bias patches have cosine similarity 0.756; 0064's centered norm is 70.3% of 0008's. This describes parameter geometry only and adds no accuracy or generalization evidence. See [`reports/0073-bias-geometry.json`](reports/0073-bias-geometry.json) and [`scripts/analyze_bias_geometry_0064.py`](scripts/analyze_bias_geometry_0064.py).

Experiment 0074 independently re-materialized candidate 0064 from the parent and patch: the checkpoint SHA-256 matched the registered hash and only the intended bias tensor changed. This verifies the released artifact, not its accuracy. See [`reports/0074-materialization-verification.json`](reports/0074-materialization-verification.json).

Candidate 0013 is now included as an experimental VIVOS fine-tune. It used 3,000 utterances from 12 training speakers for one epoch, but has no ASR evaluation; do not treat it as a validated candidate or replace the parent. Its artifact has separate CC BY-NC-SA 4.0 terms because it was trained on VIVOS. See [`models/candidates/0013-vivos-last-stack-joiner/README.md`](models/candidates/0013-vivos-last-stack-joiner/README.md).

Experiment 0075 compared frozen 0064 with the parent on all 857 utterances in the official FLEURS vi_vn test split. CER decreased by 0.117 pp (95% paired speaker-cluster CI [−0.180, −0.054]); WER increased by 0.054 pp (CI [−0.046, +0.160]). The rerun parent metrics exactly matched 0040. This split was already evaluated for 0008, so 0075 is a reused-corpus diagnostic rather than an untouched replication. Keep the parent default and 0064 provisional. See the [reproduction notes](scripts/0075-eval-notes.md), [`experiments/0075-frozen-0064-fleurs-test-results.json`](experiments/0075-frozen-0064-fleurs-test-results.json), [`reports/fleurs-0075-aggregate.json`](reports/fleurs-0075-aggregate.json), and the [execution provenance amendment](experiments/0075-amendment-02-execution-provenance.json).

Experiment 0078 compared frozen candidate 0064 with the parent on all 2,579 utterances from 11 previously unused VIVOS train speakers. CER changed by −0.0053 percentage points (95% speaker-cluster CI [−0.0261, +0.0113]); WER changed by +0.0076 pp (CI [−0.0198, +0.0326]). Both intervals include zero. This is a small, mixed diagnostic on prepared read speech within a corpus already studied, not an untouched replication. No test data were accessed; the parent remains the default and 0064 provisional. See the [0078 preregistration](experiments/0078-preregistration-frozen-0064-vivos-fresh-speakers.json), [results](experiments/0078-frozen-0064-vivos-fresh-speakers-results.json), and [aggregate report](reports/vivos-0078-aggregate.json).

Dataset audit 0079 reviewed new conversational/noisy Vietnamese sources. VLSP ASR-T2 is a promising access-gated lead, but its terms must be confirmed before any data access; the ASR-T1 agreement does not cover it. VietSpeech and BUD500 need rights/provenance clarification, while SpeechData.ai is commercial. No data were downloaded or requested. See [`docs/DATASET_AUDIT_0079.md`](docs/DATASET_AUDIT_0079.md).

Follow-up dataset audit 0080 found VinBigdata announced a community release of 100 hours, including about 80 hours of spontaneous speech with manual transcripts. The owner announcement does not state a specific license or evaluation rights, and third-party mirrors show conflicting license tags. No data were downloaded; do not use it until the owner terms are clear. See [`docs/DATASET_AUDIT_0080.md`](docs/DATASET_AUDIT_0080.md).

Dataset audit 0081 reviewed DataHive conversational audio and IARPA Babel Vietnamese. DataHive’s CC BY sample has no reference transcripts; Babel is technically suitable but access is controlled by LDC license agreements and fees. Neither was accessed. See [`docs/DATASET_AUDIT_0081.md`](docs/DATASET_AUDIT_0081.md).

Dataset audit 0105 reviewed Shaip's Vietnamese catalog metadata. Public pages conflict on aggregate inventory (577.9 h / 803+ speakers versus 7,700 h), and one general-conversation listing calls the telephonic dialogue “synthetic.” No independent held-out test clusters, transcript QA, or aggregate-score publication terms are documented. It is not eligible on current public evidence; no samples or recordings were accessed. See [`docs/DATASET_AUDIT_0105.md`](docs/DATASET_AUDIT_0105.md).

Dataset audit 0106 rechecked VLSP 2020/2021 ASR-T2. Both are relevant noisy/spontaneous historical benchmarks, but the T2 tests were released to challenge participants and already have public system scores; speaker/session grouping, transcript QA, and source-specific evaluation/reporting rights remain undocumented. The VLSP resource hub requires a signed access form. Neither is a fresh independent test on current public evidence. No data or samples were accessed. See [`docs/DATASET_AUDIT_0106.md`](docs/DATASET_AUDIT_0106.md).

Dataset audit 0107 reviewed VLSP 2025 ASR/SER and a Qovia Vietnamese corpus listing. VLSP 2025 public/private tests have published scores and the participant report describes adapting post-processing to public-test predictions; it is benchmark-exposed. Qovia advertises 100 hours across conversation/interview/media but omits speaker clusters, transcript QA and clear usage terms; its illustrative transcript fields have an apparent language-label mismatch. Neither clears the independent-test gate. No audio or samples were accessed. See [`docs/DATASET_AUDIT_0107.md`](docs/DATASET_AUDIT_0107.md).
