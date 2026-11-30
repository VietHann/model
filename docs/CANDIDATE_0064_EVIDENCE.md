# Evidence summary for candidate 0064

**As of:** 2026-11-30

**Candidate:** frozen `0064-larger-data-joiner-output-bias`

**Decision:** provisional CER-focused Pareto candidate; the immutable parent remains the default.

All deltas below are candidate-minus-parent percentage points (pp); negative values favor candidate. Results from different corpora are listed separately and are not pooled.

## Candidate artifact

Candidate 0064 changes only the 2,000-element `joiner.output_linear.bias`. It was fitted in one preregistered 600-step pass on 600 FLEURS train utterances from 300 speakers. Evaluation used 480 other FLEURS train utterances from 240 speakers, with no speaker or normalized-reference overlap between fit and evaluation.

| FLEURS 0064 evaluation | WER delta (95% speaker-cluster CI) | CER delta (95% speaker-cluster CI) | Notes |
|---|---:|---:|---|
| 480 utterances / 240 speakers | +0.066 [−0.014, +0.153] | **−0.088 [−0.175, −0.010]** | Same-source read speech. The preregistered retention gate passed; this does not establish cross-domain generalization. |

The patch is `artifacts/candidates/0064-joiner-output-bias.pt` (SHA-256 `8acbcd7da571eb66e6b7878e1ec41605936dd69fdb1611b09315c9b34205216a`). Applying it to the parent yields checkpoint SHA-256 `6e1ba9558a3ebc0552caae4ae3976272996925390b45bac9a107a723fb8d5aff`; the parent checkpoint SHA-256 is `7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2`.

**Training-data provenance:** The upstream model card lists evaluation benchmarks but does not publish the training mixture or a split-level overlap audit. A separate fine-tuned derivative reports its own use of FLEURS/VietMed and some test-text overlap; that information cannot be attributed to the official base checkpoint. Treat pretraining overlap as unknown. See [provenance audit 0082](MODEL_PROVENANCE_AUDIT_0082.md) for the source review.

To materialize the candidate checkpoint, first obtain the parent checkpoint under its upstream MIT terms, then run:

```bash
python scripts/materialize_bias_candidate.py \
  --model-dir /path/to/gipformer1.5-68M-rnnt \
  --patch artifacts/candidates/0064-joiner-output-bias.pt \
  --output-dir /tmp/0064-larger-data-joiner-output-bias
```

The script verifies the parent hash and writes candidate metadata with the resulting checkpoint hash.

## External and domain diagnostics

Experiment 0075 also compared frozen 0064 on the complete official FLEURS test split: WER +0.054 pp (95% speaker-cluster CI [−0.046, +0.160]); CER −0.117 pp (CI [−0.180, −0.054]). Rerunning the parent reproduced the exact 0040 metrics. This test was already used for 0008, and candidate 0064 was developed after those earlier FLEURS results were known. Treat it as a reused-corpus diagnostic only; it is not independent or new-domain evidence and must not be used to tune or select a candidate. Execution source hashes and comparison with the vendored inference code are recorded in experiment 0075 amendment 02. See `experiments/0075-frozen-0064-fleurs-test-results.json` and `reports/fleurs-0075-aggregate.json`.

Experiment 0065 compared the frozen patch on four already-local cohorts. All four had previously been scored for candidate 0008; they were new only for candidate 0064. These are not untouched research benchmarks.

| Cohort | Items / clusters | WER delta, pp (95% CI) | CER delta, pp (95% CI) | Scope and limitation |
|---|---:|---:|---:|---|
| VIVOS official test | 760 / 19 | +0.039 [−0.051, +0.144] | +0.024 [−0.015, +0.068] | Quiet prepared read speech; no clear change. |
| VietMed test | 3,437 / 27 | +0.026 [−0.036, +0.088] | **−0.070 [−0.125, −0.002]** | Medical domain; provenance caveat; not a clinical safety test. |
| DNU-ViSpeech v1.1 test | 3,345 / 4 | **−0.029 [−0.058, −0.002]** | −0.036 [−0.083, +0.009] | Official normalizer; only four clusters and speaker/recording shifts are confounded. |
| ViMD fixed regional sample | 120 / 60 | +0.170 [−0.018, +0.357] | +0.084 [−0.105, +0.269] | Balanced 40 per region, broadcast speech; macro intervals include zero. South-region WER rose +0.356 pp [+0.041, +0.699] on 40 items. |

Two further frozen comparisons used cohorts previously evaluated for candidate 0008, so the results are new only for 0064:

| Diagnostic | Items / clusters | WER delta, pp (95% CI) | CER delta, pp (95% CI) | Scope and limitation |
|---|---:|---:|---:|---|
| Speech-MASSIVE validation (0071) | 1,978 / 28 | +0.006 [−0.067, +0.080] | **−0.110 [−0.241, −0.004]** | Prompted SLU reading, not spontaneous dialogue or final test; validation references may not always match audio perfectly. |
| OpenBibleTTS Vietnamese test (0072) | 1,523 / 2 | +0.078 (point estimate only) | −0.055 (point estimate only) | Held-out verses but both automatic speaker labels overlap train; no meaningful speaker CI. Narrow scripture domain. |

Experiment 0068 also scored the complete FOSD v4 release: 25,921 mixed-source items, WER delta −0.031 pp and CER delta −0.108 pp. This corpus has no documented held-out split or speaker IDs and reports only full-corpus point estimates; audio-source and model-pretraining overlap are unknown.

Experiment 0078 compared frozen 0064 on all 2,579 utterances from 11 VIVOS train speakers absent from earlier project manifests. WER delta was +0.0076 pp (95% speaker-cluster CI [−0.0198, +0.0326]); CER delta was −0.0053 pp (CI [−0.0261, +0.0113]). Both intervals include zero. This is new-speaker evidence within a corpus already studied for 0008, not an untouched corpus replication; the sample is prepared read speech and pretraining overlap is unknown. Do not use this result to tune or promote 0064.

## Reading these results

Candidate 0064 has a repeated CER-favorable signal on FLEURS and smaller CER-favorable point estimates on VietMed, Speech-MASSIVE, OpenBibleTTS, and FOSD. The new-speaker VIVOS 0078 result is close to zero for both metrics, with both intervals crossing zero; CER is also uncertain on the other VIVOS, DNU, and ViMD checks. WER is mixed: the FLEURS, VietMed, VIVOS, Speech-MASSIVE, OpenBibleTTS, and ViMD point estimates are unfavorable; DNU and FOSD are favorable, with their own important limitations. The South-region ViMD result is a narrow warning signal, not a population estimate.

These corpora differ in domain, split quality, annotation, normalization, cluster count, and whether they were previously used for candidate 0008. Do not pool them or count favorable point estimates as independent votes. The evidence supports keeping 0064 as a provisional CER-focused option; it does not show that 0064 is a generally better model. Preserve the original parent as the default. Do not tune or select 0064 using any cohort listed here.

## Source records

- FLEURS fit and evaluation: `experiments/0064-preregistration-more-data-joiner-bias.json`, `experiments/0064-more-data-joiner-bias-results.json`, `reports/fleurs-0064-aggregate.json`.
- External cohorts: `experiments/0065-preregistration-frozen-0064-external.json`, `experiments/0065-frozen-0064-external-results.json`, `reports/0065-external-aggregate.json`.
- FOSD: `experiments/0068-preregistration-frozen-0064-fosd.json`, `experiments/0068-frozen-0064-fosd-results.json`, `reports/fosd-0068-aggregate.json`.
- Speech-MASSIVE: experiment 0071 preregistration, amendments, and `reports/speech-massive-0071-aggregate.json`.
- OpenBibleTTS: experiment 0072 preregistration and `reports/openbible-0072-aggregate.json`.
- Patch geometry: read-only experiment 0073 in `reports/0073-bias-geometry.json`, reproducible with `scripts/analyze_bias_geometry_0064.py`; no audio, references, or evaluation outputs were used.
- Materialization integrity: experiment 0074 in `reports/0074-materialization-verification.json`, reproducible with `scripts/verify_materialized_candidate.py` when the parent checkpoint and released patch are available.
- Previously used official FLEURS test: experiment 0075 preregistrations, execution amendments, aggregate-only report, and `scripts/0075-eval-notes.md`.
- New-speaker VIVOS diagnostic: experiment 0078 preregistration, amendments, `experiments/0078-frozen-0064-vivos-fresh-speakers-results.json`, and `reports/vivos-0078-aggregate.json`.
