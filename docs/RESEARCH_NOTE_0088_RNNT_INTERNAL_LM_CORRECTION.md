# Research note 0088: internal-LM correction as a decoding-time follow-up

Date: 2026-11-30

## Why revisit decoding

Experiments 0008 and 0064 changed only `joiner.output_linear.bias`; both remain provisional CER-focused tradeoffs. The project has already shown that blank and non-blank output biases interact, and its local traces do not establish a causal mechanism. A separate decoding-time hypothesis is therefore worth recording: some RNN-T domain errors may reflect a mismatch between the model's implicit prediction prior and the target text domain, rather than an acoustic-model defect.

## Literature

Zhou et al. formulate RNN-T language-model integration as combining the acoustic-conditioned RNN-T posterior with an external LM while subtracting an estimate of the RNN-T's internal LM (ILM). Their paper compares density-ratio and neural ILM estimates, including estimates that reuse the prediction/joint network with the encoder contribution removed or replaced by a global representation. The method is a decoding-time correction with fixed base-model parameters; their systematic evaluations are on LibriSpeech and TED-LIUM, not Vietnamese Gipformer. Their derivation also emphasizes that ordinary RNN-T normalizes over labels plus blank, while the ILM is defined over non-blank labels, so a naive token-prior subtraction can change blank behavior unintentionally.

Zeyer et al. likewise report ILM prior correction for an RNN-T transducer, but their architecture has a separate non-blank label distribution, making LM estimation/integration easier than in a standard blank-inclusive Gipformer joiner. Unni et al. describe a different approach, acoustic LOOKAHEAD, to reduce text-prior-driven hallucinations; this requires changing how the prediction representation uses future acoustic context and is not a simple post-training patch for the released model.

## Fit to this repository

The workspace's Icefall checkout (`runtime/icefall`, revision `380850824c...`) contains `pruned_transducer_stateless2/beam_search.py::fast_beam_search_one_best`, which accepts `ilme_scale`. Static review found that its implementation computes a full-vocabulary ILM softmax and subtracts ILM log-probabilities from blank as well as label scores. This differs from Zhou et al.'s formulation: their ILM is normalized over nonblank labels, and the ILM/LM factor is applied only when a label is emitted; blank has a multiplicative factor of one (equations 5–7). Do not use that Icefall helper for this experiment's nonzero ILME scales without changing its scoring.

The vendored `vendor/gipformer/infer_pytorch.py` wrapper now exposes `fast_beam_search` with optional `--ilme-scale`, alongside the existing greedy and modified-beam methods. It uses a local adaptation of Icefall's k2 stream search, with an explicit decoding graph and configurable beam/state/context limits. The wrapper keeps the checkpoint fixed and estimates the ILM with a zero encoder vector; graph/token compatibility and runtime behavior still need to be checked on a non-study sample. Do not approximate the correction by subtracting the existing learned joiner bias; that is not an ILM estimate.

If the API supports it, a small preregistered development sweep would need to:

1. Freeze parent and candidate checkpoints and the inference/runtime versions.
2. Estimate ILM scores with a method justified for this standard blank-inclusive RNN-T, explicitly handle blank and EOS terms, and verify numerical behavior on synthetic logits.
3. Compare uncorrected decoding, a blank/length-reward control, and ILM correction with the same beam, candidate set, and normalization.
4. Freeze scales on a discovery split and evaluate once on untouched speakers; report WER, CER, insertion/deletion/substitution, decode time, and paired speaker-cluster uncertainty.
5. Keep all prior spent official test splits out of tuning and selection. A read-speech-only result would remain narrow evidence and cannot justify a conversational robustness claim.

## Go/no-go

The wrapper integration and its required scale-zero preflight are complete; this remains a research hypothesis, not an accuracy result. On two non-study public FLEURS vi_vn dev items, the corrected wrapper loaded the frozen checkpoint, built the trivial k2 graph, and decoded successfully at scale 0. Its output exactly matched the pre-amendment Icefall helper on CPU and GPU, and the registered inference runner completed a GPU scale-zero decode with the same output as the prior wrapper. This clears only the implementation gate before sample materialization. Nonzero ILME scoring, numerical behavior at nonzero scales, and any accuracy benefit remain unverified. The preregistered scale sweep still requires fresh eligible speakers; existing spent test splits remain excluded. See Amendment 02 and [`reports/0089-nonstudy-scale-zero-preflight.json`](../reports/0089-nonstudy-scale-zero-preflight.json).

## Wrapper integration status

The vendored inference entry point exposes `fast_beam_search` and optional `--ilme-scale` (default `0`). A static audit found the upstream helper's full-vocabulary blank subtraction did not match the cited formulation. The wrapper now has a local k2 stream-search implementation that estimates ILM logits with a zero encoder vector, normalizes over nonblank labels only, subtracts only from nonblank RNN-T scores, and leaves blank scores unchanged. It builds the trivial decoding graph once per invocation and retains configurable beam/state/context limits. The local search adaptation is attributed to Icefall and its Apache-2.0 license is included. The scale-zero path has now been runtime-verified on two non-study dev items, including GPU inference and parity with the pre-amendment wrapper. This does not verify nonzero-scale scoring or accuracy; no registered cohort has been materialized.

Further static interface inspection confirms the local Zipformer `AsrModel` exposes `forward_encoder`; its `Decoder.forward` accepts `need_pad=False` and carries `blank_id`, `context_size`, and `vocab_size`; and its `Joiner` exposes `encoder_proj`, `decoder_proj`, and `forward(..., project_input=False)` with logits over the full vocabulary. These match the call pattern in Icefall's fast-beam/ILME helper. The wrapper now imports greedy, modified-beam, and fast-beam methods through the same package-qualified `pruned_transducer_stateless2.beam_search` module, which is under the Icefall ASR root added to `sys.path`; this removes dependence on an ambient top-level `beam_search` module. Scale-zero runtime decoding confirms this integration can load the model and graph, but does not verify the nonzero ILME correction.

The PyTorch FLEURS runner also accepts `--decoding-method fast_beam_search` and forwards `--ilme-scale`, beam, context, and state limits. Its output records those settings and chooses a decoder-specific default report path, retaining the existing greedy report filename. Example command (not run):

```bash
python scripts/evaluate_pytorch_fleurs.py \
  --decoding-method fast_beam_search \
  --ilme-scale 0.2 \
  --fast-beam 20 --max-contexts 8 --max-states 64 \
  --output reports/fleurs-dev-pytorch-ilme-020.json
```

This runner defaults to the FLEURS dev split. It is suitable for implementation checks only; it does not by itself provide fresh or independent evidence, and spent evaluation splits must remain excluded from tuning.

## Experiment 0089 preregistration

Experiment 0089 preregisters a scale sweep on two FLEURS vi_vn train cohorts: discovery and confirmation, each 400 utterances from 200 speakers, with two utterances per speaker. Selection excludes speaker IDs, filenames, and normalized references from ten hash-pinned prior FLEURS train manifests, and the cohorts must also be mutually disjoint. The selector pins the source metadata and audio archive hashes. Its metadata-only precursor inventory found enough eligible speakers, but the new seed's sample has not been materialized or inspected. Amendment 01 corrects the ILME scoring method before cohort materialization or inference: normalize the ILM over nonblank labels and leave blank scores unchanged. Amendment 02 records successful scale-zero preflight on non-study FLEURS dev audio before any cohort materialization. The registered scales and sample/analysis rules are unchanged.

The parent checkpoint remains frozen. The preregistered comparison uses fast beam search (beam 20, max contexts 8, max states 64) and ILME scales 0, 0.05, 0.1, 0.2, and 0.4. Scale selection is limited to discovery under the registered WER guardrail; the single selected scale is compared with scale zero once on confirmation. The selector and analysis script hashes, plus inference runner/wrapper hashes, are recorded in the preregistration. The inference runner records the loaded checkpoint SHA256; the analysis script requires the frozen parent hash, unpatched FP32 settings, paired filenames/speakers/references, and complete 400-item cohorts before applying the WER guardrail or producing the one-shot confirmation summary with paired speaker-cluster bootstrap. Amendments 01 and 02 record the scoring-method correction and successful scale-zero preflight before any cohort materialization. No registered cohort has been materialized or scored; nonzero scales remain unrun. This is only a same-source read-speech study plan; pretraining overlap is unknown, and the official FLEURS test remains excluded. See [`experiments/0089-preregistration-ilme-fleurs-fresh-speakers.json`](../experiments/0089-preregistration-ilme-fleurs-fresh-speakers.json), [`experiments/0089-amendment-01-nonblank-ilme-correction.json`](../experiments/0089-amendment-01-nonblank-ilme-correction.json), [`experiments/0089-amendment-02-nonstudy-scale-zero-preflight.json`](../experiments/0089-amendment-02-nonstudy-scale-zero-preflight.json), [`reports/0089-nonstudy-scale-zero-preflight.json`](../reports/0089-nonstudy-scale-zero-preflight.json), [`scripts/prepare_ilme_0089.py`](../scripts/prepare_ilme_0089.py), and [`scripts/analyze_ilme_0089.py`](../scripts/analyze_ilme_0089.py).

## References

- Zhou, Zheng, Schlüter, and Ney. 2021. [On Language Model Integration for RNN Transducer based Speech Recognition](https://arxiv.org/abs/2110.06841).
- Zeyer, Merboldt, Michel, Schlüter, and Ney. 2021. [Librispeech Transducer Model with Internal Language Model Prior Correction](https://www.isca-archive.org/interspeech_2021/zeyer21_interspeech.html), Interspeech 2021, doi:10.21437/Interspeech.2021-1510.
- Unni, Mittal, Jyothi, and Sarawagi. 2023. [Improving RNN-Transducers with Acoustic LookAhead](https://www.isca-archive.org/interspeech_2023/unni23_interspeech.html), Interspeech 2023.
- Project history: [`docs/ROADMAP.md`](ROADMAP.md), experiments 0008, 0009, 0010, 0012, 0052, 0064 and analysis 0073.
- Local implementation evidence: `runtime/icefall/egs/librispeech/ASR/pruned_transducer_stateless2/beam_search.py` (`fast_beam_search_one_best`, `fast_beam_search`; workspace checkout revision `380850824c01049cedcc6cd667fdbc6fd372496`).
- Current model inference wrapper: `vendor/gipformer/infer_pytorch.py` (`from beam_search import greedy_search_batch, modified_beam_search`).
