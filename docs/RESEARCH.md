# Research notes: LLM-guided ASR evolution

Research snapshot: 2026-11-29. Conclusions below distinguish published methods from hypotheses for this model. WER tables in the model card are publisher-reported; they are not a locally reproduced baseline.

## Evidence and applicability

| Direction | Mechanism and evidence | Cost / limits | Gipformer fit |
|---|---|---|---|
| Weight-space programming (WSP) | An LLM inspects parameter/behavior evidence, proposes executable parameter changes, then evaluates them. Current WSP evidence is very new and predominantly non-ASR; it does not establish reliable Vietnamese ASR gains. Small edits can still cause broad regressions. | Low compute for a single deterministic patch, potentially high iteration/evaluation cost. Requires strict held-out controls, same-budget random/optimizer controls, and immutable snapshots. | Treat as an experimental arm, not a default optimizer. Start with a tiny, named tensor subset and paired validation. |
| Mechanistic interpretability | Intervention and activation tracing can connect internal components to behavior, but activation correlation alone does not prove causal responsibility. | Hooks/caches add runtime and memory; attention visualization is not a causal explanation. | Trace encoder stages and predictor/joiner inputs on categorized errors. Prefer ablation/patching tests before editing weights. |
| Network morphism / Net2Net | Function-preserving widening/deepening transfers a trained function into a larger topology, then allows training to use new capacity. Net2Net reports faster transfer in image models; Network Morphism formalizes broader transformations. | Transformation is architecture-specific; preserving function does not itself improve quality. Fine-tuning still costs training data and compute. | Possible after source/config reconstruction. Zipformer subsampling, multi-rate stacks and RNN-T interfaces make generic surgery unsafe. |
| Pruning | Magnitude/structured pruning removes low-importance parameters or structures; RNN-T research also prunes the training lattice to reduce training memory/compute. | Weight sparsity may not speed dense hardware; quality recovery often requires training. Lattice pruning is a training method, not a direct checkpoint compression recipe. | Profile first. Compare structured changes and quantized ONNX runtime separately from PyTorch weight edits. |
| NAS / evolutionary search / AutoML | Search over candidate architectures/hyperparameters using validation metrics and resource constraints. | Search can consume large budgets and overfit validation; reproducibility needs fixed seeds and explicit budgets. | Not a first step on a T4. Begin with decoding controls and a small, pre-registered candidate set. |
| ASR decoding / RNN-T | RNN-T combines acoustic encoder, autoregressive predictor, and joint network; decoding choices can change WER without changing learned weights. The released inference code exposes greedy and modified beam search. | Beam search trades latency for accuracy and can change insertion/repetition patterns. | Mandatory control arm before claiming weight or architecture gains. |

## Primary references and implementation sources

- Gipformer source and inference: [author repository](https://github.com/ggroup-ai-lab/gipformer), [PyTorch inference source](https://github.com/ggroup-ai-lab/gipformer/blob/main/infer_pytorch.py), [model card/checkpoint](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt).
- Zipformer: [Zipformer: A Faster and Better Encoder for Automatic Speech Recognition](https://arxiv.org/abs/2310.11230) and [icefall implementation](https://github.com/k2-fsa/icefall).
- RNN-T: Graves, [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711).
- Pruned RNN-T: [Pruned RNN-T for fast, memory-efficient ASR training](https://arxiv.org/abs/2206.13236). This concerns training lattice pruning; do not confuse it with pruning model weights.
- Net2Net: [Accelerating Learning via Knowledge Transfer](https://arxiv.org/abs/1511.05641). Function-preserving transformations; results are not ASR-specific.
- Network Morphism: [Wei et al. (ICML 2016)](https://proceedings.mlr.press/v48/wei16.html). Function-preserving depth/width/subnet transformations; requires layer-specific equations.
- ASR metric toolkit: [jiwer](https://github.com/jitsi/jiwer) provides WER/CER utilities, but Vietnamese normalization policy must be defined locally and reported alongside raw text.
- Metric convention from experiment 0024: report case-sensitive raw string metrics as formatting diagnostics only when hypothesis/reference casing conventions differ. For lexical ASR quality, report case-insensitive WER/CER with punctuation policy stated; preserve a lowercased, punctuation-retaining view when punctuation behavior itself matters. Historical preregistered results remain as originally scored.
- Number normalization implementation: [vietnormalizer](https://github.com/nghimestudio/vietnormalizer) documents number, date, unit, currency, and percentage verbalization. We pin version 0.2.3 as a secondary spoken-form scoring proxy, not as verified parity with Gipformer's private benchmark scorer.

## Critical appraisal

The fashionable WSP framing is not enough evidence to justify direct editing here. ASR errors arise from acoustics, tokenization, predictor priors, decoding and annotation conventions; a transcript-only metric cannot localize their cause. Any LLM-proposed edit must be compared against (a) unchanged model, (b) decoding-only tuning, and (c) an equal-budget non-LLM search or random direction. Selection happens on validation only; final test is run once after candidate freeze. A small public benchmark gain can also reflect overlap with original training data, so dataset provenance and speaker/audio deduplication matter.

## Dataset and privacy policy

The model card lists public benchmark families including Common Voice, FLEURS, VLSP, VIVOS, and domain-specific Vietnamese sets, but availability and licenses differ by version. Audit each dataset card/license and split provenance before downloading. Do not use any test split for discovery. Keep supplied/customer audio local unless the user explicitly authorizes external processing. This workspace contains FLEURS vi_vn dev plus speaker-disjoint subsets of its public train split. The official FLEURS test was evaluated once after candidate freeze in experiment 0040 and is spent; no customer audio was used.
