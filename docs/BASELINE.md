# Preliminary measured baseline

Date: 2026-11-29. Model: local Gipformer 1.5 ONNX export. Dataset: `google/fleurs`, `vi_vn`, **dev split only** (361 utterances, 149 speaker IDs, all entries labeled male, 4,299.54 s audio). Dataset card lists CC-BY-4.0. The official test split was not downloaded or accessed. This is a small validation baseline, not the final held-out evaluation; FLEURS is read speech and does not cover call audio, noise, regional balance, or conversational overlap.

All runs use the same order of utterances. Normalized scoring lowercases, strips punctuation, collapses whitespace, and preserves digits. In Vietnamese, this whitespace-token “WER” is closer to syllable error rate than lexical word error rate; CER is also shown. Raw-text metrics are provided to expose punctuation/case mismatches, but they are not a useful speech-content metric because references and predictions differ in orthographic conventions.

An additional spoken-number proxy is now reported because the upstream model card says its benchmark converts numbers to spoken form. It uses `vietnormalizer==0.2.3` (`VietnameseTextProcessor.process_vietnamese_text`) on both sides, followed by the same case/punctuation normalization. This rule-based processor also handles dates, units, and related forms, so it is an auditable proxy rather than a claim of reproducing the authors' undisclosed exact scorer. Keep the digit-preserving and raw scores alongside it.

| Variant | Provider | WER | CER | Raw WER | Raw CER | End-to-end RTF |
|---|---|---:|---:|---:|---:|---:|
| FP32, greedy | CUDA 13 / T4 | 8.025% | 5.397% | 102.304% | 78.366% | 0.0097 |
| PyTorch FP32, greedy | CUDA 13 / T4 | 8.025% | 5.397% | 102.304% | 78.366% | 0.0157 |
| INT8, greedy | CUDA 13 / T4 | 8.324% | 5.530% | 102.478% | 78.612% | 0.0273 |
| INT8, modified beam search (4 active paths) | CPU | 8.295% | 5.547% | 102.497% | 78.637% | Not comparable: initial timer excluded stream acceptance |
| PyTorch FP32, modified beam search (4 active paths) | CUDA 13 / T4 | 7.976% | 5.338% | 102.352% | 78.394% | 0.0610 |

On the spoken-number proxy, the FP32 greedy baseline is 5.942% WER / 3.226% CER. The 44/361 dev utterances containing a digit string score 11.12% WER, compared with 4.97% on the 317 utterances without digit strings. These are utterance-level slices (not isolated numeric entity accuracy), and the proxy's pronunciation rules can still mismatch natural variants.

The paired speaker-cluster bootstrap (10,000 resamples, seed 20261129) estimates INT8 minus FP32 WER at **+0.299 percentage points**, 95% CI **[+0.067, +0.543] pp**; CER delta is +0.133 pp, 95% CI [−0.104, +0.438] pp. On this validation set, FP32 greedy is the better choice. This only establishes a preliminary choice on dev; it does not justify a final generalization claim. INT8 also ran slower than FP32 on this CUDA path, likely because some quantized operators may fall back to CPU; profile individual providers before drawing an optimization conclusion.

FP32 modified beam search reduces digit-preserving WER by just 0.048 pp (speaker bootstrap 95% CI [−0.187, +0.096] pp) and spoken-number proxy WER by 0.028 pp (95% CI [−0.164, +0.111] pp). Its RTF is 0.061 vs 0.0157 for the PyTorch greedy run; these timings use the same per-item timer but include audio reading/resampling, and beam is roughly 3.9x slower by this measure. The confidence intervals include no change, so beam is not promoted and will not be sent to confirmation as a likely winner.

The strict-loaded PyTorch FP32 output is exactly transcript-identical to the FP32 ONNX output on all 361 examples. Its RTF is indicative only: the PyTorch timer includes audio-file loading/resampling, while the ONNX timer starts after file reading. The two numbers are not a matched speed comparison.

INT8 greedy vs modified beam changes normalized WER by only +0.010 percentage points (8.285% to 8.295%); beam decode time on CPU was higher. This is weak evidence for skipping beam search in a latency-sensitive path, but both this result and the older timing require a corrected matched-provider rerun before publication.

## Reproducibility artifacts

### Matched runtime-only rerun (experiment 0102)

The corrected matched-device timing run measured the three greedy paths over two passes of the same 361 FLEURS dev clips. ONNX FP32 had 143 ms median latency and 0.0126 aggregate RTF; PyTorch FP32 had 172 ms and 0.0151; ONNX INT8 had 378 ms and 0.0332. The INT8 path was 2.64× slower than ONNX FP32 in this T4 setup. All ONNX runs explicitly selected CUDA, but operator-level profiling was not done, so the cause is unknown. This adds runtime evidence only; no hypotheses were saved and no accuracy metric was computed. See [experiment 0102](INFERENCE_LATENCY_0102.md) and its [aggregate report](../reports/0102-inference-latency.json).

- `reports/fleurs-dev-fp32-greedy-cuda.json`
- `reports/fleurs-dev-int8-greedy-cuda.json`
- `reports/fleurs-dev-int8-beam.json`
- `reports/fleurs-dev-fp32-vs-int8-bootstrap.json`
- `reports/fleurs-dev-pytorch-fp32-greedy-cuda.json`
- `reports/fleurs-dev-fp32-spoken-numbers.json`
- `reports/fleurs-dev-pytorch-fp32-beam4-cuda.json`
- `reports/fleurs-pytorch-greedy-vs-beam4-bootstrap.json`
- `reports/fleurs-pytorch-greedy-vs-beam4-spoken-bootstrap.json`
- Re-run command: `upstream/gipformer/.venv/bin/python evaluate_fleurs.py --precision fp32 --decoder greedy_search --provider cuda --output reports/fleurs-dev-fp32-greedy-cuda.json`

The ONNX evaluator now defaults to `--provider cuda` to avoid silently selecting CPU when the flag is omitted. A 50-utterance smoke run using that default is recorded in `reports/fleurs-gpu-default-smoke.json`; `nvidia-smi` observed the active inference process on Tesla T4 GPU 0 at about 385 MiB and 4% utilization. This smoke run checks device selection only and is not an independent quality benchmark. The CPU beam row above is an explicitly selected CPU run, not the default baseline path.

## Interpretation and next experiment

The subsequent first weight-edit experiment used train-only token counts and kept the dev set for candidate comparison; it did not establish a reliable WER gain. The next study should target error causes at the acoustic/activation level and validate new interventions on fresh speaker groups. Include numeric and negation slices where annotations support them. All held-out test data remains untouched.
