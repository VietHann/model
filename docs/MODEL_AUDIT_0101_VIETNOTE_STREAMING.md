# Model audit 0101: VietNote Zipformer streaming system

Date: 2026-11-30  
Status: useful deployment reference; not an independent accuracy benchmark for this repo

## Findings

The [VietNote model card](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming) and [source repository](https://github.com/kaisye/vietnote-asr) describe a 77.7M-parameter causal Zipformer2 RNN-T with 6,144 BPE tokens, 640 ms chunks and 128 frames of left context. The release includes streaming/offline PyTorch and ONNX FP32/INT8 models, plus a separate text-normalization and punctuation pipeline. The project reports roughly 27× real-time speed on one CPU core for streaming INT8, but that is a project-reported measurement and has not been reproduced here.

The model card declares the weights CC BY-NC-SA 4.0, citing CC BY-NC-SA training sources; code is Apache-2.0. It states that weights downloaded before 2026-11-25 were Apache-2.0, so any future artifact use must pin the exact revision and license that accompanied that snapshot. The training mix includes FLEURS and VIVOS train splits, collected Vietnamese-English speech, synthetic speech, public data, and some non-shareable material; some labels are automatic. The card says VietMed and GigaSpeech2 were not used in training.

The reported accuracy results do not provide fresh evidence for this project. Its FLEURS result uses all 857 official test sentences, which this project already spent in experiment 0040; do not rerun or tune against that split. VIVOS and VietMed test sets are also already spent here. The card says the code-switch development set uses the same sources as training and therefore favors VietNote. It reports a useful streaming latency/accuracy tradeoff, but the current project lacks a new authorized code-switch test with independent speaker/video groups. The 6,144-token vocabulary and causal streaming architecture also differ from this project's 2,000-token offline Gipformer, so weights and token IDs are not drop-in compatible.

## Decision

Treat VietNote as a strong reference for future streaming deployment and post-processing design, not as evidence that it is more accurate than Gipformer on a fresh cohort. Do not use its FLEURS/VIVOS/VietMed reported scores for a new model decision. Reconsider an implementation comparison only with a new authorized code-switch cohort, pinned model revision/license, comparable text normalization, and a separately measured latency protocol. No model/audio artifacts were downloaded and no inference was run.

## Sources

- [VietNote Hugging Face model card](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming): architecture, context, token count, license, training data, reported metrics, and limitations.
- [VietNote GitHub repository](https://github.com/kaisye/vietnote-asr): code, streaming interface, model notices, training recipe, and documentation.
