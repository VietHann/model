# Model audit 0100: NghiASR and VietCasual claims

Date: 2026-11-30  
Status: checkpoint lead only; not suitable for comparative scoring yet

## Findings

The [NghiASR model card](https://huggingface.co/NghiMe/NghiASR) describes a Zipformer transducer released as ONNX FP32 and INT8, with a 2,000-token BPE model and `tokens.txt`. It reports 8.22% WER for an exp7 checkpoint on a combined VietCasual A+B set (2,000 items), and lists a separate VietASR Iteration 3 ONNX model at 25.79% WER. The reported setup uses case-sensitive normalized text and a local WER script. The model card has no visible license metadata or linked source repository for the evaluation code/data. The live model repository currently contains six ONNX graphs plus two tokenizer assets, but no PyTorch checkpoint, dataset manifest, or prediction table.

I fetched only the public 24.7 kB token inventory at model revision `6192fa584da79827c6325961521ac742a70befb8` and compared it with the local Gipformer `tokens.txt`. Both contain 2,000 entries, but only five token strings retain the same numeric ID; 1,388 strings occur in both inventories at different IDs, and each inventory has 607 strings absent from the other. The inventories are not interchangeable despite having the same size. This comparison used no audio or model weights. Local token file SHA-256: `f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15`; NghiASR token file SHA-256: `af1d9ec6a7ac9c92e06b194099c334392afd3f84da00e91e08eb9f0c7a7484c0`.

The card says training may include Vietnamese cuts, VietCasualSpeech, VietCetera, VietSuccess, and mixed data; it does not give a pinned training manifest. The A/B test naming suggests two cohorts, but the card does not define their source, speaker/video grouping, rights, transcript verification, or whether they are disjoint from model training. Its listed VietASR Iteration 3 comparison is also not documented as the same precision, decoding, and preprocessing path as the reported exp7 score. Therefore these results are not directly comparable to this repo's Gipformer results, and the 8.22% figure is not independent evidence for a model change.

## Relevance to this project

The available model is ONNX-only; the project’s current comparison scripts expect the local PyTorch/Icefall model structure. The matching nominal BPE size does not prove token-ID or architecture compatibility; the token-ID comparison positively demonstrates a mismatch. No model weights or audio files were downloaded, and no inference was run.

## Decision

Keep NghiASR as a model lead, not an evaluation result. Reconsider only after obtaining a version-pinned card/repository with a declared model license, exact data and evaluation manifests, source-media authorization, speaker/video-disjoint split details, validated references, and a reproducible common decoding/scoring path. Do not tune this project's candidate from the reported VietCasual numbers.

## Sources

- [NghiASR model card and results table](https://huggingface.co/NghiMe/NghiASR).
- [NghiASR current repository files](https://huggingface.co/NghiMe/NghiASR/tree/main).
- [NghiASR token inventory at the inspected revision](https://huggingface.co/NghiMe/NghiASR/blob/6192fa584da79827c6325961521ac742a70befb8/tokens.txt).
