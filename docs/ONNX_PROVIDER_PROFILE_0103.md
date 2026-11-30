# Experiment 0103: ONNX Runtime provider placement

Status: completed; diagnostic profile only. The preregistered protocol used synthetic tensors for ten measured runs per graph after one warmup. No audio, references, or hypotheses were read.

## Findings

| Graph | CUDA node events / cumulative duration | CPU node events / cumulative duration | Notable CPU operators |
|---|---:|---:|---|
| Encoder FP32 | 34,067 / 131.9 ms | 15,873 / 12.4 ms | Gather, Unsqueeze, Concat |
| Decoder FP32 | 132 / 21.1 ms | none recorded | — |
| Joiner FP32 | 33 / 9.8 ms | none recorded | — |
| Encoder INT8 | 49,445 / 94.6 ms | 21,967 / 39.4 ms | MatMulInteger (17.8 ms), DynamicQuantizeLinear (5.3 ms) |
| Decoder INT8 | 209 / 6.2 ms | 22 / 0.43 ms | MatMulInteger, DynamicQuantizeLinear |
| Joiner INT8 | 99 / 1.8 ms | 22 / 0.58 ms | MatMulInteger, DynamicQuantizeLinear |

The encoder INT8 graph has CPU-assigned quantized matrix operations and dynamic quantization, while the FP32 encoder profile records no such CPU operators. INT8 encoder also reports CUDA `MemcpyFromHost` and `MemcpyToHost` events (12.5 ms and 5.1 ms cumulative, respectively). This is a plausible contributor to the earlier INT8 slowdown, but the profile alone does not establish how much it affects end-to-end latency. The other INT8 graphs also place `MatMulInteger` and `DynamicQuantizeLinear` on CPU, though at much smaller totals in these synthetic single-call profiles.

Durations above are sums of profiled node-event durations over ten runs, not wall-clock inference time; node events can overlap and should not be added to estimate total latency. ONNX Runtime documents that CUDA kernel timing requires a build with CUPTI support, so these values are not GPU kernel timings. See [ONNX Runtime profiling tools](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html).

## Limits and reproducibility

- The profile used Python ONNX Runtime 1.28.0 because that version was available from the configured package index. The Sherpa runtime used in experiment 0102 reports 1.28.2; placements may differ across patch versions.
- Synthetic input shapes and values diagnose provider placement; they do not reproduce the sequence of shapes or call counts in transcription.
- Session logs warned that no registered plugin EP device was found for CUDA device 0. CUDA nodes were nevertheless reported in the profile. This environment warning is retained as a caveat.
- ORT also logged 818 added Memcpy nodes for the INT8 encoder graph and three each for the INT8 decoder and joiner. This is a graph-transformation warning, not evidence that all those copies execute on each call.
- This is descriptive evidence from one T4 environment. It does not establish a general INT8 performance result or motivate a model change by itself.

See the aggregate-only [profile report](../reports/0103-onnx-provider-profile.json), [runner](../scripts/profile_onnx_providers_0103.py), and [preregistration](../experiments/0103-onnx-provider-profile-preregistration.json).
