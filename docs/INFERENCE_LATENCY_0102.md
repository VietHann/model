# Experiment 0102: matched-device inference latency

Status: completed; runtime only. Preregistered at `experiments/0102-inference-latency-preregistration.json`; amendment 0102-01 documents an incomplete Icefall path in the first attempt and its restart.

## Results

All arms used the same 361 FLEURS vi_vn dev audio files (149 speakers), greedy decoding, and one Tesla T4. Each arm ran two measured passes after ten warm-up files per pass. The report pools 722 timed clips per arm. Timings include audio loading, feature extraction, encoding, and decoding, and exclude model/process startup.

| Runtime path | Median latency | P95 latency | Aggregate RTF |
|---|---:|---:|---:|
| ONNX FP32, CUDA provider | 143 ms | 232 ms | 0.0126 |
| PyTorch FP32, CUDA | 172 ms | 260 ms | 0.0151 |
| ONNX INT8, CUDA provider | 378 ms | 636 ms | 0.0332 |

In this setup, ONNX INT8's median latency was 2.64× ONNX FP32; PyTorch FP32's median was 1.20× ONNX FP32. These are descriptive results on one machine. They do not show an accuracy difference or support a general hardware-performance claim. ONNX Runtime was explicitly configured with the CUDA provider, but per-operator profiling was not run, so the cause of the INT8 slowdown is unknown.

No hypotheses were saved and no accuracy metrics were computed. FLEURS dev is already familiar project data, so this experiment adds only runtime evidence. The official test split was not accessed.

## Reproducibility

- Aggregate-only report: [`reports/0102-inference-latency.json`](../reports/0102-inference-latency.json).
- Runner: [`scripts/benchmark_latency_0102.py`](../scripts/benchmark_latency_0102.py).
- PyTorch per-item timer now synchronizes CUDA before and after the timed region so asynchronous device work is included.
- Data, checkpoint, tokenizer, Icefall source, runtime versions, and device are hash/version recorded in the report and preregistration.
- The first attempt completed one ONNX FP32 and one ONNX INT8 pass before failing at Icefall import, before PyTorch decoding. Those passes had no saved outputs and were discarded; the full six-pass sequence was restarted under amendment 0102-01.
