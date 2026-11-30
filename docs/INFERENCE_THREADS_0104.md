# Experiment 0104: ONNX INT8 thread-count sweep

Status: completed; runtime-only. The preregistered sweep ran two complete measured passes per thread setting on the same 361 FLEURS vi_vn dev utterances and Tesla T4, with ten warmup utterances per pass. The two passes were pooled (722 item timings per setting). References and hypotheses were discarded; no accuracy metric was computed.

## Results

| Sherpa `num_threads` | Median latency | P95 latency | Aggregate RTF |
|---:|---:|---:|---:|
| 1 | 368 ms | 621 ms | 0.0326 |
| 2 | 349 ms | 572 ms | 0.0308 |
| 4 | 551 ms | 838 ms | 0.0485 |
| 8 | 1,187 ms | 1,790 ms | 0.1029 |

Two threads had the lowest pooled median and p95, approximately 5% and 8% below one thread. Four threads were about 50% slower at the median, and eight threads about 223% slower. This does not show that two threads are reliably better: there are only two passes per setting, and the report intentionally retains pooled aggregates rather than pass-level or per-utterance timings. Higher thread counts clearly did not improve latency in this one environment.

A read-only check after the sweep, in the same persistent container, found four visible CPUs (`nproc=4`, affinity `0-3`, cgroup quota `400000/100000`, or 4 CPU cores). Thus eight threads exceeded the available CPU quota, and four threads used all of it. This is relevant context for the slow 4/8-thread measurements, but the limits were not sampled during each pass and do not prove the cause; the aggregate report records when this audit was collected.

The setting is Sherpa's inference-thread count (`num_threads` in its offline model configuration; see [Sherpa-ONNX Offline ASR configuration](https://k2-fsa.github.io/sherpa/onnx/c-api/html/offline_asr.html)). This changes scheduling for all applicable runtime work, so the sweep does not isolate the CPU quantized operators identified in experiment 0103. The 0103 profile makes CPU work a reason to investigate thread count, but it does not establish that those operators alone caused the differences here.

## Limits and reproducibility

- One Tesla T4, one model/runtime build, and an already familiar public dev split; this adds latency evidence only.
- Two measured passes per setting were pooled. No confidence interval or significance test is claimed.
- The run order was preregistered and interleaved: 4, 1, 8, 2, 2, 8, 1, 4.
- Results do not support a general production recommendation or any accuracy claim.

See the aggregate-only [report](../reports/0104-int8-thread-sweep.json), [runner](../scripts/benchmark_int8_threads_0104.py), and [preregistration](../experiments/0104-int8-cpu-thread-sweep-preregistration.json).
