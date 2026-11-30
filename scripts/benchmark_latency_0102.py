#!/usr/bin/env python3
"""Run preregistered, runtime-only Gipformer latency comparison (experiment 0102)."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "0102-inference-latency-preregistration.json"
AMENDMENT = ROOT / "experiments" / "0102-amendment-01-icefall-runtime-path.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q, method="linear"))


def discover_files(research_root: Path) -> tuple[list[Path], list[float]]:
    split = research_root / "datasets" / "fleurs_vi" / "dev"
    paths = sorted((split / "audio" / "dev").glob("*.wav"))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} registered FLEURS dev audio files")
    durations = []
    import soundfile as sf

    for path in paths:
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 1 or info.duration <= 0:
            raise ValueError(f"Unexpected audio format in registered dev set: {path.name}")
        durations.append(float(info.duration))
    return paths, durations


def build_env(research_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    package_paths = [
        research_root / ".venv-pytorch" / "lib" / "python3.13" / "site-packages",
        research_root / "upstream" / "gipformer" / ".venv" / "lib" / "python3.13" / "site-packages",
        research_root / "runtime" / "icefall",
        research_root / "runtime" / "icefall" / "egs" / "librispeech" / "ASR",
        research_root / "runtime" / "icefall" / "egs" / "librispeech" / "ASR" / "zipformer",
    ]
    env["PYTHONPATH"] = os.pathsep.join(map(str, package_paths)) + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def run_torch_pass(paths: list[Path], warmup_count: int, research_root: Path,
                   model_dir: Path, icefall_dir: Path, env: dict[str, str]) -> list[dict[str, float]]:
    source = ROOT / "vendor" / "gipformer" / "infer_pytorch.py"
    ordered = paths[:warmup_count] + paths
    command = [
        sys.executable, str(source), "--model-dir", str(model_dir), "--device", "cuda",
        "--decoding-method", "greedy_search", "--icefall-dir", str(icefall_dir),
        "--audio", *map(str, ordered),
    ]
    process = subprocess.Popen(command, cwd=research_root, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    rows: list[dict[str, float]] = []
    assert process.stdout is not None
    for line in process.stdout:
        if line.startswith("RESULT_JSON:"):
            # Hypothesis and path are parsed only to discard them immediately.
            item = json.loads(line[len("RESULT_JSON:"):])
            row = {"seconds": float(item["elapsed_seconds"]), "audio_seconds": float(item["audio_seconds"])}
            if len(rows) >= warmup_count:
                rows.append(row)
            else:
                rows.append({"warmup": 1.0})
    # Drain merged stdout/stderr without retaining the inference text output.
    code = process.wait()
    if code:
        raise RuntimeError(f"PyTorch inference failed with exit code {code}; output was not retained")
    if len(rows) != warmup_count + len(paths):
        raise RuntimeError(f"PyTorch pass emitted {len(rows)} results; expected {warmup_count + len(paths)}")
    return rows[warmup_count:]


def make_onnx_recognizer(model_dir: Path, precision: str, threads: int):
    import sherpa_onnx

    suffix = ".int8.onnx" if precision == "int8" else ".onnx"
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / f"encoder{suffix}"),
        decoder=str(model_dir / f"decoder{suffix}"),
        joiner=str(model_dir / f"joiner{suffix}"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cuda",
    )


def decode_onnx_file(recognizer, path: Path) -> tuple[float, float]:
    import soundfile as sf

    started = time.perf_counter()
    samples, sample_rate = sf.read(path, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)
    recognizer.decode_streams([stream])
    _discarded_hypothesis = stream.result.text
    elapsed = time.perf_counter() - started
    return elapsed, len(samples) / sample_rate


def run_onnx_pass(paths: list[Path], warmup_count: int, model_dir: Path,
                  precision: str, threads: int) -> list[dict[str, float]]:
    recognizer = make_onnx_recognizer(model_dir, precision, threads)
    for path in paths[:warmup_count]:
        decode_onnx_file(recognizer, path)
    results = []
    for path in paths:
        seconds, audio_seconds = decode_onnx_file(recognizer, path)
        results.append({"seconds": seconds, "audio_seconds": audio_seconds})
    del recognizer
    return results


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    latencies = [row["seconds"] for row in rows]
    ratios = [row["seconds"] / row["audio_seconds"] for row in rows]
    return {
        "items_per_arm": len(rows),
        "total_audio_seconds_per_arm": sum(row["audio_seconds"] for row in rows),
        "mean_latency_seconds": float(np.mean(latencies)),
        "median_latency_seconds": float(np.median(latencies)),
        "p90_latency_seconds": quantile(latencies, 0.90),
        "p95_latency_seconds": quantile(latencies, 0.95),
        "aggregate_rtf": sum(latencies) / sum(row["audio_seconds"] for row in rows),
        "median_item_rtf": float(np.median(ratios)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--icefall-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "0102-inference-latency.json")
    args = parser.parse_args()

    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    research_root, model_dir, icefall_dir = (p.resolve() for p in (args.research_root, args.model_dir, args.icefall_dir))
    split = research_root / "datasets" / "fleurs_vi" / "dev"
    tsv = split / "dev.tsv"
    archive = split / "dev.tar.gz"
    expected = prereg["dataset"]
    if sha256_file(tsv) != expected["tsv_sha256"] or sha256_file(archive) != expected["audio_archive_sha256"]:
        raise ValueError("FLEURS dev source hash mismatch against preregistration")
    paths, durations = discover_files(research_root)
    list_hash = hashlib.sha256(("\n".join(path.name for path in paths) + "\n").encode()).hexdigest()
    if len(paths) != expected["rows"] or list_hash != expected["sorted_filename_list_sha256"]:
        raise ValueError("FLEURS dev filenames/count mismatch against preregistration")
    if not durations or any(value <= 0 for value in durations):
        raise ValueError("No valid audio durations found")

    artifact_paths = {
        "pytorch_model_sha256": model_dir / "model.pt",
        "onnx_encoder_fp32_sha256": model_dir / "encoder.onnx",
        "onnx_decoder_fp32_sha256": model_dir / "decoder.onnx",
        "onnx_joiner_fp32_sha256": model_dir / "joiner.onnx",
        "onnx_encoder_int8_sha256": model_dir / "encoder.int8.onnx",
        "onnx_decoder_int8_sha256": model_dir / "decoder.int8.onnx",
        "onnx_joiner_int8_sha256": model_dir / "joiner.int8.onnx",
        "bpe_model_sha256": model_dir / "bpe.model",
        "tokens_sha256": model_dir / "tokens.txt",
    }
    for key, path in artifact_paths.items():
        if sha256_file(path) != prereg["checkpoint"][key]:
            raise ValueError(f"Model artifact hash mismatch for {key}")

    env = build_env(research_root)
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    scaling_path = icefall_dir / "icefall" / "transformer_lm" / "scaling.py"
    scaling_hash = sha256_file(scaling_path)
    if scaling_hash != amendment["change"]["scaling_py_sha256"]:
        raise ValueError("Icefall scaler source hash mismatch against registered amendment")
    sherpa_site = research_root / "upstream" / "gipformer" / ".venv" / "lib" / "python3.13" / "site-packages"
    sys.path.insert(0, str(sherpa_site))
    import torch
    import sherpa_onnx

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("Registered CUDA device unavailable; aborting rather than substituting CPU")
    torch.cuda.set_device(0)
    gpu_name = torch.cuda.get_device_name(0)
    if "T4" not in gpu_name:
        raise RuntimeError(f"Registered hardware is a Tesla T4; found {gpu_name}")

    order = prereg["protocol"]["arm_order"]
    results: dict[str, list[dict[str, float]]] = {name: [] for name in set(order)}
    for run_number, arm in enumerate(order, start=1):
        print(f"Starting preregistered pass {run_number}/6: {arm}", flush=True)
        if arm == "pytorch_fp32":
            rows = run_torch_pass(paths, prereg["protocol"]["warmup_files"], research_root,
                                  model_dir, icefall_dir, env)
        elif arm == "onnx_fp32":
            rows = run_onnx_pass(paths, prereg["protocol"]["warmup_files"], model_dir, "fp32", 1)
        else:
            rows = run_onnx_pass(paths, prereg["protocol"]["warmup_files"], model_dir, "int8", 1)
        results[arm].extend(rows)
        print(f"Finished pass {run_number}/6", flush=True)

    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                check=True, text=True, capture_output=True).stdout.strip().splitlines()[0]
    except Exception:
        driver = "unavailable"
    summary = {
        "experiment": "0102",
        "preregistration": "experiments/0102-inference-latency-preregistration.json",
        "amendment": "experiments/0102-amendment-01-icefall-runtime-path.json",
        "attempt_history": {
            "pre_amendment_onnx_passes_discarded": 2,
            "pre_amendment_outputs_saved": False,
            "reported_passes_per_arm": 2,
        },
        "dataset": {"id": expected["id"], "config": expected["config"], "split": expected["split"],
                    "rows": len(paths), "speakers": expected["speakers"], "audio_seconds": sum(durations),
                    "tsv_sha256": sha256_file(tsv), "archive_sha256": sha256_file(archive),
                    "sorted_filename_list_sha256": list_hash, "hypotheses_saved": False,
                    "accuracy_computed": False},
        "checkpoint_hashes_verified": True,
        "icefall": {"revision": amendment["change"]["upstream_revision"],
                    "scaling_py_sha256": scaling_hash},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "torch_cuda": torch.version.cuda, "sherpa_onnx": sherpa_onnx.__version__,
                    "gpu": gpu_name, "gpu_index": 0, "driver": driver, "onnx_provider": "cuda"},
        "arms": {name: summarize(rows) for name, rows in sorted(results.items())},
        "limitations": [
            "Runtime-only measurement; hypotheses were discarded and no accuracy metric was computed.",
            "Uses an already familiar public dev split; it provides no new quality or generalization evidence.",
            "Single-machine timing is descriptive and excludes model/process startup.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["arms"], indent=2))
    print(f"Wrote aggregate-only report: {args.output}")


if __name__ == "__main__":
    main()
