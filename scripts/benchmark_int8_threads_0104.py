#!/usr/bin/env python3
"""Run the preregistered aggregate-only INT8 thread sweep (experiment 0104)."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "0104-int8-cpu-thread-sweep-preregistration.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_latency_0102 as bench


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "0104-int8-thread-sweep.json")
    args = parser.parse_args()
    research_root, model_dir = args.research_root.resolve(), args.model_dir.resolve()
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    expected = prereg["dataset"]
    split = research_root / "datasets" / "fleurs_vi" / "dev"
    tsv, archive = split / "dev.tsv", split / "dev.tar.gz"
    if sha256_file(tsv) != expected["tsv_sha256"] or sha256_file(archive) != expected["archive_sha256"]:
        raise ValueError("FLEURS dev source hash mismatch")
    paths, durations = bench.discover_files(research_root)
    name_hash = hashlib.sha256(("\n".join(path.name for path in paths) + "\n").encode()).hexdigest()
    if len(paths) != expected["rows"] or name_hash != expected["sorted_filename_list_sha256"]:
        raise ValueError("FLEURS dev file count/name hash mismatch")

    artifacts = {
        "encoder_sha256": model_dir / "encoder.int8.onnx",
        "decoder_sha256": model_dir / "decoder.int8.onnx",
        "joiner_sha256": model_dir / "joiner.int8.onnx",
        "tokens_sha256": model_dir / "tokens.txt",
    }
    for key, path in artifacts.items():
        if sha256_file(path) != prereg["model"][key]:
            raise ValueError(f"Model hash mismatch: {key}")

    sherpa_site = research_root / "upstream" / "gipformer" / ".venv" / "lib" / "python3.13" / "site-packages"
    sys.path.insert(0, str(sherpa_site))
    import sherpa_onnx
    expected_runtime = prereg["environment"]["sherpa_onnx"]
    if sherpa_onnx.__version__ != expected_runtime:
        raise RuntimeError(f"Sherpa runtime mismatch: {sherpa_onnx.__version__}")
    try:
        import torch
        gpu = torch.cuda.get_device_name(0)
    except Exception as exc:
        raise RuntimeError("Registered CUDA device unavailable") from exc
    if "T4" not in gpu:
        raise RuntimeError(f"Registered device is Tesla T4, found {gpu}")

    order = prereg["protocol"]["pass_order"]
    grouped = {threads: [] for threads in prereg["protocol"]["num_threads_values"]}
    for pass_no, threads in enumerate(order, start=1):
        print(f"Starting pass {pass_no}/{len(order)} with num_threads={threads}", flush=True)
        rows = bench.run_onnx_pass(paths, prereg["protocol"]["warmup_files_per_pass"],
                                   model_dir, "int8", threads)
        grouped[threads].extend(rows)
        print(f"Finished pass {pass_no}/{len(order)}", flush=True)

    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                check=True, text=True, capture_output=True).stdout.strip().splitlines()[0]
    except Exception:
        driver = "unavailable"
    report = {
        "experiment": "0104",
        "preregistration": "experiments/0104-int8-cpu-thread-sweep-preregistration.json",
        "dataset": {"id": expected["id"], "config": expected["config"], "split": expected["split"],
                    "rows": len(paths), "speakers": expected["speakers"], "audio_seconds": sum(durations),
                    "tsv_sha256": sha256_file(tsv), "archive_sha256": sha256_file(archive),
                    "sorted_filename_list_sha256": name_hash,
                    "references_or_hypotheses_retained": False, "accuracy_computed": False},
        "model_hashes_verified": True,
        "runtime": {"python": platform.python_version(), "sherpa_onnx": sherpa_onnx.__version__,
                    "gpu": gpu, "gpu_index": 0, "driver": driver, "provider": "cuda"},
        "protocol_order": order,
        "settings": {str(threads): bench.summarize(rows) for threads, rows in sorted(grouped.items())},
        "limitations": [
            "Descriptive repeated latency on one Tesla T4 and one familiar public dev split.",
            "Thread setting changes multiple CPU scheduling costs and does not isolate individual operators.",
            "Hypotheses were discarded; no accuracy comparison or production recommendation is made.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["settings"], indent=2))
    print(f"Wrote aggregate-only report: {args.output}")


if __name__ == "__main__":
    main()
