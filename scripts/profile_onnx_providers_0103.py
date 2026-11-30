#!/usr/bin/env python3
"""Profile ONNX provider placement on deterministic synthetic graph inputs."""

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "experiments" / "0103-onnx-provider-profile-preregistration.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def profile_one(path: Path, graph: str, seed: int, warmups: int, repeats: int) -> dict:
    rng = np.random.default_rng(seed)
    if graph == "encoder":
        feeds = {"x": rng.normal(0, 0.1, (1, 100, 80)).astype(np.float32),
                 "x_lens": np.asarray([100], dtype=np.int64)}
    elif graph == "decoder":
        feeds = {"y": np.asarray([[0, 0]], dtype=np.int64)}
    else:
        feeds = {"encoder_out": rng.normal(0, 0.1, (1, 512)).astype(np.float32),
                 "decoder_out": rng.normal(0, 0.1, (1, 512)).astype(np.float32)}

    with tempfile.TemporaryDirectory(prefix="asr-ort-profile-") as tmp:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(tmp) / "profile")
        options.log_severity_level = 2
        session = ort.InferenceSession(
            str(path), sess_options=options,
            providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        )
        selected_providers = session.get_providers()
        for _ in range(warmups):
            session.run(None, feeds)
        for _ in range(repeats):
            session.run(None, feeds)
        profile_path = Path(session.end_profiling())
        del session
        events = json.loads(profile_path.read_text(encoding="utf-8"))

    providers = defaultdict(lambda: {"node_events": 0, "unique_nodes": set(), "duration_us": 0.0,
                                    "ops": defaultdict(lambda: {"events": 0, "duration_us": 0.0})})
    for event in events:
        if event.get("cat") != "Node":
            continue
        args = event.get("args", {})
        provider = args.get("provider", "unknown")
        op = args.get("op_name", event.get("name", "unknown"))
        node = args.get("node_index", event.get("name", "unknown"))
        duration = float(event.get("dur", 0.0))
        bucket = providers[provider]
        bucket["node_events"] += 1
        bucket["unique_nodes"].add(str(node))
        bucket["duration_us"] += duration
        bucket["ops"][op]["events"] += 1
        bucket["ops"][op]["duration_us"] += duration

    summary = {}
    for provider, values in providers.items():
        ops = sorted(values["ops"].items(), key=lambda item: item[1]["duration_us"], reverse=True)
        summary[provider] = {
            "node_events": values["node_events"],
            "unique_nodes": len(values["unique_nodes"]),
            "profiled_node_duration_us": values["duration_us"],
            "mean_node_duration_us_per_run": values["duration_us"] / repeats,
            "top_ops_by_profiled_duration": [
                {"op": op, "events": data["events"], "duration_us": data["duration_us"]}
                for op, data in ops[:10]
            ],
        }
    cuda_nodes = summary.get("CUDAExecutionProvider", {}).get("unique_nodes", 0)
    if cuda_nodes == 0:
        raise RuntimeError(f"No profiled nodes ran on CUDA for {graph} graph {path.name}")
    return {"path_sha256": sha256_file(path), "selected_providers": selected_providers,
            "warmup_runs": warmups, "profiled_runs": repeats, "providers": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "0103-onnx-provider-profile.json")
    args = parser.parse_args()
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    model_dir = args.model_dir.resolve()
    expected = prereg["graphs"]
    names = {
        "encoder_fp32_sha256": "encoder.onnx", "decoder_fp32_sha256": "decoder.onnx",
        "joiner_fp32_sha256": "joiner.onnx", "encoder_int8_sha256": "encoder.int8.onnx",
        "decoder_int8_sha256": "decoder.int8.onnx", "joiner_int8_sha256": "joiner.int8.onnx",
    }
    results = {}
    for precision in prereg["protocol"]["precisions"]:
        for graph in prereg["protocol"]["graphs"]:
            key = f"{graph}_{precision}_sha256"
            path = model_dir / names[key]
            if sha256_file(path) != expected[key]:
                raise ValueError(f"ONNX graph hash mismatch: {key}")
            print(f"Profiling {graph} {precision}", flush=True)
            results[f"{graph}_{precision}"] = profile_one(
                path, graph, seed=20261130, warmups=1,
                repeats=prereg["protocol"]["profiled_runs_per_graph"],
            )

    if not ort.get_device().upper() == "GPU":
        raise RuntimeError(f"ONNX Runtime did not report GPU device: {ort.get_device()}")
    report = {
        "experiment": "0103",
        "preregistration": "experiments/0103-onnx-provider-profile-preregistration.json",
        "runtime": {"onnxruntime": ort.__version__, "device": ort.get_device(),
                    "available_providers": ort.get_available_providers()},
        "synthetic_inputs_only": True,
        "graphs": results,
        "limitations": [
            "ORT Python 1.28.0 was used because 1.28.2 is not available from the configured package index; Sherpa uses 1.28.2. Provider placement may differ slightly across this patch-version change.",
            "Synthetic single-call profiling diagnoses node placement and host-side node duration; it is not an end-to-end ASR latency measurement.",
            "No audio, references, or hypotheses were read or retained.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote aggregate provider profile: {args.output}")


if __name__ == "__main__":
    main()
