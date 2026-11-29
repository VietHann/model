#!/usr/bin/env python3
"""Run the frozen parent and summarize preregistered FLEURS 0052 traces."""
import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import torch

PARENT_SHA256 = "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(text: str) -> str:
    import re
    import string
    punctuation = string.punctuation + "“”‘’…–—"
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", punctuation))).strip()


def decode(args, entries):
    argv = [
        str(args.python), str(args.inference_entrypoint.resolve()),
        "--model-dir", str(args.model_dir.resolve()),
        "--device", "cuda", "--decoding-method", "greedy_search",
        "--icefall-dir", str(args.icefall_dir.resolve()),
        "--trace-encoder-layers-json", str(args.work_dir / "layer-traces.json"),
        "--audio", *[e["audio"] for e in entries],
    ]
    log_path = args.work_dir / "inference.log"
    results = []
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            log.write(line)
            if line.startswith("RESULT_JSON:"):
                results.append(json.loads(line[len("RESULT_JSON:"):]))
                if len(results) % 20 == 0 or len(results) == len(entries):
                    print(f"decoded {len(results)}/{len(entries)}", flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f"inference failed with exit code {code}; see {log_path}")
    if len(results) != len(entries):
        raise RuntimeError(f"expected {len(entries)} outputs, got {len(results)}")
    for entry, result in zip(entries, results):
        if Path(entry["audio"]).resolve() != Path(result["file"]).resolve():
            raise RuntimeError("Inference output order/file mismatch")
    return results


def activation_contrast(rows, value_key, layer_names, rng):
    groups = defaultdict(lambda: {"exact": [], "non_exact": []})
    for row in rows:
        group = "exact" if row["exact"] else "non_exact"
        for layer in layer_names:
            groups[layer][group].append(row[value_key][layer])
    result = {}
    for layer in layer_names:
        exact = np.asarray(groups[layer]["exact"], dtype=np.float64)
        non_exact = np.asarray(groups[layer]["non_exact"], dtype=np.float64)
        if not len(exact) or not len(non_exact):
            raise RuntimeError(f"Both exact and non-exact utterances required for {layer}")
        result[layer] = {
            "exact_mean_rms": float(exact.mean()),
            "non_exact_mean_rms": float(non_exact.mean()),
            "non_exact_minus_exact_mean_rms": float(non_exact.mean() - exact.mean()),
        }

    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker_id"]].append(row)
    speakers = sorted(by_speaker)
    bootstrap = {layer: [] for layer in layer_names}
    valid = 0
    for draw in rng.integers(0, len(speakers), size=(20000, len(speakers))):
        sampled = [by_speaker[speakers[i]] for i in draw]
        for layer in layer_names:
            exact_values = [r[value_key][layer] for cluster in sampled
                            for r in cluster if r["exact"]]
            non_exact_values = [r[value_key][layer] for cluster in sampled
                                for r in cluster if not r["exact"]]
            if not exact_values or not non_exact_values:
                continue
            bootstrap[layer].append(float(np.mean(non_exact_values) - np.mean(exact_values)))
        if all(len(bootstrap[layer]) > valid for layer in layer_names):
            valid += 1
    for layer in layer_names:
        result[layer]["speaker_cluster_bootstrap_95pct_ci"] = np.percentile(
            bootstrap[layer], [2.5, 97.5]
        ).tolist()
        result[layer]["valid_bootstrap_replicates"] = len(bootstrap[layer])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--icefall-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="Local-only folder for item predictions and activation traces")
    parser.add_argument("--inference-entrypoint", type=Path,
                        default=Path("vendor/gipformer/infer_pytorch.py"))
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--aggregate-output", type=Path,
                        default=Path("reports/fleurs-0052-aggregate.json"))
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    entries = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    if len(entries) != 60 or len({e["speaker_id"] for e in entries}) != 30:
        raise RuntimeError("Expected 60 utterances from 30 speaker clusters")
    if sha256(args.model_dir / "model.pt") != PARENT_SHA256:
        raise RuntimeError("Parent checkpoint SHA-256 mismatch")
    for entry in entries:
        audio = Path(entry["audio"])
        if not audio.is_file() or sha256(audio) != entry["audio_sha256"]:
            raise RuntimeError(f"Missing/changed local audio: {audio.name}")

    outputs = decode(args, entries)
    trace_path = args.work_dir / "layer-traces.json"
    traces = json.loads(trace_path.read_text(encoding="utf-8"))
    if len(traces) != len(entries):
        raise RuntimeError("Trace item count does not match manifest")
    refs = [normalize(e["reference"]) for e in entries]
    hyps = [normalize(x["text"]) for x in outputs]
    scores = [jiwer.process_words([ref], [hyp]) for ref, hyp in zip(refs, hyps)]
    exact = [ref == hyp for ref, hyp in zip(refs, hyps)]
    if not any(exact) or all(exact):
        raise RuntimeError("Both exact and non-exact transcript groups are required")

    layer_names = sorted(traces[0]["encoder_layer_activations"])
    if not layer_names or any(set(t["encoder_layer_activations"]) != set(layer_names) for t in traces):
        raise RuntimeError("Encoder layer trace keys differ across items")
    rows = []
    for entry, prediction, trace, score, is_exact in zip(entries, outputs, traces, scores, exact):
        if Path(entry["audio"]).resolve() != Path(trace["file"]).resolve():
            raise RuntimeError("Trace output order/file mismatch")
        layer_rms = {name: trace["encoder_layer_activations"][name]["rms"]
                     for name in layer_names}
        predictor = trace["predictor_rms_by_update"]
        if not predictor:
            raise RuntimeError("Missing predictor activation summaries")
        rows.append({
            "speaker_id": str(entry["speaker_id"]),
            "exact": is_exact,
            "layer_rms": layer_rms,
            "predictor_rms": {"predictor_output": float(np.mean(predictor))},
            "word_errors": score.substitutions + score.deletions + score.insertions,
        })

    rng = np.random.default_rng(20261129)
    encoder_profile = activation_contrast(rows, "layer_rms", layer_names, rng)
    predictor_profile = activation_contrast(rows, "predictor_rms", ["predictor_output"], rng)
    words = jiwer.process_words(refs, hyps)
    chars = jiwer.process_characters(refs, hyps)
    aggregate = {
        "experiment_id": "0052-fleurs-fresh-encoder-layer-trace",
        "status": "completed_exploratory_parent_only_no_candidate_tuning",
        "dataset": "google/fleurs vi_vn train; CC-BY-4.0",
        "examples": len(entries),
        "speaker_clusters": len({e["speaker_id"] for e in entries}),
        "exact_utterances": sum(exact),
        "non_exact_utterances": len(exact) - sum(exact),
        "WER": words.wer,
        "CER": chars.cer,
        "parent_checkpoint_sha256": PARENT_SHA256,
        "manifest_sha256_local_only": sha256(args.manifest),
        "inference_entrypoint_sha256": sha256(args.inference_entrypoint),
        "icefall_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.icefall_dir, text=True
        ).strip(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "decoder": "PyTorch FP32 greedy",
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "encoder_layer_rms_error_profile": encoder_profile,
        "predictor_rms_error_profile": predictor_profile,
        "interpretation": "Descriptive activation/error association only. No causal claim, candidate comparison, tuning, or deployment claim.",
        "retention": "Audio, references, speaker IDs, item hypotheses, and per-item traces remain local; this report contains aggregate summaries only.",
    }
    args.aggregate_output.parent.mkdir(parents=True, exist_ok=True)
    args.aggregate_output.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
