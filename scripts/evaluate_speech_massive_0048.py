#!/usr/bin/env python3
"""Run the frozen 0048 parent/candidate comparison and write aggregate-only scores."""
import argparse
import hashlib
import importlib.metadata
import json
import re
import string
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import torch

PARENT_SHA256 = "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
CANDIDATE_SHA256 = "ec58032507e20ead3a0c80ee9337d5d98eb2ee8d42ce9e64eff09c8074416937"
PATCH_SHA256 = "b4c6f93509e4f6984b8c035345098890e32c7ffbd8a3c0be95e9ceb55299f194"
PUNCTUATION = string.punctuation + "“”‘’…–—"
TRANS = str.maketrans("", "", PUNCTUATION)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().translate(TRANS)).strip()


def decode_arm(label, model_dir, entries, icefall_dir, work_dir):
    infer = Path("vendor/gipformer/infer_pytorch.py").resolve()
    argv = [
        sys.executable, str(infer), "--model-dir", str(model_dir.resolve()),
        "--device", "cuda", "--decoding-method", "greedy_search",
        "--icefall-dir", str(icefall_dir.resolve()), "--audio",
    ] + [e["audio"] for e in entries]
    log_path = work_dir / f"{label}-inference.log"
    result_path = work_dir / f"{label}-items.json"
    outputs = []
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            if line.startswith("RESULT_JSON:"):
                outputs.append(json.loads(line[len("RESULT_JSON:"):]))
                if len(outputs) % 100 == 0 or len(outputs) == len(entries):
                    print(f"{label}: decoded {len(outputs)}/{len(entries)}", flush=True)
        code = proc.wait()
    if code:
        raise RuntimeError(f"{label} inference failed with exit code {code}; see {log_path}")
    if len(outputs) != len(entries):
        raise RuntimeError(f"{label}: expected {len(entries)} hypotheses, got {len(outputs)}")
    for expected, actual in zip(entries, outputs):
        if Path(expected["audio"]).resolve() != Path(actual["file"]).resolve():
            raise RuntimeError(f"{label}: output order/file mismatch")
    result_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    return outputs


def score(refs, hyps):
    words = jiwer.process_words(refs, hyps)
    chars = jiwer.process_characters(refs, hyps)
    return {
        "WER": words.wer,
        "CER": chars.cer,
        "S": words.substitutions,
        "D": words.deletions,
        "I": words.insertions,
        "word_reference_units": sum(map(len, words.references)),
        "character_reference_units": sum(map(len, chars.references)),
        "character_substitutions": chars.substitutions,
        "character_deletions": chars.deletions,
        "character_insertions": chars.insertions,
    }


def runtime_summary(outputs):
    elapsed = np.asarray([x["elapsed_seconds"] for x in outputs], dtype=np.float64)
    audio = np.asarray([x["audio_seconds"] for x in outputs], dtype=np.float64)
    return {
        "utterances": len(outputs),
        "sum_per_utterance_elapsed_seconds": float(elapsed.sum()),
        "mean_elapsed_seconds": float(elapsed.mean()),
        "median_elapsed_seconds": float(np.median(elapsed)),
        "p90_elapsed_seconds": float(np.percentile(elapsed, 90)),
        "audio_seconds": float(audio.sum()),
        "aggregate_rtf": float(elapsed.sum() / audio.sum()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--selection-summary", type=Path, required=True)
    p.add_argument("--parent-model-dir", type=Path, required=True)
    p.add_argument("--candidate-model-dir", type=Path,
                   default=Path("models/candidates/0008-gradient-joiner-bias-lr002"))
    p.add_argument("--patch", type=Path,
                   default=Path("patches/joiner-bias-gradient-fit59-lr02.pt"))
    p.add_argument("--icefall-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True,
                   help="Local-only folder for item hypotheses and inference logs")
    p.add_argument("--aggregate-output", type=Path,
                   default=Path("reports/speech-massive-0048-aggregate.json"))
    a = p.parse_args()
    a.work_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads(a.selection_summary.read_text(encoding="utf-8"))
    expected_manifest_sha = summary["manifest_sha256"]
    if sha256(a.manifest) != expected_manifest_sha:
        raise RuntimeError("Frozen manifest SHA-256 does not match the selection summary")
    if sha256(a.parent_model_dir / "model.pt") != PARENT_SHA256:
        raise RuntimeError("Parent checkpoint SHA-256 mismatch")
    if sha256(a.candidate_model_dir / "model.pt") != CANDIDATE_SHA256:
        raise RuntimeError("Candidate checkpoint SHA-256 mismatch")
    if sha256(a.patch) != PATCH_SHA256:
        raise RuntimeError("Candidate patch SHA-256 mismatch")

    entries = [json.loads(line) for line in a.manifest.read_text(encoding="utf-8").splitlines() if line]
    if len(entries) != 1978 or len({e["speaker_id"] for e in entries}) != 28:
        raise RuntimeError("Frozen manifest row or speaker count mismatch")
    for e in entries:
        audio = Path(e["audio"])
        if not audio.is_file() or sha256(audio) != e["audio_sha256"]:
            raise RuntimeError(f"Missing or changed local audio: {audio.name}")

    baseline_output = decode_arm("parent", a.parent_model_dir, entries, a.icefall_dir, a.work_dir)
    candidate_output = decode_arm("candidate_0008", a.candidate_model_dir, entries,
                                  a.icefall_dir, a.work_dir)
    refs = [normalize(e["reference"]) for e in entries]
    baseline_hyps = [normalize(x["text"]) for x in baseline_output]
    candidate_hyps = [normalize(x["text"]) for x in candidate_output]
    baseline = score(refs, baseline_hyps)
    candidate = score(refs, candidate_hyps)

    by_speaker = defaultdict(lambda: {"ref_words": 0, "ref_chars": 0,
                                      "parent_word_errors": 0, "candidate_word_errors": 0,
                                      "parent_char_errors": 0, "candidate_char_errors": 0})
    for e, ref, hyp0, hyp1 in zip(entries, refs, baseline_hyps, candidate_hyps):
        w0 = jiwer.process_words([ref], [hyp0])
        w1 = jiwer.process_words([ref], [hyp1])
        c0 = jiwer.process_characters([ref], [hyp0])
        c1 = jiwer.process_characters([ref], [hyp1])
        z = by_speaker[e["speaker_id"]]
        z["ref_words"] += len(w0.references[0])
        z["ref_chars"] += len(c0.references[0])
        z["parent_word_errors"] += w0.substitutions + w0.deletions + w0.insertions
        z["candidate_word_errors"] += w1.substitutions + w1.deletions + w1.insertions
        z["parent_char_errors"] += c0.substitutions + c0.deletions + c0.insertions
        z["candidate_char_errors"] += c1.substitutions + c1.deletions + c1.insertions

    speakers = list(by_speaker)
    if len(speakers) != 28:
        raise RuntimeError("Speaker cluster count changed during scoring")
    cluster = [by_speaker[s] for s in speakers]
    matrix = np.array([[z[k] for k in ("ref_words", "ref_chars", "parent_word_errors",
                                       "candidate_word_errors", "parent_char_errors",
                                       "candidate_char_errors")] for z in cluster], dtype=np.float64)
    rng = np.random.default_rng(20261129)
    sampled = rng.integers(0, len(speakers), size=(20000, len(speakers)))
    sums = matrix[sampled].sum(axis=1)
    word_delta = (sums[:, 3] - sums[:, 2]) / sums[:, 0]
    char_delta = (sums[:, 5] - sums[:, 4]) / sums[:, 1]
    total_ref_chars = sum(z["ref_chars"] for z in cluster)
    total_parent_char_errors = sum(z["parent_char_errors"] for z in cluster)
    total_candidate_char_errors = sum(z["candidate_char_errors"] for z in cluster)
    leave_one_speaker_out_cer = [
        (total_candidate_char_errors - z["candidate_char_errors"]
         - total_parent_char_errors + z["parent_char_errors"])
        / (total_ref_chars - z["ref_chars"])
        for z in cluster
    ]
    delta = {
        "WER": candidate["WER"] - baseline["WER"],
        "WER_95pct_speaker_cluster_CI": np.percentile(word_delta, [2.5, 97.5]).tolist(),
        "CER": candidate["CER"] - baseline["CER"],
        "CER_95pct_speaker_cluster_CI": np.percentile(char_delta, [2.5, 97.5]).tolist(),
        "bootstrap_replicates": 20000,
        "bootstrap_seed": 20261129,
        "speakers_WER_better_worse_same": [
            sum(z["candidate_word_errors"] / z["ref_words"] < z["parent_word_errors"] / z["ref_words"] for z in cluster),
            sum(z["candidate_word_errors"] / z["ref_words"] > z["parent_word_errors"] / z["ref_words"] for z in cluster),
            sum(z["candidate_word_errors"] == z["parent_word_errors"] for z in cluster),
        ],
        "speakers_CER_better_worse_same": [
            sum(z["candidate_char_errors"] / z["ref_chars"] < z["parent_char_errors"] / z["ref_chars"] for z in cluster),
            sum(z["candidate_char_errors"] / z["ref_chars"] > z["parent_char_errors"] / z["ref_chars"] for z in cluster),
            sum(z["candidate_char_errors"] == z["parent_char_errors"] for z in cluster),
        ],
        "posthoc_CER_leave_one_speaker_out_range": [
            float(min(leave_one_speaker_out_cer)),
            float(max(leave_one_speaker_out_cer)),
        ],
        "posthoc_all_single_speaker_exclusions_still_favor_candidate": all(
            x < 0 for x in leave_one_speaker_out_cer
        ),
    }
    aggregate = {
        "experiment_id": "0048-frozen-0008-speech-massive-vi-validation",
        "status": "completed_once_on_preregistered_validated_validation_rows",
        "dataset": summary["dataset"],
        "revision": summary["revision"],
        "license": summary["license"],
        "selection": summary["selection"],
        "source_files": summary["source_files"],
        "manifest_sha256": summary["manifest_sha256"],
        "examples": len(entries),
        "speaker_clusters": len(speakers),
        "audio_seconds": summary["audio_seconds"],
        "parent_checkpoint_sha256": PARENT_SHA256,
        "candidate_checkpoint_sha256": CANDIDATE_SHA256,
        "patch_sha256": PATCH_SHA256,
        "inference_entrypoint_sha256": sha256(Path("vendor/gipformer/infer_pytorch.py")),
        "icefall_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=a.icefall_dir, text=True
        ).strip(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": sys.version.split()[0],
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("k2", "kaldifeat", "torchaudio", "jiwer", "numpy")
        },
        "gpu": torch.cuda.get_device_name(0),
        "decoder": "PyTorch FP32 greedy",
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "baseline": baseline,
        "candidate_0008": candidate,
        "delta_candidate_minus_parent": delta,
        "runtime_profile": {
            "measurement": "Per-item wall time emitted by the inference entrypoint; includes audio load, feature extraction, encoding, and decoding; excludes checkpoint/model startup.",
            "caveat": "One sequential run per model, parent first; no explicit CUDA synchronization and no repeated controlled latency benchmark. Treat as descriptive, not a speed comparison.",
            "parent": runtime_summary(baseline_output),
            "candidate_0008": runtime_summary(candidate_output),
        },
        "changed_hypotheses": sum(a0 != a1 for a0, a1 in zip(baseline_hyps, candidate_hyps)),
        "retention": "Per-item audio, references, speaker metadata, and hypotheses remain local; this report contains aggregate metrics only.",
    }
    a.aggregate_output.parent.mkdir(parents=True, exist_ok=True)
    a.aggregate_output.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"Saved aggregate-only report to {a.aggregate_output}")


if __name__ == "__main__":
    main()
