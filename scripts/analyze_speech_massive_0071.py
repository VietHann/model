#!/usr/bin/env python3
"""Verify and aggregate frozen candidate 0064 on the fixed Speech-MASSIVE cohort."""
import argparse
import hashlib
import json
import re
import string
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import torch

PARENT_SHA256 = "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
PATCH_SHA256 = "8acbcd7da571eb66e6b7878e1ec41605936dd69fdb1611b09315c9b34205216a"
CANDIDATE_SHA256 = "6e1ba9558a3ebc0552caae4ae3976272996925390b45bac9a107a723fb8d5aff"
REVISION = "ff792febc16187a21e5bca38fb02a55daf91dc05"
MANIFEST_SHA256 = "50a9ce7e86d469405f407b1610fff9bce1f370d1556a3b7647c416e90ef925e2"
SOURCE_HASHES = {
    "validation-00000-of-00002.parquet": "bcd5f497b49baf9dd5672e082c4e8d431dae410c19009615bbeeced616eeaf20",
    "validation-00001-of-00002.parquet": "0392e589f7de814ce71755743ac8413d3d7aea5a9f6b605f884c4d344702586b",
}
PUNCTUATION = string.punctuation + "“”‘’…–—"
TRANS = str.maketrans("", "", PUNCTUATION)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower().translate(TRANS)).strip()


def score(refs, hyps):
    words = jiwer.process_words(refs, hyps)
    chars = jiwer.process_characters(refs, hyps)
    return {
        "WER": words.wer,
        "CER": chars.cer,
        "S": words.substitutions,
        "D": words.deletions,
        "I": words.insertions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if sha256(args.manifest) != MANIFEST_SHA256:
        raise RuntimeError("frozen manifest hash mismatch")
    for name, expected in SOURCE_HASHES.items():
        if sha256(args.source_dir / name) != expected:
            raise RuntimeError(f"pinned source shard hash mismatch: {name}")
    if sha256(args.parent_checkpoint) != PARENT_SHA256:
        raise RuntimeError("parent checkpoint hash mismatch")
    if sha256(args.patch) != PATCH_SHA256:
        raise RuntimeError("candidate patch hash mismatch")

    entries = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    if len(entries) != 1978 or len({row["speaker_id"] for row in entries}) != 28:
        raise RuntimeError("frozen cohort size or speaker count mismatch")
    for row in entries:
        audio = Path(row["audio"])
        if not audio.is_file() or sha256(audio) != row["audio_sha256"]:
            raise RuntimeError(f"local audio integrity failure: {audio.name}")

    parent = json.loads(args.parent_run.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate_run.read_text(encoding="utf-8"))
    parent_items = parent if isinstance(parent, list) else parent["items"]
    candidate_items = candidate if isinstance(candidate, list) else candidate["items"]
    if len(parent_items) != len(entries) or len(candidate_items) != len(entries):
        raise RuntimeError("paired run row count mismatch")

    refs, parent_hyps, candidate_hyps = [], [], []
    cluster_counts = defaultdict(lambda: {"ref_words": 0, "ref_chars": 0,
                                          "parent_word_errors": 0, "candidate_word_errors": 0,
                                          "parent_char_errors": 0, "candidate_char_errors": 0})
    for source, p_item, c_item in zip(entries, parent_items, candidate_items):
        source_path = str(Path(source["audio"]).resolve())
        parent_path = p_item.get("audio", p_item.get("file"))
        if str(Path(parent_path).resolve()) != source_path:
            raise RuntimeError("parent run order/audio mismatch")
        candidate_path = c_item.get("audio", c_item.get("file"))
        if str(Path(candidate_path).resolve()) != source_path:
            raise RuntimeError("candidate run order/audio mismatch")
        if p_item.get("speaker_id", source["speaker_id"]) != source["speaker_id"] or c_item.get("speaker_id", source["speaker_id"]) != source["speaker_id"]:
            raise RuntimeError("speaker ID mismatch")
        if p_item.get("reference", source["reference"]) != source["reference"] or c_item.get("reference", source["reference"]) != source["reference"]:
            raise RuntimeError("reference mismatch")
        ref = normalize(source["reference"])
        p_hyp = normalize(p_item.get("hypothesis", p_item.get("text", "")))
        c_hyp = normalize(c_item.get("hypothesis", c_item.get("text", "")))
        refs.append(ref)
        parent_hyps.append(p_hyp)
        candidate_hyps.append(c_hyp)
        p_word = jiwer.process_words([ref], [p_hyp])
        c_word = jiwer.process_words([ref], [c_hyp])
        p_char = jiwer.process_characters([ref], [p_hyp])
        c_char = jiwer.process_characters([ref], [c_hyp])
        cluster = cluster_counts[source["speaker_id"]]
        cluster["ref_words"] += len(p_word.references[0])
        cluster["ref_chars"] += len(p_char.references[0])
        cluster["parent_word_errors"] += p_word.substitutions + p_word.deletions + p_word.insertions
        cluster["candidate_word_errors"] += c_word.substitutions + c_word.deletions + c_word.insertions
        cluster["parent_char_errors"] += p_char.substitutions + p_char.deletions + p_char.insertions
        cluster["candidate_char_errors"] += c_char.substitutions + c_char.deletions + c_char.insertions

    if len(cluster_counts) != 28:
        raise RuntimeError("speaker cluster count changed")
    parent_score = score(refs, parent_hyps)
    candidate_score = score(refs, candidate_hyps)
    cluster_ids = list(cluster_counts)
    matrix = np.asarray([[cluster_counts[s][key] for key in (
        "ref_words", "ref_chars", "parent_word_errors", "candidate_word_errors",
        "parent_char_errors", "candidate_char_errors")]
        for s in cluster_ids], dtype=np.float64)
    rng = np.random.default_rng(20261129)
    sampled = rng.integers(0, len(cluster_ids), size=(20000, len(cluster_ids)))
    sums = matrix[sampled].sum(axis=1)
    delta_wer = sums[:, 3] / sums[:, 0] - sums[:, 2] / sums[:, 0]
    delta_cer = sums[:, 5] / sums[:, 1] - sums[:, 4] / sums[:, 1]

    result = {
        "experiment_id": "0071-frozen-0064-speech-massive-validation",
        "status": "completed_once_frozen_candidate_diagnostic",
        "dataset": "FBK-MT/Speech-MASSIVE vi-VN validation",
        "revision": REVISION,
        "license": "CC BY-NC-SA 4.0",
        "selection": "All rows marked is_validated=true in the previously frozen 0048 cohort",
        "source_integrity": {
            "validation_00000_sha256": SOURCE_HASHES["validation-00000-of-00002.parquet"],
            "validation_00001_sha256": SOURCE_HASHES["validation-00001-of-00002.parquet"],
            "manifest_sha256": MANIFEST_SHA256,
        },
        "examples": len(entries),
        "speaker_clusters": len(cluster_ids),
        "audio_seconds": sum(float(row["audio_seconds"]) for row in entries),
        "parent_checkpoint_sha256": PARENT_SHA256,
        "candidate_patch_sha256": PATCH_SHA256,
        "candidate_checkpoint_sha256": CANDIDATE_SHA256,
        "parent_run_sha256": sha256(args.parent_run),
        "candidate_run_sha256": sha256(args.candidate_run),
        "decoder": "PyTorch FP32 greedy, same frozen inference entrypoint",
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "parent": parent_score,
        "candidate_0064": candidate_score,
        "delta_candidate_minus_parent": {
            "WER": candidate_score["WER"] - parent_score["WER"],
            "WER_95pct_speaker_cluster_CI": np.percentile(delta_wer, [2.5, 97.5]).tolist(),
            "CER": candidate_score["CER"] - parent_score["CER"],
            "CER_95pct_speaker_cluster_CI": np.percentile(delta_cer, [2.5, 97.5]).tolist(),
            "bootstrap_replicates": 20000,
            "bootstrap_seed": 20261129,
        },
        "changed_hypotheses": sum(a != b for a, b in zip(parent_hyps, candidate_hyps)),
        "limitations": [
            "This is a prompted spoken-language-understanding validation set, not spontaneous conversation or a final test.",
            "Some source recordings may not perfectly align with their references.",
            "Speaker overlap with the train_115 split and model pretraining is unknown.",
            "This split was previously evaluated for candidate 0008; the comparison is new only for frozen candidate 0064.",
            "Do not tune, select, or promote candidate 0064 based on this result; the parent remains the default.",
        ],
        "retention": "Aggregate metrics and hashes only; audio, references, speaker IDs, manifests, and item outputs remain local.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
