#!/usr/bin/env python3
"""Create an aggregate-only OpenBibleTTS 0044 result report."""
import argparse
import hashlib
import json
import re
import string
from pathlib import Path

from jiwer import cer, process_words


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip()


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--source-metadata", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    parent = json.loads(a.parent.read_text())
    candidate = json.loads(a.candidate.read_text())
    source = json.loads(a.source_metadata.read_text())
    if len(parent["items"]) != 1523 or len(candidate["items"]) != 1523:
        raise RuntimeError("expected exactly 1,523 parent and candidate outputs")
    if [x["filename"] for x in parent["items"]] != [x["filename"] for x in candidate["items"]]:
        raise RuntimeError("parent and candidate item order differs")
    if [x["reference"] for x in parent["items"]] != [x["reference"] for x in candidate["items"]]:
        raise RuntimeError("parent and candidate references differ")
    if source["test_rows"] != 1523 or source["revision"] != "7fbf0a1fea60bea76dc93a9f82156fdda2ddcac7":
        raise RuntimeError("source metadata does not match the preregistered release")

    refs = [normalize(x["reference"]) for x in parent["items"]]
    parent_hyps = [normalize(x["hypothesis"]) for x in parent["items"]]
    candidate_hyps = [normalize(x["hypothesis"]) for x in candidate["items"]]
    parent_words = process_words(refs, parent_hyps)
    candidate_words = process_words(refs, candidate_hyps)
    parent_cer = cer(refs, parent_hyps)
    candidate_cer = cer(refs, candidate_hyps)
    result = {
        "experiment_id": "0044-frozen-0008-openbible-vietnamese-test",
        "dataset": "OpenBibleTTS / Open Bible resources - Vietnamese",
        "repository": source["repository"],
        "revision": source["revision"],
        "license": "CC BY-SA 4.0 for source audio/transcripts; cite Open Bible and OpenBibleTTS authors",
        "scope": "Complete official test split; held-out verses; speaker labels overlap train",
        "source_integrity": {
            "test_rows": source["test_rows"],
            "test_shards_sha256": source["source_shards_sha256"],
            "audio_inventory_sha256_test_order_filename_plus_audio_sha256": source["audio_inventory_sha256_in_test_order_filename_plus_audio_sha256"],
            "manifest_sha256": sha_file(a.manifest),
            "audio_seconds": parent["audio_seconds"],
        },
        "speaker_metadata": {
            "diarization_label_count": source["speaker_label_count"],
            "cluster_sizes_sorted": source["speaker_cluster_sizes_sorted"],
            "speaker_disjoint_from_train": False,
        },
        "inference": "PyTorch FP32 greedy search on CUDA; unchanged tokenizer and channel policy",
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "parent": {
            "WER": parent_words.wer,
            "CER": parent_cer,
            "substitutions": parent_words.substitutions,
            "deletions": parent_words.deletions,
            "insertions": parent_words.insertions,
        },
        "candidate_0008": {
            "WER": candidate_words.wer,
            "CER": candidate_cer,
            "substitutions": candidate_words.substitutions,
            "deletions": candidate_words.deletions,
            "insertions": candidate_words.insertions,
        },
        "delta_candidate_minus_parent": {
            "WER": candidate_words.wer - parent_words.wer,
            "CER": candidate_cer - parent_cer,
        },
        "changed_hypotheses": sum(x != y for x, y in zip(parent_hyps, candidate_hyps)),
        "limitations": [
            "Verse-held-out only; both diarization-generated speaker labels occur in train.",
            "Only two labels are present, with severe cluster imbalance; no speaker-cluster interval is reported.",
            "Read scripture with narrow vocabulary; do not infer conversational, dialect, or broad speaker generalization.",
            "Automatic speaker labels may be wrong and pretraining overlap is unknown.",
            "One-time diagnostic only; do not tune, select, threshold, or promote candidate 0008 from this result.",
        ],
        "retention": "Only aggregate metrics and integrity hashes are retained in this report; audio, transcripts, speaker IDs, filenames, and per-item hypotheses remain local.",
        "frozen_models": {
            "parent_checkpoint_sha256": "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2",
            "candidate_checkpoint_sha256": "ec58032507e20ead3a0c80ee9337d5d98eb2ee8d42ce9e64eff09c8074416937",
            "patch_sha256": "b4c6f93509e4f6984b8c035345098890e32c7ffbd8a3c0be95e9ceb55299f194",
        },
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
