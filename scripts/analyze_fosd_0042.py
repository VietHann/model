#!/usr/bin/env python3
"""Create an aggregate-only report from private FOSD inference outputs."""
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
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    parent = json.loads(a.parent.read_text())
    candidate = json.loads(a.candidate.read_text())
    if len(parent["items"]) != 25921 or len(candidate["items"]) != 25921:
        raise RuntimeError("expected exactly 25,921 parent and candidate outputs")
    if [x["filename"] for x in parent["items"]] != [x["filename"] for x in candidate["items"]]:
        raise RuntimeError("parent and candidate item order differs")
    if [x["reference"] for x in parent["items"]] != [x["reference"] for x in candidate["items"]]:
        raise RuntimeError("parent and candidate references differ")
    refs = [normalize(x["reference"]) for x in parent["items"]]
    ph = [normalize(x["hypothesis"]) for x in parent["items"]]
    ch = [normalize(x["hypothesis"]) for x in candidate["items"]]
    pw, cw = process_words(refs, ph), process_words(refs, ch)
    result = {
        "experiment_id": "0042-frozen-0008-fosd-full-release",
        "dataset": "FPT Open Speech Dataset (FOSD), official Mendeley version 4",
        "record_doi": "10.17632/k9sxg2twv4.4",
        "license": "CC-BY-4.0 as declared by the official Mendeley record; cite FPT Corporation and DOI",
        "scope": "Complete official release; all 25,921 audio/transcript pairs; no held-out split",
        "source_integrity": {
            "archive_sha256": sha_file(a.archive),
            "manifest_sha256": sha_file(a.manifest),
            "utterances": len(refs),
            "audio_seconds": parent["audio_seconds"],
        },
        "inference": "PyTorch FP32 greedy search on CUDA; unchanged tokenizer and channel policy",
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "parent": {
            "WER": pw.wer, "CER": cer(refs, ph),
            "substitutions": pw.substitutions, "deletions": pw.deletions, "insertions": pw.insertions,
        },
        "candidate_0008": {
            "WER": cw.wer, "CER": cer(refs, ch),
            "substitutions": cw.substitutions, "deletions": cw.deletions, "insertions": cw.insertions,
        },
        "delta_candidate_minus_parent": {
            "WER": cw.wer - pw.wer,
            "CER": cer(refs, ch) - cer(refs, ph),
        },
        "changed_hypotheses": sum(x != y for x, y in zip(ph, ch)),
        "limitations": [
            "Full release is not a held-out test set; no speaker IDs are available.",
            "Report complete-corpus point estimates only; no utterance bootstrap or speaker-cluster interval.",
            "Mixed-source data quality and pretraining overlap are unknown.",
            "One-time diagnostic only; do not tune, select, threshold, or promote candidate 0008 from this result.",
        ],
        "retention": "Only aggregate metrics and integrity hashes are retained in this report; audio, transcript, and per-item outputs remain local.",
        "frozen_models": {
            "parent_checkpoint_sha256": "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2",
            "candidate_checkpoint_sha256": "ec58032507e20ead3a0c80ee9337d5d98eb2ee8d42ce9e64eff09c8074416937",
            "patch_sha256": "b4c6f93509e4f6984b8c035345098890e32c7ffbd8a3c0be95e9ceb55299f194",
        },
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
