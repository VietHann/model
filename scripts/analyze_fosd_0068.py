#!/usr/bin/env python3
"""Aggregate-only paired metrics for frozen candidate 0064 on FOSD v4."""
import argparse
import hashlib
import json
import re
import string
from pathlib import Path

from jiwer import cer, process_words

EXPECTED_ARCHIVE_SHA256 = "38daac2f6032c94841a75d40b99cd0071df6a3e2dcd2832f004cb73982f12706"
EXPECTED_ROWS = 25921
PARENT_SHA256 = "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
PATCH_SHA256 = "8acbcd7da571eb66e6b7878e1ec41605936dd69fdb1611b09315c9b34205216a"
CANDIDATE_SHA256 = "6e1ba9558a3ebc0552caae4ae3976272996925390b45bac9a107a723fb8d5aff"


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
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
    archive_sha = sha_file(a.archive)
    if archive_sha != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError("FOSD archive SHA-256 differs from the official v4 preregistration")
    manifest_sha = sha_file(a.manifest)
    parent = json.loads(a.parent.read_text(encoding="utf-8"))
    candidate = json.loads(a.candidate.read_text(encoding="utf-8"))
    bx, cx = parent["items"], candidate["items"]
    if len(bx) != EXPECTED_ROWS or len(cx) != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} outputs for each arm")
    if [x.get("filename") for x in bx] != [x.get("filename") for x in cx]:
        raise RuntimeError("parent/candidate filenames or order differ")
    if [x["reference"] for x in bx] != [x["reference"] for x in cx]:
        raise RuntimeError("paired references differ")
    refs = [normalize(x["reference"]) for x in bx]
    ph = [normalize(x["hypothesis"]) for x in bx]
    ch = [normalize(x["hypothesis"]) for x in cx]
    pw, cw = process_words(refs, ph), process_words(refs, ch)
    pc, cc = cer(refs, ph), cer(refs, ch)
    out = {
        "experiment_id": "0068-frozen-candidate-0064-fosd-v4-full-release-diagnostic",
        "dataset": "FPT Open Speech Dataset (FOSD), official Mendeley version 4",
        "record_doi": "10.17632/k9sxg2twv4.4",
        "license": "CC BY 4.0 as listed by the official Mendeley record; cite FPT Corporation and the DOI",
        "scope": "Complete official v4 release; all rows, no sampling or outcome-based filtering",
        "source_integrity": {"archive_sha256": archive_sha, "manifest_sha256": manifest_sha, "utterances": len(bx), "audio_seconds": parent["audio_seconds"]},
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "inference": "PyTorch FP32 greedy search on CUDA, unchanged tokenizer and decoding settings",
        "parent": {"WER": pw.wer, "CER": pc, "substitutions": pw.substitutions, "deletions": pw.deletions, "insertions": pw.insertions},
        "candidate_0064": {"WER": cw.wer, "CER": cc, "substitutions": cw.substitutions, "deletions": cw.deletions, "insertions": cw.insertions},
        "delta_candidate_minus_parent": {"WER": cw.wer - pw.wer, "CER": cc - pc},
        "changed_hypotheses": sum(x["hypothesis"] != y["hypothesis"] for x, y in zip(bx, cx)),
        "frozen_models": {"parent_checkpoint_sha256": PARENT_SHA256, "candidate_patch_sha256": PATCH_SHA256, "candidate_checkpoint_sha256": CANDIDATE_SHA256},
        "limitations": [
            "This complete mixed-source release is not a held-out test split and has no documented speaker IDs.",
            "Report complete-corpus point estimates only; no utterance bootstrap is used as a substitute for speaker-level uncertainty.",
            "This release was previously evaluated once for candidate 0008; it is a new comparison only for frozen candidate 0064.",
            "Audio-source and model pretraining overlap are unknown.",
            "This is a one-time diagnostic only; do not tune, select, threshold, or promote candidate 0064 from this result.",
        ],
        "retention": "Aggregate metrics and integrity hashes only; no source audio, transcripts, filenames, per-item hypotheses, or item-level scores are published.",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
