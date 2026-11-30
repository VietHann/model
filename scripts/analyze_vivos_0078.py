#!/usr/bin/env python3
"""Create aggregate-only results for the preregistered VIVOS 0078 comparison."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

from jiwer import cer, process_words


def normalize(text: str) -> str:
    punctuation = string.punctuation + "“”‘’…–—"
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", punctuation))).strip()


def scores(items):
    refs = [normalize(row["reference"]) for row in items]
    hyps = [normalize(row["hypothesis"]) for row in items]
    words = process_words(refs, hyps)
    return {
        "WER": words.wer,
        "CER": cer(refs, hyps),
        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parent_run", type=Path)
    parser.add_argument("candidate_run", type=Path)
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent = json.loads(args.parent_run.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate_run.read_text(encoding="utf-8"))
    if len(parent["items"]) != len(candidate["items"]):
        raise ValueError("run sample counts differ")
    if [x["filename"] for x in parent["items"]] != [x["filename"] for x in candidate["items"]]:
        raise ValueError("sample order/filenames differ")
    grouped = defaultdict(lambda: [[], []])
    changed = 0
    for before, after in zip(parent["items"], candidate["items"]):
        if before["speaker_id"] != after["speaker_id"] or before["reference"] != after["reference"]:
            raise ValueError("speaker or reference mismatch")
        grouped[before["speaker_id"]][0].append(before)
        grouped[before["speaker_id"]][1].append(after)
        changed += before["hypothesis"] != after["hypothesis"]
    speaker_directions = {"candidate_lower_CER": 0, "equal_CER": 0, "candidate_higher_CER": 0}
    for before, after in grouped.values():
        a, b = scores(before), scores(after)
        if b["CER"] < a["CER"]:
            speaker_directions["candidate_lower_CER"] += 1
        elif b["CER"] > a["CER"]:
            speaker_directions["candidate_higher_CER"] += 1
        else:
            speaker_directions["equal_CER"] += 1
    bootstrap = json.loads(args.bootstrap.read_text(encoding="utf-8"))
    if bootstrap["utterances"] != len(parent["items"]):
        raise ValueError("bootstrap sample count mismatch")
    output = {
        "experiment_id": "0078-frozen-0064-vivos-previously-unseen-train-speakers",
        "status": "diagnostic; no promotion or default change",
        "dataset": "VIVOS v1.0 train; preregistered 11-speaker cohort",
        "utterances": len(parent["items"]),
        "speaker_clusters": len(grouped),
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "parent": scores(parent["items"]),
        "candidate_0064": scores(candidate["items"]),
        "candidate_minus_parent": {
            metric: output_value
            for metric, output_value in bootstrap["delta_candidate_minus_reference"].items()
        },
        "changed_hypotheses": changed,
        "speaker_CER_direction_counts": speaker_directions,
        "bootstrap": {
            "unit": bootstrap["bootstrap_unit"],
            "replicates": bootstrap["replicates"],
            "seed": bootstrap["seed"],
            "delta_candidate_minus_parent": bootstrap["delta_candidate_minus_reference"],
        },
        "privacy_scope": "aggregate only; no utterance IDs, speaker IDs, references, or hypotheses",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
