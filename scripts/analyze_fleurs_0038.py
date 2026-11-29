#!/usr/bin/env python3
"""Produce the aggregate-only paired summary for preregistered experiment 0038."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

from jiwer import process_words


def norm(text):
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("bootstrap", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    baseline = json.loads(a.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(a.candidate.read_text(encoding="utf-8"))
    bootstrap = json.loads(a.bootstrap.read_text(encoding="utf-8"))
    bx, cx = baseline["items"], candidate["items"]
    if [r["filename"] for r in bx] != [r["filename"] for r in cx]:
        raise ValueError("baseline and candidate rows are not paired")
    if [r["speaker_id"] for r in bx] != [r["speaker_id"] for r in cx]:
        raise ValueError("baseline and candidate speaker clusters are not aligned")

    refs = [norm(r["reference"]) for r in bx]
    b_hyps = [norm(r["hypothesis"]) for r in bx]
    c_hyps = [norm(r["hypothesis"]) for r in cx]
    b = process_words(refs, b_hyps)
    c = process_words(refs, c_hyps)
    groups = defaultdict(lambda: {"reference": [], "baseline": [], "candidate": []})
    for ref, bh, ch, row in zip(refs, b_hyps, c_hyps, bx):
        group = groups[str(row["speaker_id"])]
        group["reference"].append(ref)
        group["baseline"].append(bh)
        group["candidate"].append(ch)
    speaker_better_wer = speaker_equal_wer = speaker_worse_wer = 0
    speaker_better_cer = speaker_equal_cer = speaker_worse_cer = 0
    from jiwer import cer
    for group in groups.values():
        gm = process_words(group["reference"], group["baseline"])
        gc = process_words(group["reference"], group["candidate"])
        if gc.wer < gm.wer: speaker_better_wer += 1
        elif gc.wer > gm.wer: speaker_worse_wer += 1
        else: speaker_equal_wer += 1
        bc, cc = cer(group["reference"], group["baseline"]), cer(group["reference"], group["candidate"])
        if cc < bc: speaker_better_cer += 1
        elif cc > bc: speaker_worse_cer += 1
        else: speaker_equal_cer += 1

    out = {
        "experiment_id": "0038-frozen-0008-fleurs-fresh-train-clusters",
        "reference_source": "google/fleurs vi_vn train, pinned revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "interpretation": "same-source speaker-disjoint and fit-text-disjoint read-speech replication; not cross-domain evidence",
        "license": "CC-BY-4.0",
        "sample": {"utterances": len(bx), "speaker_clusters": len(groups), "utterances_per_speaker": 2},
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "parent": {"WER": b.wer, "CER": cer(refs, b_hyps), "substitutions": b.substitutions, "deletions": b.deletions, "insertions": b.insertions},
        "candidate_0008": {"WER": c.wer, "CER": cer(refs, c_hyps), "substitutions": c.substitutions, "deletions": c.deletions, "insertions": c.insertions},
        "delta_candidate_minus_parent": {
            "WER": c.wer - b.wer,
            "WER_95pct_speaker_bootstrap_CI": bootstrap["delta_candidate_minus_reference"]["WER_95pct_CI"],
            "CER": cer(refs, c_hyps) - cer(refs, b_hyps),
            "CER_95pct_speaker_bootstrap_CI": bootstrap["delta_candidate_minus_reference"]["CER_95pct_CI"],
            "bootstrap_replicates": bootstrap["replicates"],
            "bootstrap_seed": bootstrap["seed"],
        },
        "changed_hypotheses": sum(x["hypothesis"] != y["hypothesis"] for x, y in zip(bx, cx)),
        "speaker_direction_counts": {
            "WER": {"candidate_better": speaker_better_wer, "equal": speaker_equal_wer, "candidate_worse": speaker_worse_wer},
            "CER": {"candidate_better": speaker_better_cer, "equal": speaker_equal_cer, "candidate_worse": speaker_worse_cer},
        },
        "limitations": [
            "Both paired 95% intervals include zero.",
            "The sample is from FLEURS read speech; no conversational, noisy, or regional robustness claim follows.",
            "Bootstrap clusters are speakers, with only two utterances per sampled speaker.",
            "Candidate status remains provisional; this result does not authorize tuning or promotion.",
        ],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
