#!/usr/bin/env python3
"""Create an aggregate-only paired summary for frozen candidate experiment 0053."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

from jiwer import cer, process_words


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("bootstrap", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    parent = json.loads(a.parent.read_text(encoding="utf-8"))
    candidate = json.loads(a.candidate.read_text(encoding="utf-8"))
    bootstrap = json.loads(a.bootstrap.read_text(encoding="utf-8"))
    bx, cx = parent["items"], candidate["items"]
    if [r["filename"] for r in bx] != [r["filename"] for r in cx]:
        raise ValueError("parent and candidate rows are not paired")
    if [r["speaker_id"] for r in bx] != [r["speaker_id"] for r in cx]:
        raise ValueError("parent and candidate speaker clusters are not aligned")

    refs = [norm(r["reference"]) for r in bx]
    parent_hyps = [norm(r["hypothesis"]) for r in bx]
    candidate_hyps = [norm(r["hypothesis"]) for r in cx]
    pm = process_words(refs, parent_hyps)
    cm = process_words(refs, candidate_hyps)
    groups = defaultdict(lambda: {"reference": [], "parent": [], "candidate": []})
    for ref, ph, ch, row in zip(refs, parent_hyps, candidate_hyps, bx):
        group = groups[str(row["speaker_id"])]
        group["reference"].append(ref)
        group["parent"].append(ph)
        group["candidate"].append(ch)

    directions = {metric: {"candidate_better": 0, "equal": 0, "candidate_worse": 0} for metric in ("WER", "CER")}
    for group in groups.values():
        before = process_words(group["reference"], group["parent"]).wer
        after = process_words(group["reference"], group["candidate"]).wer
        directions["WER"]["candidate_better" if after < before else "candidate_worse" if after > before else "equal"] += 1
        before = cer(group["reference"], group["parent"])
        after = cer(group["reference"], group["candidate"])
        directions["CER"]["candidate_better" if after < before else "candidate_worse" if after > before else "equal"] += 1

    delta = bootstrap["delta_candidate_minus_reference"]
    out = {
        "experiment_id": "0053-frozen-0008-fleurs-fresh-train-120-speaker-replication",
        "reference_source": "google/fleurs vi_vn train, pinned revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "license": "CC-BY-4.0",
        "sample": {"utterances": len(bx), "speaker_clusters": len(groups), "utterances_per_speaker": 2},
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "parent": {"WER": pm.wer, "CER": cer(refs, parent_hyps), "substitutions": pm.substitutions, "deletions": pm.deletions, "insertions": pm.insertions},
        "candidate_0008": {"WER": cm.wer, "CER": cer(refs, candidate_hyps), "substitutions": cm.substitutions, "deletions": cm.deletions, "insertions": cm.insertions},
        "delta_candidate_minus_parent": {
            "WER": cm.wer - pm.wer,
            "WER_percentage_points": 100 * (cm.wer - pm.wer),
            "WER_95pct_speaker_bootstrap_CI": delta["WER_95pct_CI"],
            "CER": cer(refs, candidate_hyps) - cer(refs, parent_hyps),
            "CER_percentage_points": 100 * (cer(refs, candidate_hyps) - cer(refs, parent_hyps)),
            "CER_95pct_speaker_bootstrap_CI": delta["CER_95pct_CI"],
            "bootstrap_replicates": bootstrap["replicates"],
            "bootstrap_seed": bootstrap["seed"],
        },
        "changed_hypotheses": sum(x["hypothesis"] != y["hypothesis"] for x, y in zip(bx, cx)),
        "speaker_direction_counts": directions,
        "interpretation": "Frozen candidate 0008 has slightly lower CER and slightly higher WER point estimates; both speaker-cluster intervals include zero. Same-source read-speech replication only; no promotion or tuning follows.",
        "limitations": [
            "Both paired 95% speaker-cluster bootstrap intervals include zero.",
            "FLEURS is read speech and possible pretraining overlap is unknown.",
            "No conversational, noisy, or regional robustness claim follows.",
            "Candidate remains provisional; do not tune or promote based on this cohort.",
        ],
        "retention": "Only aggregate metrics are published. Audio, manifest, references, hypotheses, and per-item results remain local.",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
