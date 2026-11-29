#!/usr/bin/env python3
"""Write an aggregate-only paired summary for frozen candidate experiment 0060."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
from jiwer import cer, process_words


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip()


def rate_directions(groups, metric):
    out = {"candidate_better": 0, "equal": 0, "candidate_worse": 0}
    for group in groups.values():
        before = metric(group["reference"], group["parent"])
        after = metric(group["reference"], group["candidate"])
        key = "candidate_better" if after < before else "candidate_worse" if after > before else "equal"
        out[key] += 1
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("bootstrap", type=Path)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    parent = json.loads(a.parent.read_text(encoding="utf-8"))
    candidate = json.loads(a.candidate.read_text(encoding="utf-8"))
    bootstrap = json.loads(a.bootstrap.read_text(encoding="utf-8"))
    manifest = [json.loads(line) for line in a.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    bx, cx = parent["items"], candidate["items"]
    if len(bx) != 480 or len(cx) != 480 or len(manifest) != 480:
        raise ValueError("expected exactly 480 manifest and paired output rows")
    if [r["filename"] for r in bx] != [r["filename"] for r in cx] != [r["filename"] for r in manifest]:
        raise ValueError("parent, candidate, and frozen manifest rows do not align")
    if [r["speaker_id"] for r in bx] != [r["speaker_id"] for r in cx] != [r["speaker_id"] for r in manifest]:
        raise ValueError("parent, candidate, and frozen manifest speaker groups do not align")

    refs = [norm(row["reference"]) for row in bx]
    parent_hyps = [norm(row["hypothesis"]) for row in bx]
    candidate_hyps = [norm(row["hypothesis"]) for row in cx]
    pm = process_words(refs, parent_hyps)
    cm = process_words(refs, candidate_hyps)
    groups = defaultdict(lambda: {"reference": [], "parent": [], "candidate": []})
    for ref, ph, ch, row in zip(refs, parent_hyps, candidate_hyps, bx):
        group = groups[str(row["speaker_id"])]
        group["reference"].append(ref)
        group["parent"].append(ph)
        group["candidate"].append(ch)

    per_speaker = {"WER": [], "CER": []}
    for group in groups.values():
        per_speaker["WER"].append(
            process_words(group["reference"], group["candidate"]).wer
            - process_words(group["reference"], group["parent"]).wer
        )
        per_speaker["CER"].append(
            cer(group["reference"], group["candidate"])
            - cer(group["reference"], group["parent"])
        )

    def spread(values):
        q = np.quantile(values, [0.25, 0.5, 0.75])
        return {"q25": float(q[0]), "median": float(q[1]), "q75": float(q[2])}

    w_delta = cm.wer - pm.wer
    c_delta = cer(refs, candidate_hyps) - cer(refs, parent_hyps)
    norm_hashes = {
        "parent_checkpoint_sha256": "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2",
        "candidate_checkpoint_sha256": "ec58032507e20ead3a0c80ee9337d5d98eb2ee8d42ce9e64eff09c8074416937",
        "patch_sha256": "b4c6f93509e4f6984b8c035345098890e32c7ffbd8a3c0be95e9ceb55299f194",
        "manifest_sha256": __import__("hashlib").sha256(a.manifest.read_bytes()).hexdigest(),
    }
    out = {
        "experiment_id": "0060-frozen-0008-fleurs-fresh-train-240-speaker-replication",
        "status": "completed_frozen_same_source_replication",
        "source": "google/fleurs vi_vn train, pinned revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "license": "CC-BY-4.0",
        "frozen_hashes": norm_hashes,
        "sample": {"utterances": len(bx), "speaker_clusters": len(groups), "utterances_per_speaker": 2},
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "parent": {"WER": pm.wer, "CER": cer(refs, parent_hyps), "substitutions": pm.substitutions, "deletions": pm.deletions, "insertions": pm.insertions},
        "candidate_0008": {"WER": cm.wer, "CER": cer(refs, candidate_hyps), "substitutions": cm.substitutions, "deletions": cm.deletions, "insertions": cm.insertions},
        "delta_candidate_minus_parent": {
            "WER": w_delta,
            "WER_percentage_points": 100 * w_delta,
            "WER_95pct_speaker_bootstrap_CI": bootstrap["delta_candidate_minus_reference"]["WER_95pct_CI"],
            "CER": c_delta,
            "CER_percentage_points": 100 * c_delta,
            "CER_95pct_speaker_bootstrap_CI": bootstrap["delta_candidate_minus_reference"]["CER_95pct_CI"],
            "bootstrap_replicates": bootstrap["replicates"],
            "bootstrap_seed": bootstrap["seed"],
        },
        "changed_hypotheses": sum(x["hypothesis"] != y["hypothesis"] for x, y in zip(bx, cx)),
        "speaker_direction_counts": {
            "WER": rate_directions(groups, lambda r, h: process_words(r, h).wer),
            "CER": rate_directions(groups, cer),
        },
        "speaker_level_delta_spread": {key: spread(value) for key, value in per_speaker.items()},
        "interpretation": "Fresh speakers, filenames, and normalized references relative to all scanned prior FLEURS train manifests. This is a same-source read-speech replication; do not tune or promote candidate 0008 from this result. Potential pretraining overlap is unknown.",
        "retention": "Only aggregate metrics are published. Audio, manifest, references, hypotheses, and per-item results remain local.",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
