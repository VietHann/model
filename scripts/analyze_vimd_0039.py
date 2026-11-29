#!/usr/bin/env python3
"""Aggregate-only, region-stratified speaker-cluster analysis for ViMD 0039."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
from jiwer import process_words
from rapidfuzz.distance import Levenshtein


REGIONS = ("North", "Central", "South")
PUNCTUATION = string.punctuation + "“”‘’…–—"


def norm(text):
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", PUNCTUATION))).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--samples", type=int, default=20000)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    baseline = json.loads(a.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(a.candidate.read_text(encoding="utf-8"))
    bx, cx = baseline["items"], candidate["items"]
    if [r["filename"] for r in bx] != [r["filename"] for r in cx]:
        raise ValueError("baseline and candidate are not paired on the same rows")
    if [r["speaker_id"] for r in bx] != [r["speaker_id"] for r in cx]:
        raise ValueError("speaker clusters are misaligned")
    if [r.get("region") for r in bx] != [r.get("region") for r in cx]:
        raise ValueError("regional labels are misaligned")

    groups = {region: defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0, 0]) for region in REGIONS}
    item_changed = 0
    region_edits = {region: {"parent": {"S": 0, "D": 0, "I": 0}, "candidate": {"S": 0, "D": 0, "I": 0}} for region in REGIONS}
    for x, y in zip(bx, cx):
        region = x.get("region")
        if region not in groups:
            raise ValueError(f"unexpected region: {region}")
        ref = norm(x["reference"])
        bh = norm(x["hypothesis"])
        ch = norm(y["hypothesis"])
        if x["hypothesis"] != y["hypothesis"]:
            item_changed += 1
        bp = process_words([ref], [bh])
        cp = process_words([ref], [ch])
        # Per-speaker sufficient statistics: baseline WER errors/denominator,
        # candidate WER errors/denominator, then baseline and candidate CER
        # errors/denominator. The ninth value counts utterances.
        v = groups[region][str(x["speaker_id"])]
        ref_words = max(1, len(ref.split()))
        ref_chars = max(1, len(ref))
        b_char_errors = Levenshtein.distance(ref, bh)
        c_char_errors = Levenshtein.distance(ref, ch)
        v[0] += bp.substitutions + bp.deletions + bp.insertions
        v[1] += ref_words
        v[2] += cp.substitutions + cp.deletions + cp.insertions
        v[3] += ref_words
        v[4] += b_char_errors
        v[5] += ref_chars
        v[6] += c_char_errors
        v[7] += ref_chars
        v[8] += 1
        for name, proc in (("parent", bp), ("candidate", cp)):
            region_edits[region][name]["S"] += proc.substitutions
            region_edits[region][name]["D"] += proc.deletions
            region_edits[region][name]["I"] += proc.insertions

    def region_rates(stat_matrix, pick=None):
        # stat_matrix rows contain the nine speaker-level sufficient stats.
        idx = np.arange(len(stat_matrix)) if pick is None else pick
        s = np.asarray(stat_matrix, dtype=np.int64)[idx].sum(axis=0)
        return np.array([s[0] / s[1], s[2] / s[3], s[4] / s[5], s[6] / s[7]], dtype=float)

    point = {}
    per_region_delta = {}
    matrices = {}
    for region in REGIONS:
        matrices[region] = np.asarray(list(groups[region].values()), dtype=np.int64)
        if matrices[region].shape[0] != 20:
            raise ValueError(f"expected 20 speaker clusters for {region}, got {matrices[region].shape[0]}")
        rates = region_rates(matrices[region])
        point[region] = {"parent_WER": float(rates[0]), "candidate_WER": float(rates[1]), "parent_CER": float(rates[2]), "candidate_CER": float(rates[3])}
        per_region_delta[region] = np.array([rates[1] - rates[0], rates[3] - rates[2]])

    rng = np.random.default_rng(a.seed)
    macro_delta = np.empty((a.samples, 2), dtype=np.float64)
    regional_delta = {region: np.empty((a.samples, 2), dtype=np.float64) for region in REGIONS}
    for i in range(a.samples):
        deltas = []
        for region in REGIONS:
            picks = rng.integers(0, 20, size=20)
            rates = region_rates(matrices[region], picks)
            d = np.array([rates[1] - rates[0], rates[3] - rates[2]])
            regional_delta[region][i] = d
            deltas.append(d)
        macro_delta[i] = np.mean(deltas, axis=0)

    macro_point = np.mean(np.stack([per_region_delta[r] for r in REGIONS]), axis=0)
    def ci(values): return [float(v) for v in np.quantile(values, [0.025, 0.975])]
    def pct(v): return [float(x * 100) for x in v]

    out = {
        "experiment_id": "0039-frozen-0008-vimd-multidialect-test",
        "source": "nguyendv02/ViMD_Dataset test split, revision 3a5b30157034e7eadd5c75fae1a820c6f9383398",
        "license": "CC-BY-NC-ND-4.0; non-commercial research; no source data redistribution",
        "sample": {"utterances": len(bx), "speaker_clusters": sum(len(groups[r]) for r in REGIONS), "utterances_per_region": {r: sum(g[8] for g in groups[r].values()) for r in REGIONS}, "speaker_clusters_per_region": {r: len(groups[r]) for r in REGIONS}},
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "metric_note": "Vietnamese whitespace-token WER approximates syllable error rate.",
        "regional_rates": point,
        "macro_average_equal_region_weight": {
            "delta_candidate_minus_parent_WER": float(macro_point[0]),
            "delta_candidate_minus_parent_WER_percentage_points": float(macro_point[0] * 100),
            "WER_95pct_stratified_speaker_bootstrap_CI_percentage_points": pct(ci(macro_delta[:, 0])),
            "delta_candidate_minus_parent_CER": float(macro_point[1]),
            "delta_candidate_minus_parent_CER_percentage_points": float(macro_point[1] * 100),
            "CER_95pct_stratified_speaker_bootstrap_CI_percentage_points": pct(ci(macro_delta[:, 1])),
            "replicates": a.samples,
            "seed": a.seed,
            "bootstrap": "resample 20 speakers with replacement within each region; compute regional pooled rates, then equally average regional changes",
        },
        "regional_deltas_percentage_points": {
            r: {
                "WER": float(per_region_delta[r][0] * 100),
                "WER_95pct_stratified_speaker_bootstrap_CI": pct(ci(regional_delta[r][:, 0])),
                "CER": float(per_region_delta[r][1] * 100),
                "CER_95pct_stratified_speaker_bootstrap_CI": pct(ci(regional_delta[r][:, 1])),
            } for r in REGIONS
        },
        "edit_counts": region_edits,
        "changed_hypotheses": item_changed,
        "limitations": [
            "One-time sample from the authors' test split; do not tune or promote based on this result.",
            "The split is balanced by macro-region for this sample and does not represent natural dataset prevalence.",
            "Broadcast speech from provincial stations is not spontaneous conversation.",
            "Bootstrap uncertainty uses 20 speakers per region and only two utterances per speaker.",
            "The base checkpoint's pretraining overlap with ViMD is unknown.",
            "Source transcripts, speaker IDs, filenames, audio and per-item hypotheses are excluded from this aggregate report.",
        ],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
