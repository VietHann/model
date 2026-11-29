#!/usr/bin/env python3
"""Post-hoc pooled analysis of all eligible full-strength 0008 FLEURS cohorts."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
from jiwer import process_words
from rapidfuzz.distance import Levenshtein


EXPECTED = {
    "0017": 30,
    "0027": 30,
    "0038": 60,
    "0053": 120,
}
PATCH = "patches/joiner-bias-gradient-fit59-lr02.pt"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip()


def item_counts(reference: str, hypothesis: str) -> tuple[int, int, int, int]:
    ref = norm(reference)
    hyp = norm(hypothesis)
    words = ref.split()
    return (
        Levenshtein.distance(words, hyp.split()),
        max(1, len(words)),
        Levenshtein.distance(ref, hyp),
        max(1, len(ref)),
    )


def score(rows: list[dict], which: str) -> dict:
    refs = [norm(row["reference"]) for row in rows]
    hyps = [norm(row["hypothesis"]) for row in rows]
    word = process_words(refs, hyps)
    return {
        "WER": word.wer,
        "CER": sum(Levenshtein.distance(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r) for r in refs)),
        "substitutions": word.substitutions,
        "deletions": word.deletions,
        "insertions": word.insertions,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", action="append", nargs=3, metavar=("ID", "PARENT_JSON", "CANDIDATE_JSON"), required=True)
    p.add_argument("--fit-manifest", type=Path, required=True)
    p.add_argument("--replicates", type=int, default=20000)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--leave-one-cohort-out-output", type=Path)
    a = p.parse_args()
    cohort_specs = {entry[0]: (Path(entry[1]), Path(entry[2])) for entry in a.cohort}
    if set(cohort_specs) != set(EXPECTED) or len(a.cohort) != len(EXPECTED):
        raise ValueError(f"include exactly the preregistered cohorts: {sorted(EXPECTED)}")

    fit_refs = {
        str(row["normalized_reference"])
        for row in (json.loads(line) for line in a.fit_manifest.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    seen_speakers: set[str] = set()
    seen_filenames: set[str] = set()
    seen_references: set[str] = set()
    cohort_groups: dict[str, dict[str, list[list[int]]]] = {}
    cohort_rows: dict[str, tuple[list[dict], list[dict]]] = {}
    cohort_points: dict[str, dict] = {}
    direction_counts = {name: {"candidate_better": 0, "equal": 0, "candidate_worse": 0} for name in ("WER", "CER")}
    changed = 0

    for cohort_id in sorted(EXPECTED):
        parent_path, candidate_path = cohort_specs[cohort_id]
        parent, candidate = json.loads(parent_path.read_text()), json.loads(candidate_path.read_text())
        if parent.get("model_precision") != "pytorch_fp32" or candidate.get("model_precision") != "pytorch_fp32":
            raise ValueError(f"{cohort_id}: unexpected precision")
        if parent.get("decoder") != "greedy_search" or candidate.get("decoder") != "greedy_search":
            raise ValueError(f"{cohort_id}: unexpected decoder")
        if candidate.get("weight_patch") != PATCH:
            raise ValueError(f"{cohort_id}: not the preregistered full-strength patch")
        if parent.get("normalization") != "lowercase, punctuation stripped, whitespace collapsed; digits preserved":
            raise ValueError(f"{cohort_id}: unexpected normalization")
        if candidate.get("normalization") != parent.get("normalization"):
            raise ValueError(f"{cohort_id}: parent/candidate normalization differs")
        b_rows, c_rows = parent["items"], candidate["items"]
        if len(b_rows) != len(c_rows) or [r["filename"] for r in b_rows] != [r["filename"] for r in c_rows]:
            raise ValueError(f"{cohort_id}: parent/candidate rows are not paired")
        if [r["speaker_id"] for r in b_rows] != [r["speaker_id"] for r in c_rows]:
            raise ValueError(f"{cohort_id}: parent/candidate speakers are not aligned")
        for b, c in zip(b_rows, c_rows):
            if b["reference"] != c["reference"]:
                raise ValueError(f"{cohort_id}: parent/candidate references differ")

        groups: dict[str, list[list[int]]] = defaultdict(list)
        by_speaker_rows: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"refs": [], "parent": [], "candidate": []})
        cohort_filenames: set[str] = set()
        cohort_references: set[str] = set()
        for b, c in zip(b_rows, c_rows):
            speaker = str(b["speaker_id"])
            filename = str(b["filename"])
            reference = norm(str(b["reference"]))
            if speaker in seen_speakers:
                raise ValueError(f"speaker overlap across included cohorts: {cohort_id}")
            if filename in seen_filenames or filename in cohort_filenames:
                raise ValueError(f"filename overlap across included cohorts: {cohort_id}")
            if reference in seen_references:
                raise ValueError(f"normalized reference overlap across included cohorts: {cohort_id}")
            if reference in fit_refs:
                raise ValueError(f"candidate-fit transcript overlap detected in {cohort_id}")
            cohort_filenames.add(filename)
            cohort_references.add(reference)
            by_speaker_rows[speaker]["refs"].append(reference)
            by_speaker_rows[speaker]["parent"].append(norm(str(b["hypothesis"])))
            by_speaker_rows[speaker]["candidate"].append(norm(str(c["hypothesis"])))
            groups[speaker].append([*item_counts(b["reference"], b["hypothesis"]), *item_counts(c["reference"], c["hypothesis"])])
            changed += b["hypothesis"] != c["hypothesis"]
        counts_per_speaker = {speaker: len(rows) for speaker, rows in groups.items()}
        if len(groups) != EXPECTED[cohort_id] or set(counts_per_speaker.values()) != {2}:
            raise ValueError(f"{cohort_id}: unexpected cluster structure")
        seen_speakers.update(groups)
        seen_filenames.update(cohort_filenames)
        seen_references.update(cohort_references)

        b_score, c_score = score(b_rows, "parent"), score(c_rows, "candidate")
        cohort_points[cohort_id] = {
            "utterances": len(b_rows),
            "speaker_clusters": len(groups),
            "parent": b_score,
            "candidate_0008": c_score,
            "delta_candidate_minus_parent_pp": {
                "WER": 100 * (c_score["WER"] - b_score["WER"]),
                "CER": 100 * (c_score["CER"] - b_score["CER"]),
            },
        }
        cohort_groups[cohort_id] = groups
        cohort_rows[cohort_id] = (b_rows, c_rows)

        for speaker_rows in by_speaker_rows.values():
            refs = speaker_rows["refs"]
            b_hyps, c_hyps = speaker_rows["parent"], speaker_rows["candidate"]
            bwer = process_words(refs, b_hyps).wer
            cwer = process_words(refs, c_hyps).wer
            direction_counts["WER"]["candidate_better" if cwer < bwer else "candidate_worse" if cwer > bwer else "equal"] += 1
            bcer = sum(Levenshtein.distance(r, h) for r, h in zip(refs, b_hyps)) / max(1, sum(len(r) for r in refs))
            ccer = sum(Levenshtein.distance(r, h) for r, h in zip(refs, c_hyps)) / max(1, sum(len(r) for r in refs))
            direction_counts["CER"]["candidate_better" if ccer < bcer else "candidate_worse" if ccer > bcer else "equal"] += 1

    all_parent = [r for key in sorted(cohort_rows) for r in cohort_rows[key][0]]
    all_candidate = [r for key in sorted(cohort_rows) for r in cohort_rows[key][1]]
    parent_score = score(all_parent, "parent")
    candidate_score = score(all_candidate, "candidate")

    # Speaker-level sufficient statistics: W errors/ref words, C errors/ref chars,
    # then the same four values for the paired candidate.
    arrays = {}
    for cohort_id, groups in cohort_groups.items():
        arrays[cohort_id] = np.asarray([np.asarray(rows, dtype=np.int64).sum(axis=0) for rows in groups.values()], dtype=np.int64)
    rng = np.random.default_rng(a.seed)
    boot_wer = np.empty(a.replicates, dtype=np.float64)
    boot_cer = np.empty(a.replicates, dtype=np.float64)
    for i in range(a.replicates):
        totals = np.zeros(8, dtype=np.int64)
        for cohort_id in sorted(arrays):
            arr = arrays[cohort_id]
            selected = rng.integers(0, len(arr), size=len(arr))
            totals += arr[selected].sum(axis=0)
        boot_wer[i] = totals[4] / totals[5] - totals[0] / totals[1]
        boot_cer[i] = totals[6] / totals[7] - totals[2] / totals[3]

    influence = None
    if a.leave_one_cohort_out_output:
        influence = {}
        for omitted in sorted(arrays):
            retained = [cohort_id for cohort_id in sorted(arrays) if cohort_id != omitted]
            point_totals = sum((arrays[cohort_id].sum(axis=0) for cohort_id in retained), start=np.zeros(8, dtype=np.int64))
            point_wer = point_totals[4] / point_totals[5] - point_totals[0] / point_totals[1]
            point_cer = point_totals[6] / point_totals[7] - point_totals[2] / point_totals[3]
            local_rng = np.random.default_rng(a.seed)
            loo_wer = np.empty(a.replicates, dtype=np.float64)
            loo_cer = np.empty(a.replicates, dtype=np.float64)
            for i in range(a.replicates):
                totals = np.zeros(8, dtype=np.int64)
                for cohort_id in retained:
                    arr = arrays[cohort_id]
                    selected = local_rng.integers(0, len(arr), size=len(arr))
                    totals += arr[selected].sum(axis=0)
                loo_wer[i] = totals[4] / totals[5] - totals[0] / totals[1]
                loo_cer[i] = totals[6] / totals[7] - totals[2] / totals[3]
            clusters = sum(len(arrays[cohort_id]) for cohort_id in retained)
            influence[omitted] = {
                "omitted_cohort": omitted,
                "retained_cohorts": retained,
                "utterances": 2 * clusters,
                "speaker_clusters": clusters,
                "delta_candidate_minus_parent": {
                    "WER": float(point_wer),
                    "WER_percentage_points": 100 * float(point_wer),
                    "WER_95pct_stratified_speaker_bootstrap_CI": [float(x) for x in np.quantile(loo_wer, [0.025, 0.975])],
                    "CER": float(point_cer),
                    "CER_percentage_points": 100 * float(point_cer),
                    "CER_95pct_stratified_speaker_bootstrap_CI": [float(x) for x in np.quantile(loo_cer, [0.025, 0.975])],
                    "bootstrap_replicates": a.replicates,
                    "bootstrap_seed": a.seed,
                },
            }
        a.leave_one_cohort_out_output.parent.mkdir(parents=True, exist_ok=True)
        a.leave_one_cohort_out_output.write_text(json.dumps({
            "analysis_id": "0056-posthoc-pooled-fleurs-leave-one-cohort-out-sensitivity",
            "status": "completed_posthoc_influence_analysis",
            "plan": "experiments/0056-posthoc-fleurs-pooled-leave-one-cohort-out-plan.json",
            "full_pooled_experiment": "0055-posthoc-pooled-fleurs-full-strength-0008-fresh-speaker-cohorts",
            "leave_one_cohort_out": influence,
            "interpretation": "Post-hoc influence check. Report every cohort omission; this is not independent validation, cross-domain evidence, or a tuning criterion.",
            "retention": "Aggregate cohort-level summaries only; all item-level data remain local.",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    delta_wer = candidate_score["WER"] - parent_score["WER"]
    delta_cer = candidate_score["CER"] - parent_score["CER"]
    out = {
        "analysis_id": "0055-posthoc-pooled-fleurs-full-strength-0008-fresh-speaker-cohorts",
        "status": "completed_posthoc_pooled_descriptive_analysis",
        "plan": "experiments/0055-posthoc-pooled-fleurs-full-strength-0008-plan.json",
        "source": "google/fleurs vi_vn train, pinned revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "license": "CC-BY-4.0",
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "cohorts": cohort_points,
        "pooled_sample": {"utterances": len(all_parent), "speaker_clusters": len(seen_speakers), "utterances_per_speaker": 2},
        "parent": parent_score,
        "candidate_0008": candidate_score,
        "delta_candidate_minus_parent": {
            "WER": delta_wer,
            "WER_percentage_points": 100 * delta_wer,
            "WER_95pct_stratified_speaker_bootstrap_CI": [float(x) for x in np.quantile(boot_wer, [0.025, 0.975])],
            "CER": delta_cer,
            "CER_percentage_points": 100 * delta_cer,
            "CER_95pct_stratified_speaker_bootstrap_CI": [float(x) for x in np.quantile(boot_cer, [0.025, 0.975])],
            "bootstrap_replicates": a.replicates,
            "bootstrap_seed": a.seed,
        },
        "changed_hypotheses": int(changed),
        "speaker_direction_counts": direction_counts,
        "overlap_checks": {"speaker_overlap": 0, "filename_overlap": 0, "normalized_reference_overlap_across_cohorts": 0, "fit_reference_overlap": 0},
        "interpretation": "Post-hoc pooled estimate across already analyzed cohorts. It summarizes FLEURS read speech only, is not a fresh independent validation, and does not change candidate status or authorize tuning.",
        "retention": "Aggregate statistics only; all source manifests and per-item outputs remain local.",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
