#!/usr/bin/env python3
"""Apply the frozen discovery scale rule or analyze the one-shot confirmation (0089)."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

SCALES = (0.0, 0.05, 0.1, 0.2, 0.4)
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20261130
WER_GUARDRAIL_PP = 0.10
PARENT_CHECKPOINT_SHA256 = "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
PUNCTUATION = string.punctuation + "“”‘’…–—"


def normalize(text: str) -> str:
    text = text.lower().translate(str.maketrans("", "", PUNCTUATION))
    return re.sub(r"\s+", " ", text).strip()


def load_run(path: Path, expected_scale: float) -> tuple[dict, list[dict]]:
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("decoder") != "fast_beam_search":
        raise ValueError(f"{path}: expected fast_beam_search")
    if run.get("model_checkpoint_sha256") != PARENT_CHECKPOINT_SHA256:
        raise ValueError(f"{path}: checkpoint hash does not match frozen parent")
    if run.get("model_precision") != "pytorch_fp32" or run.get("weight_patch") is not None:
        raise ValueError(f"{path}: expected unpatched PyTorch FP32 inference")
    if run.get("normalization") != "lowercase, punctuation stripped, whitespace collapsed; digits preserved":
        raise ValueError(f"{path}: normalization does not match preregistration")
    expected_settings = {"fast_beam": 20, "max_contexts": 8, "max_states": 64}
    for key, expected in expected_settings.items():
        if run.get(key) != expected:
            raise ValueError(f"{path}: {key}={run.get(key)!r}; expected {expected}")
    if run.get("ilme_scale") != expected_scale:
        raise ValueError(f"{path}: ILME scale {run.get('ilme_scale')!r} != {expected_scale}")
    items = run.get("items")
    if not isinstance(items, list) or len(items) != 400:
        raise ValueError(f"{path}: expected the complete 400-item cohort")
    for item in items:
        for field in ("filename", "speaker_id", "reference", "hypothesis"):
            if field not in item:
                raise ValueError(f"{path}: item is missing {field}")
    per_speaker: dict[str, int] = defaultdict(int)
    for item in items:
        per_speaker[str(item["speaker_id"])] += 1
    if len(per_speaker) != 200 or set(per_speaker.values()) != {2}:
        raise ValueError(f"{path}: expected 200 speakers with exactly two items each")
    return run, items


def assert_paired(reference: list[dict], candidate: list[dict], label: str) -> None:
    if len(reference) != len(candidate):
        raise ValueError(f"{label}: sample counts differ")
    for left, right in zip(reference, candidate):
        for field in ("filename", "speaker_id", "reference"):
            if left[field] != right[field]:
                raise ValueError(f"{label}: paired {field} mismatch at {left['filename']}")


def error_counts(item: dict) -> tuple[int, int, int, int]:
    ref = normalize(item["reference"])
    hyp = normalize(item["hypothesis"])
    ref_words, hyp_words = ref.split(), hyp.split()
    return (
        Levenshtein.distance(ref_words, hyp_words), max(1, len(ref_words)),
        Levenshtein.distance(ref, hyp), max(1, len(ref)),
    )


def paired_summary(reference: list[dict], candidate: list[dict]) -> dict:
    assert_paired(reference, candidate, "run comparison")
    grouped: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(8, dtype=np.int64))
    for left, right in zip(reference, candidate):
        speaker = str(left["speaker_id"])
        grouped[speaker] += np.asarray((*error_counts(left), *error_counts(right)), dtype=np.int64)
    speakers = sorted(grouped)
    counts = np.stack([grouped[speaker] for speaker in speakers])
    total = counts.sum(axis=0)

    def deltas(sampled: np.ndarray) -> tuple[float, float]:
        wer_delta = sampled[:, 4].sum(axis=1) / sampled[:, 5].sum(axis=1) - sampled[:, 0].sum(axis=1) / sampled[:, 1].sum(axis=1)
        cer_delta = sampled[:, 6].sum(axis=1) / sampled[:, 7].sum(axis=1) - sampled[:, 2].sum(axis=1) / sampled[:, 3].sum(axis=1)
        return wer_delta, cer_delta

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    wer_samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    cer_samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_REPLICATES, 256):
        stop = min(start + 256, BOOTSTRAP_REPLICATES)
        indices = rng.integers(0, len(speakers), size=(stop - start, len(speakers)))
        wer, cer = deltas(counts[indices])
        wer_samples[start:stop] = wer
        cer_samples[start:stop] = cer
    point_wer, point_cer = deltas(total[np.newaxis, np.newaxis, :])

    def ci(values: np.ndarray) -> list[float]:
        return [float(value * 100) for value in np.quantile(values, [0.025, 0.975])]

    return {
        "utterances": len(reference), "speaker_clusters": len(speakers),
        "WER_delta_percentage_points": float(point_wer[0] * 100),
        "WER_delta_95pct_CI_percentage_points": ci(wer_samples),
        "CER_delta_percentage_points": float(point_cer[0] * 100),
        "CER_delta_95pct_CI_percentage_points": ci(cer_samples),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def parse_run_spec(spec: str) -> tuple[float, Path]:
    try:
        scale_text, path_text = spec.split("=", 1)
        return float(scale_text), Path(path_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("run must be written SCALE=PATH") from error


def discovery(args: argparse.Namespace) -> None:
    runs_by_scale: dict[float, tuple[dict, list[dict]]] = {}
    for scale, path in args.run:
        if scale not in SCALES:
            raise ValueError(f"unregistered scale: {scale}")
        if scale in runs_by_scale:
            raise ValueError(f"duplicate run for scale {scale}")
        runs_by_scale[scale] = load_run(path, scale)
    if 0.0 not in runs_by_scale:
        raise ValueError("discovery requires the registered scale-0 baseline")
    baseline_run, baseline_items = runs_by_scale[0.0]
    rows = []
    for scale in sorted(runs_by_scale):
        run, items = runs_by_scale[scale]
        assert_paired(baseline_items, items, f"scale {scale}")
        summary = paired_summary(baseline_items, items)
        rows.append({"scale": scale, "source_run": run.get("manifest"), **summary,
                     "eligible_by_WER_guardrail": scale == 0.0 or
                     summary["WER_delta_95pct_CI_percentage_points"][1] <= WER_GUARDRAIL_PP})
    eligible = [row for row in rows if row["scale"] > 0 and row["eligible_by_WER_guardrail"]]
    selected = min(eligible, key=lambda row: (row["CER_delta_percentage_points"], row["scale"]))["scale"] if eligible else 0.0
    result = {
        "experiment": "0089", "phase": "discovery_scale_selection",
        "baseline_run": baseline_run.get("manifest"), "scale_results": rows,
        "wer_guardrail_upper_CI_percentage_points": WER_GUARDRAIL_PP,
        "selected_scale": selected,
        "selection_rule": "eligible nonzero scale with lowest discovery CER point estimate; ties go to smaller scale; scale 0 if none pass",
        "confirmation_status": "not analyzed by this mode",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def confirmation(args: argparse.Namespace) -> None:
    if args.selected_scale not in SCALES:
        raise ValueError("selected scale is not preregistered")
    baseline_run, baseline_items = load_run(args.baseline, 0.0)
    candidate_run, candidate_items = load_run(args.candidate, args.selected_scale)
    result = {
        "experiment": "0089", "phase": "one_shot_confirmation",
        "selected_scale": args.selected_scale,
        "baseline_run": baseline_run.get("manifest"),
        "candidate_run": candidate_run.get("manifest"),
        "confirmation": paired_summary(baseline_items, candidate_items),
        "decision_note": "One confirmation comparison only; do not retune from this cohort.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    discovery_parser = modes.add_parser("discovery", help="apply the registered discovery sweep rule")
    discovery_parser.add_argument("--run", action="append", type=parse_run_spec, required=True,
                                  help="registered scale=run.json; supply one per evaluated scale")
    discovery_parser.add_argument("--output", type=Path, default=Path("reports/0089-discovery-selection.json"))
    discovery_parser.set_defaults(func=discovery)
    confirm_parser = modes.add_parser("confirmation", help="analyze the one frozen confirmation comparison")
    confirm_parser.add_argument("--baseline", type=Path, required=True)
    confirm_parser.add_argument("--candidate", type=Path, required=True)
    confirm_parser.add_argument("--selected-scale", type=float, required=True)
    confirm_parser.add_argument("--output", type=Path, default=Path("reports/0089-confirmation-analysis.json"))
    confirm_parser.set_defaults(func=confirmation)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
