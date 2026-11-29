#!/usr/bin/env python3
"""Run the frozen within-speaker matched sensitivity analysis for experiment 0052."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np

PUNCTUATION = string.punctuation + "“”‘’…–—"
TRANS = str.maketrans("", "", PUNCTUATION)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().translate(TRANS)).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True,
                        help="Local-only per-item encoder-layer trace")
    parser.add_argument("--output", type=Path,
                        default=Path("reports/fleurs-0052-matched-sensitivity.json"))
    args = parser.parse_args()

    entries = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    traces = json.loads(args.trace.read_text(encoding="utf-8"))
    if len(entries) != 60 or len(traces) != len(entries):
        raise RuntimeError("Expected matching 60-row manifest and trace")
    by_speaker = defaultdict(list)
    for entry, trace in zip(entries, traces):
        if Path(entry["audio"]).resolve() != Path(trace["file"]).resolve():
            raise RuntimeError("Manifest/trace order mismatch")
        exact = normalize(entry["reference"]) == normalize(trace["hypothesis"])
        by_speaker[str(entry["speaker_id"])].append({
            "exact": exact,
            "duration_seconds": int(entry["duration_samples"]) / 16000.0,
            "reference_words": len(normalize(entry["reference"]).split()),
            "layer_rms": {
                key: value["rms"]
                for key, value in trace["encoder_layer_activations"].items()
            },
            "predictor_rms": float(np.mean(trace["predictor_rms_by_update"])),
        })

    if len(by_speaker) != 30 or any(len(rows) != 2 for rows in by_speaker.values()):
        raise RuntimeError("Expected exactly two utterances for each of 30 speakers")
    layer_names = sorted(next(iter(by_speaker.values()))[0]["layer_rms"])
    matched = []
    for rows in by_speaker.values():
        if rows[0]["exact"] == rows[1]["exact"]:
            continue
        exact_row = rows[0] if rows[0]["exact"] else rows[1]
        non_exact_row = rows[1] if rows[0]["exact"] else rows[0]
        matched.append({
            "duration_delta": non_exact_row["duration_seconds"] - exact_row["duration_seconds"],
            "duration_abs_delta": abs(non_exact_row["duration_seconds"] - exact_row["duration_seconds"]),
            "reference_word_delta": non_exact_row["reference_words"] - exact_row["reference_words"],
            "reference_word_abs_delta": abs(non_exact_row["reference_words"] - exact_row["reference_words"]),
            "layer_deltas": {
                layer: non_exact_row["layer_rms"][layer] - exact_row["layer_rms"][layer]
                for layer in layer_names
            },
            "predictor_delta": non_exact_row["predictor_rms"] - exact_row["predictor_rms"],
            "exact_layer_rms": exact_row["layer_rms"],
            "non_exact_layer_rms": non_exact_row["layer_rms"],
            "exact_predictor_rms": exact_row["predictor_rms"],
            "non_exact_predictor_rms": non_exact_row["predictor_rms"],
        })
    if not matched:
        raise RuntimeError("No speakers have one exact and one non-exact utterance")

    rng = np.random.default_rng(20261129)
    indices = rng.integers(0, len(matched), size=(20000, len(matched)))
    layer_profile = {}
    for layer in layer_names:
        exact_values = np.asarray([row["exact_layer_rms"][layer] for row in matched])
        non_exact_values = np.asarray([row["non_exact_layer_rms"][layer] for row in matched])
        deltas = non_exact_values - exact_values
        boot = (deltas[indices]).mean(axis=1)
        layer_profile[layer] = {
            "exact_mean_rms": float(exact_values.mean()),
            "non_exact_mean_rms": float(non_exact_values.mean()),
            "paired_non_exact_minus_exact_mean_rms": float(deltas.mean()),
            "paired_speaker_bootstrap_95pct_ci": np.percentile(boot, [2.5, 97.5]).tolist(),
        }

    predictor_exact = np.asarray([row["exact_predictor_rms"] for row in matched])
    predictor_non_exact = np.asarray([row["non_exact_predictor_rms"] for row in matched])
    predictor_delta = predictor_non_exact - predictor_exact
    predictor_boot = predictor_delta[indices].mean(axis=1)
    output = {
        "analysis_id": "0052-posthoc-within-speaker-matched-activation-sensitivity",
        "status": "completed_posthoc_sensitivity_same_cohort",
        "matched_speaker_pairs": len(matched),
        "speakers_not_included_same_exactness_group": 30 - len(matched),
        "duration_non_exact_minus_exact_seconds": float(np.mean([x["duration_delta"] for x in matched])),
        "mean_absolute_duration_difference_seconds": float(np.mean([x["duration_abs_delta"] for x in matched])),
        "reference_word_count_non_exact_minus_exact": float(np.mean([x["reference_word_delta"] for x in matched])),
        "mean_absolute_reference_word_count_difference": float(np.mean([x["reference_word_abs_delta"] for x in matched])),
        "encoder_layer_profile": layer_profile,
        "predictor_profile": {
            "exact_mean_rms": float(predictor_exact.mean()),
            "non_exact_mean_rms": float(predictor_non_exact.mean()),
            "paired_non_exact_minus_exact_mean_rms": float(predictor_delta.mean()),
            "paired_speaker_bootstrap_95pct_ci": np.percentile(predictor_boot, [2.5, 97.5]).tolist(),
        },
        "bootstrap_replicates": 20000,
        "bootstrap_seed": 20261129,
        "interpretation": "Post-hoc within-speaker sensitivity only. Pairing does not control all utterance-level differences and is not an independent evaluation or tuning criterion.",
        "retention": "No speaker IDs, references, hypotheses, audio, or item-level traces are included.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
