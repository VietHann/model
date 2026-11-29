#!/usr/bin/env python3
"""Summarize read-only greedy RNN-T counterfactual logit traces."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--baseline-run", type=Path)
    p.add_argument("--candidate-run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    trace = json.loads(a.trace.read_text())
    by_name = {}
    for arg in (a.baseline_run, a.candidate_run):
        if arg:
            run = json.loads(arg.read_text())
            for item in run["items"]:
                by_name.setdefault(item["filename"], {})["candidate" if arg == a.candidate_run else "baseline"] = item
    rows = []
    categories = Counter()
    baseline_margins = []
    cf_margins = []
    divergence_frames = []
    for item in trace["items"]:
        i = item["first_counterfactual_effective_argmax_divergence"]
        if i is None:
            categories["no effective argmax divergence"] += 1
            frame_record = None
        else:
            frame_record = item["joiner_frames"][i]
            b, c = frame_record["base_effective_id"], frame_record["counterfactual_effective_id"]
            if b == 0 and c != 0:
                category = "blank to nonblank"
            elif b != 0 and c == 0:
                category = "nonblank to blank"
            elif b != c:
                category = "nonblank token change"
            else:
                category = "same effective token"
            categories[category] += 1
            baseline_margins.append(frame_record["blank_to_best_nonblank_margin"])
            cf_margins.append(frame_record["counterfactual_blank_to_best_nonblank_margin"])
            divergence_frames.append(i)
        name = Path(item["file"]).name
        baseline = by_name.get(name, {}).get("baseline", {})
        candidate = by_name.get(name, {}).get("candidate", {})
        enc = item["activations"].get("encoder", {})
        embed = item["activations"].get("encoder_embed", {})
        rows.append({
            "filename": name,
            "speaker_id": baseline.get("speaker_id"),
            "reference": baseline.get("reference"),
            "baseline_hypothesis": item["hypothesis"],
            "candidate_hypothesis": candidate.get("hypothesis"),
            "first_divergence_joiner_call_index": frame_record.get("joiner_call_index", frame_record.get("frame")) if frame_record else None,
            "divergence_category": (category if i is not None else "none"),
            "base_piece": frame_record["base_argmax_piece"] if frame_record else None,
            "counterfactual_piece": frame_record["counterfactual_argmax_piece"] if frame_record else None,
            "base_blank_margin": frame_record["blank_to_best_nonblank_margin"] if frame_record else None,
            "counterfactual_blank_margin": frame_record["counterfactual_blank_to_best_nonblank_margin"] if frame_record else None,
            # The current encoder hook returns one aggregate summary rather than
            # frame-aligned output activations (the module uses time-major output).
            "encoder_output_global_l2": enc.get("l2"),
            "encoder_output_global_mean": enc.get("mean"),
            "encoder_output_global_std": enc.get("std"),
            "encoder_embed_norm_at_divergence": embed.get("frame_l2", [None])[i] if i is not None and i < len(embed.get("frame_l2", [])) else None,
        })
    def avg(xs):
        return float(statistics.mean(xs)) if xs else None
    out = {
        "trace": str(a.trace),
        "counterfactual_patch": trace.get("counterfactual_bias_patch"),
        "counterfactual_weights_mutated": not trace.get("counterfactual_is_read_only", False),
        "items": len(rows),
        "first_divergence_categories": dict(categories),
        "first_divergence_joiner_call_index_mean": avg(divergence_frames),
        "first_divergence_joiner_call_index_median": float(statistics.median(divergence_frames)) if divergence_frames else None,
        "blank_margin_at_divergence_mean": avg(baseline_margins),
        "counterfactual_blank_margin_at_divergence_mean": avg(cf_margins),
        "rows": rows,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=2))
    print("Saved", a.output)


if __name__ == "__main__":
    main()
