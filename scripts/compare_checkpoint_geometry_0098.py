#!/usr/bin/env python3
"""Summarize parameter-space distance between matching RNN-T checkpoints."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch


UNUSED_PARENT_KEYS = {"ctc_output.1.weight", "ctc_output.1.bias"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise ValueError(f"Expected a checkpoint with a 'model' mapping: {path}")
    state = checkpoint["model"]
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError(f"Expected named tensors in checkpoint: {path}")
    return state


def empty_stats() -> dict[str, object]:
    return {
        "tensor_count": 0,
        "parameter_count": 0,
        "dot": 0.0,
        "parent_norm_sq": 0.0,
        "reference_norm_sq": 0.0,
        "difference_norm_sq": 0.0,
        "per_tensor_cosines": [],
    }


def add_tensor(stats: dict[str, object], parent: torch.Tensor, reference: torch.Tensor) -> None:
    p = parent.detach().to(dtype=torch.float64).reshape(-1)
    r = reference.detach().to(dtype=torch.float64).reshape(-1)
    dot = torch.dot(p, r).item()
    p_norm_sq = torch.dot(p, p).item()
    r_norm_sq = torch.dot(r, r).item()
    diff = r - p
    diff_norm_sq = torch.dot(diff, diff).item()
    stats["tensor_count"] += 1
    stats["parameter_count"] += p.numel()
    stats["dot"] += dot
    stats["parent_norm_sq"] += p_norm_sq
    stats["reference_norm_sq"] += r_norm_sq
    stats["difference_norm_sq"] += diff_norm_sq
    if p_norm_sq > 0 and r_norm_sq > 0:
        stats["per_tensor_cosines"].append(dot / ((p_norm_sq * r_norm_sq) ** 0.5))


def finish_stats(stats: dict[str, object]) -> dict[str, object]:
    p_norm_sq = stats.pop("parent_norm_sq")
    r_norm_sq = stats.pop("reference_norm_sq")
    difference_norm_sq = stats.pop("difference_norm_sq")
    dot = stats.pop("dot")
    cosines = stats.pop("per_tensor_cosines")
    parent_norm = p_norm_sq**0.5
    reference_norm = r_norm_sq**0.5
    result = dict(stats)
    result.update(
        {
            "aggregate_cosine_similarity": dot / (parent_norm * reference_norm),
            "relative_l2_delta_to_parent": difference_norm_sq**0.5 / parent_norm,
            "reference_to_parent_norm_ratio": reference_norm / parent_norm,
            "median_tensor_cosine_similarity": float(torch.quantile(torch.tensor(cosines), 0.5)),
            "p10_tensor_cosine_similarity": float(torch.quantile(torch.tensor(cosines), 0.1)),
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    parent = read_state(args.parent_checkpoint)
    reference = read_state(args.reference_checkpoint)
    parent_keys = set(parent) - UNUSED_PARENT_KEYS
    reference_keys = set(reference)
    if set(parent) & UNUSED_PARENT_KEYS != UNUSED_PARENT_KEYS:
        raise ValueError("Parent checkpoint must contain both known unused CTC tensors")
    if parent_keys != reference_keys:
        raise ValueError(
            f"Checkpoint key sets differ after excluding unused parent CTC tensors: "
            f"parent-only={sorted(parent_keys - reference_keys)}, "
            f"reference-only={sorted(reference_keys - parent_keys)}"
        )

    groups: dict[str, dict[str, object]] = defaultdict(empty_stats)
    encoder_stacks: dict[str, dict[str, object]] = defaultdict(empty_stats)
    encoder_layers: dict[str, dict[str, object]] = defaultdict(empty_stats)
    total = empty_stats()
    for name in sorted(parent_keys):
        if parent[name].shape != reference[name].shape:
            raise ValueError(
                f"Shape mismatch for {name}: {tuple(parent[name].shape)} vs "
                f"{tuple(reference[name].shape)}"
            )
        group = name.split(".", 1)[0]
        add_tensor(groups[group], parent[name], reference[name])
        parts = name.split(".")
        if len(parts) >= 4 and parts[:2] == ["encoder", "encoders"]:
            add_tensor(encoder_stacks[parts[2]], parent[name], reference[name])
            if len(parts) >= 6 and parts[3] == "layers":
                add_tensor(encoder_layers[f"stack_{parts[2]}_layer_{parts[4]}"], parent[name], reference[name])
        add_tensor(total, parent[name], reference[name])

    result = {
        "analysis": "parameter-space geometry; no model inference or dataset data used",
        "parent_checkpoint": {
            "sha256": sha256(args.parent_checkpoint),
            "tensor_count_including_unused_ctc": len(parent),
            "path_basename": args.parent_checkpoint.name,
        },
        "reference_checkpoint": {
            "sha256": sha256(args.reference_checkpoint),
            "reference": "zzasdf/viet_iter3_pseudo_label",
            "revision": args.reference_revision,
            "tensor_count": len(reference),
            "path_basename": args.reference_checkpoint.name,
        },
        "compared_tensor_names": len(parent_keys),
        "excluded_parent_keys": sorted(UNUSED_PARENT_KEYS),
        "overall": finish_stats(total),
        "modules": {name: finish_stats(value) for name, value in sorted(groups.items())},
        "encoder_stacks": {name: finish_stats(value) for name, value in sorted(encoder_stacks.items())},
        "encoder_layers": {name: finish_stats(value) for name, value in sorted(encoder_layers.items())},
        "interpretation_boundary": (
            "Parameter similarity is descriptive only. It does not establish compatible function, "
            "accuracy, or benefit from checkpoint averaging/interpolation."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
