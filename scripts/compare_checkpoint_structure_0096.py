#!/usr/bin/env python3
"""Compare two Zipformer RNN-T checkpoint tensor layouts without decoding audio."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise ValueError(f"Expected a checkpoint containing a 'model' mapping: {path}")
    state = checkpoint["model"]
    if not all(isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in state.items()):
        raise ValueError(f"Expected only named tensors in the 'model' mapping: {path}")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--parent-tokens", type=Path, required=True)
    parser.add_argument("--reference-tokens", type=Path, required=True)
    parser.add_argument("--reference-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    parent = read_state(args.parent_checkpoint)
    reference = read_state(args.reference_checkpoint)
    parent_shapes = {name: list(tensor.shape) for name, tensor in parent.items()}
    reference_shapes = {name: list(tensor.shape) for name, tensor in reference.items()}
    shared = sorted(parent_shapes.keys() & reference_shapes.keys())
    shared_shape_match = [name for name in shared if parent_shapes[name] == reference_shapes[name]]
    parent_only = sorted(parent_shapes.keys() - reference_shapes.keys())
    reference_only = sorted(reference_shapes.keys() - parent_shapes.keys())
    shape_mismatches = [
        {"name": name, "parent": parent_shapes[name], "reference": reference_shapes[name]}
        for name in shared
        if parent_shapes[name] != reference_shapes[name]
    ]
    parent_token_hash = sha256(args.parent_tokens)
    reference_token_hash = sha256(args.reference_tokens)

    result = {
        "reference": "zzasdf/viet_iter3_pseudo_label",
        "reference_revision": args.reference_revision,
        "reference_checkpoint": {
            "path_basename": args.reference_checkpoint.name,
            "sha256": sha256(args.reference_checkpoint),
            "tensor_count": len(reference),
            "parameter_count": sum(tensor.numel() for tensor in reference.values()),
        },
        "parent_checkpoint": {
            "path_basename": args.parent_checkpoint.name,
            "sha256": sha256(args.parent_checkpoint),
            "tensor_count": len(parent),
            "parameter_count": sum(tensor.numel() for tensor in parent.values()),
        },
        "tensor_structure": {
            "shared_tensor_names": len(shared),
            "shared_names_with_identical_shapes": len(shared_shape_match),
            "parent_only_names": parent_only,
            "reference_only_names": reference_only,
            "shape_mismatches": shape_mismatches,
        },
        "tokenizer": {
            "parent_tokens_sha256": parent_token_hash,
            "reference_tokens_sha256": reference_token_hash,
            "identical_files": parent_token_hash == reference_token_hash,
        },
        "scope": "Structural comparison only; no audio, transcripts, decoding, or benchmark metrics were used.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
