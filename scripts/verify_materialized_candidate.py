#!/usr/bin/env python3
"""Verify a materialized bias-patch checkpoint against its parent and patch."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


BIAS_KEY = "joiner.output_linear.bias"
EXPECTED_0064 = "6e1ba9558a3ebc0552caae4ae3976272996925390b45bac9a107a723fb8d5aff"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_state(path: Path) -> dict:
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, dict) or not isinstance(value.get("model"), dict):
        raise ValueError(f"expected a checkpoint mapping with model state: {path}")
    return value["model"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/0074-materialization-verification.json"))
    parser.add_argument("--expected-candidate-sha256", default=EXPECTED_0064)
    args = parser.parse_args()

    parent = load_state(args.parent)
    candidate = load_state(args.candidate)
    patch = torch.load(args.patch, map_location="cpu", weights_only=True)
    if not torch.is_tensor(patch) or not torch.isfinite(patch).all():
        raise ValueError("patch must be one finite tensor")
    if set(parent) != set(candidate):
        raise ValueError("parent and candidate state dict keys differ")
    if BIAS_KEY not in parent or parent[BIAS_KEY].shape != patch.shape:
        raise ValueError("patch shape does not match the parent joiner output bias")

    expected_bias = (parent[BIAS_KEY].float() + patch.float()).to(parent[BIAS_KEY].dtype)
    changed = [key for key in parent if not torch.equal(parent[key], candidate[key])]
    expected_hash = args.expected_candidate_sha256 or None
    parent_hash = sha256(args.parent)
    patch_hash = sha256(args.patch)
    candidate_hash = sha256(args.candidate)
    if changed != [BIAS_KEY]:
        raise ValueError(f"expected only {BIAS_KEY} to change, observed {changed}")
    if not torch.equal(candidate[BIAS_KEY], expected_bias):
        raise ValueError("candidate bias is not exactly parent bias plus patch")
    if expected_hash and candidate_hash != expected_hash:
        raise ValueError(f"candidate SHA-256 mismatch: expected {expected_hash}, got {candidate_hash}")

    result = {
        "experiment": "0074",
        "verification": "re-materialized checkpoint integrity; no inference or evaluation data used",
        "parent_checkpoint": args.parent.name,
        "parent_checkpoint_sha256": parent_hash,
        "patch": args.patch.name,
        "patch_sha256": patch_hash,
        "materialized_checkpoint": args.candidate.name,
        "materialized_checkpoint_sha256": candidate_hash,
        "expected_checkpoint_sha256": expected_hash,
        "state_tensor_count": len(parent),
        "unchanged_tensor_count": len(parent) - len(changed),
        "changed_tensors": changed,
        "bias_exactly_equals_parent_plus_patch": True,
        "expected_checkpoint_hash_matches": expected_hash is None or candidate_hash == expected_hash,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
