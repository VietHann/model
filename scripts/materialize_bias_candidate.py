#!/usr/bin/env python3
"""Create an immutable full checkpoint candidate from a base plus bias patch."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=Path("gipformer1.5-68M-rnnt"))
    p.add_argument("--patch", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if a.output_dir.exists():
        raise FileExistsError(f"candidate directory already exists: {a.output_dir}")
    base = a.model_dir / "model.pt"
    checkpoint = torch.load(base, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise TypeError("expected upstream checkpoint mapping with model state")
    state = checkpoint["model"]
    delta = torch.load(a.patch, map_location="cpu", weights_only=True)
    if torch.is_tensor(delta):
        deltas = {"bias": delta}
    elif isinstance(delta, dict) and set(delta) in ({"bias"}, {"weight", "bias"}):
        deltas = delta
    else:
        raise ValueError("patch must be a bias tensor or a {weight,bias} tensor mapping")
    for name, value in deltas.items():
        key = f"joiner.output_linear.{name}"
        if not torch.is_tensor(value) or value.shape != state[key].shape or not torch.isfinite(value).all():
            raise ValueError(f"invalid {name} patch; expected a finite tensor with shape {tuple(state[key].shape)}")
    checkpoint_hash = sha256(base)
    for name, value in deltas.items():
        key = f"joiner.output_linear.{name}"
        state[key] = (state[key].float() + value.float()).to(state[key].dtype)
    a.output_dir.mkdir(parents=True)
    torch.save(checkpoint, a.output_dir / "model.pt")
    for name in ("tokens.txt", "bpe.model", "config.json"):
        shutil.copy2(a.model_dir / name, a.output_dir / name)
    metadata = {
        "model_type": "Gipformer 1.5 68M RNN-T",
        "parent_checkpoint": str(base),
        "parent_checkpoint_sha256": checkpoint_hash,
        "weight_patch": str(a.patch),
        "weight_patch_sha256": sha256(a.patch),
        "edited_tensors": [f"joiner.output_linear.{name}" for name in deltas],
        "patch_l2": float(torch.sqrt(sum(torch.sum(value.float() ** 2) for value in deltas.values()))),
        "patch_max_abs": max(float(value.float().abs().max()) for value in deltas.values()),
        "checkpoint_sha256": sha256(a.output_dir / "model.pt"),
        "selection_status": "provisional CER-focused candidate; not promoted as global best",
    }
    (a.output_dir / "candidate.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
