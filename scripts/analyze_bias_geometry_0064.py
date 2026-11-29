#!/usr/bin/env python3
"""Compare the two released joiner-output-bias patches without inference."""
import hashlib
import json
from pathlib import Path

import torch


PATCHES = {
    "0008": Path("patches/joiner-bias-gradient-fit59-lr02.pt"),
    "0064": Path("artifacts/candidates/0064-joiner-output-bias.pt"),
}
TOKENS = Path("models/candidates/0008-gradient-joiner-bias-lr002/tokens.txt")
OUT = Path("reports/0073-bias-geometry.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_patch(path: Path) -> torch.Tensor:
    value = torch.load(path, map_location="cpu", weights_only=True).float()
    if value.ndim != 1 or value.numel() != 2000:
        raise ValueError(f"expected a 2,000-element vector in {path}")
    return value


def main() -> None:
    tokens = [line.split()[0] for line in TOKENS.read_text(encoding="utf-8").splitlines()]
    if len(tokens) != 2000:
        raise ValueError(f"expected 2,000 tokens, got {len(tokens)}")
    patches = {name: load_patch(path) for name, path in PATCHES.items()}
    centered = {name: value - value.mean() for name, value in patches.items()}
    nonblank = {name: value[1:] - value[1:].mean() for name, value in patches.items()}
    a, b = centered["0008"], centered["0064"]

    def details(name: str) -> dict:
        value = patches[name]
        c = centered[name]
        return {
            "patch": str(PATCHES[name]),
            "patch_sha256": sha256(PATCHES[name]),
            "raw_mean": float(value.mean()),
            "raw_l2": float(value.norm()),
            "centered_l2": float(c.norm()),
            "centered_std": float(c.std(unbiased=False)),
            "blank_raw": float(value[0]),
            "blank_centered": float(c[0]),
            "blank_relative_to_nonblank_mean": float(value[0] - value[1:].mean()),
            "centered_min": float(c.min()),
            "centered_max": float(c.max()),
            "top_centered_positive": [
                {"id": i, "piece": tokens[i], "value": float(c[i])}
                for i in torch.topk(c, 12).indices.tolist()
            ],
            "top_centered_negative": [
                {"id": i, "piece": tokens[i], "value": float(c[i])}
                for i in torch.topk(-c, 12).indices.tolist()
            ],
        }

    result = {
        "experiment": "0073",
        "analysis": "post-hoc, read-only parameter geometry; no audio, hypotheses, or evaluation metrics used",
        "vocabulary_size": len(tokens),
        "blank_id": 0,
        "patches": {name: details(name) for name in PATCHES},
        "comparison": {
            "centered_cosine_similarity": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
            "nonblank_residual_cosine_similarity": float(
                torch.nn.functional.cosine_similarity(nonblank["0008"], nonblank["0064"], dim=0)
            ),
            "centered_l2_ratio_0064_over_0008": float(b.norm() / a.norm()),
            "blank_relative_delta_0064_minus_0008": float(
                (patches["0064"][0] - patches["0064"][1:].mean())
                - (patches["0008"][0] - patches["0008"][1:].mean())
            ),
        },
        "interpretation": (
            "The centered vectors describe relative output-bias changes because adding one constant "
            "to every class bias leaves softmax probabilities unchanged. Similarity is descriptive; "
            "it does not establish a causal mechanism or predict behavior on unseen audio."
        ),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["comparison"], indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
