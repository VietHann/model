#!/usr/bin/env python3
"""Create deterministic blank-logit-only variants from a learned bias patch."""
import argparse
import json
from pathlib import Path

import k2
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("patch", type=Path)
    p.add_argument("--tokens", type=Path, default=Path("gipformer1.5-68M-rnnt/tokens.txt"))
    p.add_argument("--factors", type=float, nargs="+", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    source = torch.load(a.patch, map_location="cpu", weights_only=True).float()
    table = k2.SymbolTable.from_file(str(a.tokens))
    blank_id = table["<blk>"]
    if source.ndim != 1 or not torch.isfinite(source).all():
        raise ValueError("source must be a finite one-dimensional vector")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for factor in a.factors:
        if not 0 <= factor <= 1:
            raise ValueError("sweep factors must lie between zero and one")
        patch = torch.zeros_like(source)
        patch[blank_id] = source[blank_id] * factor
        path = a.output_dir / f"blank-only-factor-{factor:g}.pt"
        torch.save(patch, path)
        meta = {"source_patch": str(a.patch), "blank_id": blank_id, "factor": factor,
                "blank_delta": float(patch[blank_id]), "non_blank_nonzero": int((patch != 0).sum()) - int(patch[blank_id] != 0),
                "patch": str(path)}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        results.append(meta)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
