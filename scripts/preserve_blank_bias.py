#!/usr/bin/env python3
"""Ablate a joiner-bias patch's effect on the RNN-T blank token."""
import argparse
import json
from pathlib import Path

import k2
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("patch", type=Path)
    p.add_argument("--tokens", type=Path, default=Path("gipformer1.5-68M-rnnt/tokens.txt"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    delta = torch.load(a.patch, map_location="cpu", weights_only=True)
    table = k2.SymbolTable.from_file(str(a.tokens))
    blank_id = table["<blk>"]
    if not torch.is_tensor(delta) or delta.ndim != 1 or not torch.isfinite(delta).all():
        raise ValueError("expected a finite one-dimensional additive bias patch")
    original_blank_delta = float(delta[blank_id])
    delta = delta.clone()
    delta[blank_id] = 0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(delta, a.output)
    meta = {
        "method": "post-hoc ablation: restore original joiner output bias for <blk> only",
        "parent_patch": str(a.patch),
        "blank_id": blank_id,
        "removed_blank_delta": original_blank_delta,
        "new_blank_delta": float(delta[blank_id]),
        "patch_l2": float(delta.float().norm()),
        "output": str(a.output),
    }
    a.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
