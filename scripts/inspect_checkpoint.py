#!/usr/bin/env python3
"""Read-only structural and weight statistics for Gipformer checkpoints."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch


def inspect(path: Path):
    # Checkpoints from the model publisher are pickle-based; load only trusted local files.
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or not isinstance(obj.get("model"), dict):
        raise ValueError("Expected checkpoint mapping with a 'model' state_dict")
    state = obj["model"]
    rows, groups = [], defaultdict(lambda: {"tensors": 0, "parameters": 0})
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            continue
        x = tensor.detach().float()
        group = name.split(".", 1)[0]
        groups[group]["tensors"] += 1
        groups[group]["parameters"] += tensor.numel()
        rows.append({
            "name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "numel": tensor.numel(), "mean": x.mean().item(),
            "std": x.std(unbiased=False).item(), "rms": x.square().mean().sqrt().item(),
            "min": x.min().item(), "max": x.max().item(),
            "norm_l2": x.norm().item(),
        })
    return {"checkpoint": str(path), "top_level_keys": list(obj),
            "tensor_count": len(rows), "parameter_count": sum(r["numel"] for r in rows),
            "module_summary": dict(groups), "tensors": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--output", type=Path, default=Path("reports/checkpoint-inspection.json"))
    args = ap.parse_args()
    result = inspect(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("checkpoint", "tensor_count", "parameter_count", "module_summary")}, indent=2))
    print(f"Full tensor inventory: {args.output}")


if __name__ == "__main__":
    main()
