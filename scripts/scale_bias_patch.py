#!/usr/bin/env python3
"""Create a deterministic scaled copy of an additive joiner bias patch."""
import argparse
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("scale", type=float)
p.add_argument("output", type=Path)
a = p.parse_args()
if not 0.0 < a.scale <= 1.0:
    raise ValueError("scale must be in (0, 1]")
patch = torch.load(a.source, map_location="cpu", weights_only=True)
if not torch.is_tensor(patch) or not torch.isfinite(patch).all():
    raise ValueError("source patch must be a finite tensor")
scaled = patch * a.scale
a.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(scaled, a.output)
print({"source": str(a.source), "scale": a.scale, "output": str(a.output),
       "shape": list(scaled.shape), "l2": float(scaled.float().norm()),
       "max_abs": float(scaled.float().abs().max())})
