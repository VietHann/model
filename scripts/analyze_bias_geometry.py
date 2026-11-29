#!/usr/bin/env python3
"""Describe effective, softmax-relevant geometry of a joiner bias patch."""
import hashlib
import json
from pathlib import Path

import torch

PATCH = Path('patches/joiner-bias-gradient-fit59-lr02.pt')
TOKENS = Path('gipformer1.5-68M-rnnt/tokens.txt')
OUT = Path('reports/0008-centered-bias-geometry.json')

x = torch.load(PATCH, map_location='cpu', weights_only=True).float()
tokens = [line.split()[0] for line in TOKENS.read_text().splitlines()]
assert x.ndim == 1 and len(x) == len(tokens) == 2000
mean_all = x.mean()
mean_nonblank = x[1:].mean()
centered = x - mean_all
nonblank_residual = x[1:] - mean_nonblank
norm2 = centered.square().sum()

out = {
    'analysis': 'read-only parameter geometry; no inference or test outputs used',
    'patch': str(PATCH),
    'patch_sha256': hashlib.sha256(PATCH.read_bytes()).hexdigest(),
    'vocabulary_size': len(tokens),
    'blank_id': 0,
    'blank_token': tokens[0],
    'raw_patch_mean': mean_all.item(),
    'raw_patch_l2': x.norm().item(),
    'softmax_invariant_common_mode_l2': (mean_all.abs() * len(x) ** 0.5).item(),
    'centered_patch_l2': centered.norm().item(),
    'centered_patch_std': centered.std(unbiased=False).item(),
    'blank_delta_raw': x[0].item(),
    'blank_delta_relative_to_nonblank_mean': (x[0] - mean_nonblank).item(),
    'blank_component_share_of_centered_l2_squared': (centered[0].square() / norm2).item(),
    'nonblank_residual_l2': nonblank_residual.norm().item(),
    'nonblank_residual_std': nonblank_residual.std(unbiased=False).item(),
    'nonblank_residual_min': nonblank_residual.min().item(),
    'nonblank_residual_max': nonblank_residual.max().item(),
    'nonblank_residual_positive_count': int((nonblank_residual > 0).sum()),
    'nonblank_residual_negative_count': int((nonblank_residual < 0).sum()),
    'top_centered_positive': [
        {'id': i, 'piece': tokens[i], 'delta_centered': centered[i].item()}
        for i in torch.topk(centered, 12).indices.tolist()
    ],
    'top_centered_negative': [
        {'id': i, 'piece': tokens[i], 'delta_centered': centered[i].item()}
        for i in torch.topk(-centered, 12).indices.tolist()
    ],
    'interpretation': (
        'A uniform shift of all output biases is softmax-invariant. After removing it, '
        'the patch contains both a blank-vs-nonblank offset and broad token-specific residuals. '
        'This parameter summary does not establish which component causes transcript changes.'
    ),
}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({k: v for k, v in out.items() if not k.startswith('top_')}, indent=2))
print('Saved', OUT)
