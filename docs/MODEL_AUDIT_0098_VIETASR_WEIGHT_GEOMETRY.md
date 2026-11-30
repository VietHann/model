# Model audit 0098: VietASR/Gipformer parameter-space geometry

Date: 2026-11-30  
Status: descriptive checkpoint analysis; no averaging or interpolation candidate created

## Method

Compared the pinned VietASR Iteration 3 checkpoint from [audit 0096](MODEL_AUDIT_0096_VIETASR.md) with the local Gipformer parent. The analysis uses the 743 matched inference tensors, excluding the two Gipformer-only unused CTC projection tensors. For each module and encoder stack, it reports flattened parameter cosine similarity, relative L2 difference against the parent, and the VietASR-to-parent norm ratio. It loads checkpoints with `weights_only=True`. No audio, transcript, data cohort, forward pass, or model output was used.

## Results

The full matched parameter vectors have cosine similarity `0.5795`, relative L2 difference `0.8565`, and a VietASR/parent norm ratio of `0.8429`. The median cosine over individual tensors is much higher (`0.9596`), showing that a per-tensor median can mask large modules whose aggregate weights differ substantially.

| Module | Parameters | Aggregate cosine | Relative L2 delta | VietASR/parent norm |
|---|---:|---:|---:|---:|
| Encoder embedding | 611,953 | 0.9673 | 0.2607 | 1.0268 |
| Encoder | 63,382,150 | 0.9217 | 0.7025 | 1.5073 |
| Decoder | 1,028,096 | 0.8498 | 0.5645 | 1.0517 |
| Joiner | 1,551,312 | 0.4379 | 0.9350 | 0.1812 |
| Simple AM projection | 1,026,000 | 0.7171 | 0.8661 | 1.2311 |
| Simple LM projection | 1,026,000 | 0.5982 | 0.9540 | 0.0806 |

Encoder stack distances also vary: relative L2 deltas range from `0.3161` in stack 0 to `0.9041` in stack 5. The weights therefore differ across multiple parts of the network, with especially large norm changes in the joiner and simple LM projection.

## Interpretation boundary

Matching architecture and tokens do not mean the checkpoints are interchangeable in weight space. These measurements provide no accuracy or function-equivalence evidence, and parameter averaging/interpolation could disrupt their learned scales, particularly in the joiner. Treat VietASR as a separate checkpoint. Compare it with the project parent only on a newly authorized, source-independent, human-transcribed cohort under a preregistered protocol; do not average weights based on this report.

The analysis script is [`scripts/compare_checkpoint_geometry_0098.py`](../scripts/compare_checkpoint_geometry_0098.py), and its machine-readable output is [`reports/0098-vietasr-weight-geometry.json`](../reports/0098-vietasr-weight-geometry.json). Checkpoint hashes and revision are included in that report; model weights are not included in the repository.
