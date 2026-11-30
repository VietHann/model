# Model audit 0096: VietASR Iteration 3 checkpoint

Date: 2026-11-30  
Status: strong structural reference candidate; synthetic runtime smoke passed; no corpus evaluation performed

## Source and training context

The [VietASR paper](https://arxiv.org/abs/2505.21527) describes ASR-biased self-supervised pretraining for Zipformer, with 70,000+ hours of unlabeled YouTube audio and a 50-hour manually transcribed YouTube fine-tuning set. It reports 68M parameters and gives FLEURS, Common Voice 17, and GigaSpeech 2 results. The authors' [Apache-2.0 GitHub repository](https://github.com/zzasdf/VietASR) links an Iteration 3 checkpoint, and the [Hugging Face model card](https://huggingface.co/zzasdf/viet_iter3_pseudo_label) tags that model `apache-2.0`.

There is a paper-to-release configuration discrepancy to resolve before treating the paper's scores as a description of the downloaded artifact: the paper's fine-tuning section says 500 BPE classes, whereas the published checkpoint has a 2,000-token vocabulary. The model release does not include a substantive model card with a benchmark protocol. The checkpoint's release license does not itself document the rights/provenance of the YouTube training audio.

## Local structural comparison

Checkpoint revision `e827965a37aab92a4455566fac49c0e80a23afef` was downloaded from the linked model repository and compared with the project's pinned Gipformer parent checkpoint. The released VietASR checkpoint has 68,625,511 parameters across 743 tensors. All 743 tensor names and shapes match the local RNN-T inference model; the local training checkpoint has two additional CTC projection tensors (`ctc_output.1.weight` and `ctc_output.1.bias`) that are not used by its inference graph. The token files are byte-identical (SHA-256 `f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15`). The VietASR checkpoint SHA-256 is `b81cf36432463fed2b3615dfec955fa54f64eed45981729c35d8ccde98ddeef2`.

This establishes strong structural compatibility and identical token IDs. The check is reproducible with [`scripts/compare_checkpoint_structure_0096.py`](../scripts/compare_checkpoint_structure_0096.py); its aggregate output is [`reports/0096-vietasr-structural-comparison.json`](../reports/0096-vietasr-structural-comparison.json). The downloaded weights are not included in this repository.

## Synthetic runtime smoke

The inference wrapper was updated to accept either both unused auxiliary CTC tensors or neither; a partial pair still fails, and model weights continue to load with `strict=True`. Using the same wrapper and CPU greedy decoder, both the VietASR checkpoint (no CTC pair) and Gipformer parent checkpoint (both CTC tensors present and excluded) loaded strictly and decoded a locally generated one-second synthetic signal. The smoke signal is a 220 Hz sine plus seeded Gaussian noise at 16 kHz. Its file hash and runtime versions are recorded in [`reports/0096-vietasr-runtime-smoke.json`](../reports/0096-vietasr-runtime-smoke.json); the output transcript is intentionally not retained because it has no linguistic meaning. This verifies loading and execution only; it says nothing about recognition accuracy or speed on real speech.

## Evaluation boundary

Do not compare the paper's reported FLEURS score directly with this project's score: the paper's scoring details and the checkpoint's 500-vs-2,000-token discrepancy need clarification. Also do not rerun the FLEURS official test for this comparison; this project has already spent that split, and the paper itself reports FLEURS evaluation. The 70,000-hour YouTube pretraining and 50-hour YouTube fine-tuning also make YouTube-derived evaluation sources a poor choice until source overlap is ruled out.

The next useful step is a preregistered comparison on a newly authorized, source-independent, human-transcribed cohort. No corpus audio, transcript, or evaluation set was accessed for this audit; the only decoded waveform was generated locally for the runtime smoke.

## Reproduction

```bash
python scripts/compare_checkpoint_structure_0096.py \
  --parent-checkpoint /path/to/gipformer1.5-68M-rnnt/model.pt \
  --reference-checkpoint /path/to/vietasr/epoch-12-avg-8.pt \
  --parent-tokens /path/to/gipformer1.5-68M-rnnt/tokens.txt \
  --reference-tokens /path/to/vietasr/tokens.txt \
  --reference-revision e827965a37aab92a4455566fac49c0e80a23afef \
  --output reports/0096-vietasr-structural-comparison.json
```

To reproduce the synthetic smoke signal, run [`scripts/make_synthetic_smoke_audio_0096.py`](../scripts/make_synthetic_smoke_audio_0096.py), then use the existing `vendor/gipformer/infer_pytorch.py` with `--device cpu --decoding-method greedy_search` and `--model-dir` pointing to either checkpoint directory. Both checkpoints must be stored locally as `model.pt`, `tokens.txt`, and `bpe.model`.
