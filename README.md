# Vietnamese Gipformer 1.5 research release

This repository records a reproducible research program around the MIT-licensed Gipformer 1.5 68M Vietnamese RNN-T checkpoint. It includes a provisional experimental checkpoint, its small weight patch, experiment plans, code, documentation, and aggregate results.

## Current conclusion

Candidate `0008-gradient-joiner-bias-lr002` edits only `joiner.output_linear.bias` (2,000 parameters) and is a **provisional CER-focused Pareto candidate**, not a generally better model. FLEURS cohorts show small favorable CER point estimates; the fresh 0038 WER and CER intervals both include zero. Official VIVOS, DNU-ViSpeech, VietMed, and multi-dialect ViMD evaluations show tradeoffs. Experiment 0037 is agreement with pseudo-labels only, not human-reference accuracy. Experiment 0039 found slightly worse equal-region macro WER/CER point estimates, with both intervals including zero. The complete official FLEURS test (0040) showed a CER gain of 0.124 pp (95% speaker-cluster CI [−0.190, −0.058] pp) with a small uncertain WER increase of 0.050 pp (CI [−0.053, +0.162] pp); this is a same-source tradeoff and the split is spent. Experiment 0042 compared frozen 0008 with its parent on the full FOSD v4 release: CER improved by 0.106 pp and WER by 0.035 pp, but this mixed-source release has no speaker IDs or held-out test split, so these are descriptive full-corpus point estimates only. Experiment 0044 on OpenBibleTTS had a 0.031 pp CER improvement and 0.106 pp WER increase, with only two speaker labels that also occur in train. Neither diagnostic establishes broad generalization or changes the candidate's provisional status. See [`docs/FINDINGS.md`](docs/FINDINGS.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md) before using the candidate.

## Contents

- `models/candidates/0008-gradient-joiner-bias-lr002/`: full PyTorch checkpoint, tokenizer, config, and candidate metadata.
- `patches/`: compact candidate patch and research variants.
- `experiments/`: preregistrations and aggregate experiment records. These do not include source audio, transcripts, or per-utterance hypotheses.
- `reports/`: selected aggregate-only diagnostics and paired analysis.
- `scripts/`: research and evaluation code.
- `vendor/gipformer/`: upstream PyTorch inference entry point and upstream project README.
- `docs/`: baseline, data provenance, findings, roadmap, and methods.

## Reproduce the candidate checkpoint

The parent checkpoint is available from the upstream Hugging Face model repository under MIT terms. Download it to `gipformer1.5-68M-rnnt/model.pt`, then run:

```bash
python scripts/materialize_bias_candidate.py \
  --model-dir gipformer1.5-68M-rnnt \
  --patch patches/joiner-bias-gradient-fit59-lr02.pt \
  --output-dir /tmp/0008-gradient-joiner-bias-lr002
```

The script verifies expected parent and candidate hashes. The released candidate checkpoint is included directly. See `models/candidates/0008-gradient-joiner-bias-lr002/candidate.json` for hashes and summary metrics.

## Data and usage notes

No third-party audio, transcripts, or per-item outputs are included. FLEURS, VIVOS, DNU-ViSpeech, VietMed, and VietSuperSpeech retain their own terms and limitations; read [`docs/DATASETS.md`](docs/DATASETS.md). VietSuperSpeech comparison is against model-generated pseudo-labels, with non-commercial and provenance caveats. Dataset access and use must follow each source's terms.

## License

Model and project license: MIT, see [`LICENSE`](LICENSE). The vendored inference entry point comes from [ggroup-ai-lab/gipformer](https://github.com/ggroup-ai-lab/gipformer); see [`vendor/gipformer/UPSTREAM-README.md`](vendor/gipformer/UPSTREAM-README.md). Dataset terms remain separate.
