# Reproducing experiment 0075

Experiment 0075 is a frozen comparison of candidate 0064 with its parent on the complete FLEURS Vietnamese official test split. The [official dataset card](https://huggingface.co/datasets/google/fleurs) lists CC BY 4.0. This exact split was already evaluated for candidate 0008 in experiment 0040, and the 0064 research program developed after those earlier FLEURS results were known. Treat 0075 as a reused-corpus diagnostic; do not tune or select a model from it.

Install `requirements-evaluation.txt` in the research environment. The inference environment also needs the matching PyTorch, k2, and kaldifeat dependencies used by this project. From the repository root, download and verify the pinned assets, then prepare the local manifest and audio:

```bash
python scripts/download_fleurs_0075_assets.py --output-dir /tmp/fleurs-0075/assets

python scripts/prepare_fleurs_test_0040.py \
  --tsv /tmp/fleurs-0075/assets/test.tsv \
  --archive /tmp/fleurs-0075/assets/test.tar.gz \
  --audio-dir /tmp/fleurs-0075/audio \
  --manifest /tmp/fleurs-0075/manifest.jsonl
```

The preparation script checks the exact upstream hashes, all 857 unique audio members, and the 347 speaker IDs. Do not commit the assets, extracted audio, manifest, or run JSON files.

Materialize candidate 0064 from the locally obtained MIT-licensed parent checkpoint:

```bash
python scripts/materialize_bias_candidate.py \
  --model-dir gipformer1.5-68M-rnnt \
  --patch artifacts/candidates/0064-joiner-output-bias.pt \
  --output-dir /tmp/0064-larger-data-joiner-output-bias
```

Run the parent and candidate with the same PyTorch FP32 greedy settings. The evaluator writes a local inference log under `reports/`; `.gitignore` excludes that per-item log.

```bash
python scripts/evaluate_pytorch_fleurs.py \
  --manifest /tmp/fleurs-0075/manifest.jsonl \
  --model-dir gipformer1.5-68M-rnnt \
  --output /tmp/fleurs-0075/parent-run.json

python scripts/evaluate_pytorch_fleurs.py \
  --manifest /tmp/fleurs-0075/manifest.jsonl \
  --model-dir /tmp/0064-larger-data-joiner-output-bias \
  --output /tmp/fleurs-0075/candidate-0064-run.json
```

Compute the paired speaker-cluster bootstrap and aggregate-only report:

```bash
python scripts/paired_bootstrap.py \
  /tmp/fleurs-0075/parent-run.json \
  /tmp/fleurs-0075/candidate-0064-run.json \
  --samples 20000 --seed 20261129 --normalization digit-preserving \
  --output /tmp/fleurs-0075/bootstrap.json

python scripts/analyze_fleurs_0075.py \
  /tmp/fleurs-0075/parent-run.json \
  /tmp/fleurs-0075/candidate-0064-run.json \
  /tmp/fleurs-0075/bootstrap.json \
  --execution-note /path/to/execution-provenance.json \
  --tsv /tmp/fleurs-0075/assets/test.tsv \
  --archive /tmp/fleurs-0075/assets/test.tar.gz \
  --manifest /tmp/fleurs-0075/manifest.jsonl \
  --audio-dir /tmp/fleurs-0075/audio \
  --output reports/fleurs-0075-aggregate.json
```

The execution-provenance file must identify the actual evaluator and inference source hashes used for those two runs. The published result's hashes are in `experiments/0075-amendment-02-execution-provenance.json`; use a new provenance record if the run uses different source files. Keep transcript-bearing files and per-item hypotheses local; publish aggregate values only.
