# Reproducing experiment 0065

The repository intentionally excludes the licensed audio, transcript-bearing manifests, raw predictions, and per-item scores. Reproduction requires obtaining each source through its documented lawful route and locally rebuilding the exact manifest. Compare its SHA-256 with the value in `experiments/0065-preregistration-frozen-0064-external.json` before decoding. The old local paths and row identifiers are not part of this release.

Use the parent checkpoint hash and patch hash from the preregistration. The parent is scored without a patch; candidate 0064 is scored with `artifacts/candidates/0064-joiner-output-bias.pt`. The shared decoder wrapper takes any transcript-bearing JSONL manifest with `audio`, `reference`, and `speaker_id` fields:

```bash
python scripts/evaluate_pytorch_fleurs.py \
  --manifest /local/path/to/frozen-manifest.jsonl \
  --model-dir /local/path/to/gipformer1.5-68M-rnnt \
  --output /tmp/0065-parent.json

python scripts/evaluate_pytorch_fleurs.py \
  --manifest /local/path/to/frozen-manifest.jsonl \
  --model-dir /local/path/to/gipformer1.5-68M-rnnt \
  --joiner-bias-patch artifacts/candidates/0064-joiner-output-bias.pt \
  --output /tmp/0065-candidate0064.json
```

Run the paired analysis that matches the registered dataset protocol:

```bash
python scripts/paired_bootstrap.py /tmp/0065-parent.json /tmp/0065-candidate0064.json \
  --samples 20000 --seed 20261129 --normalization digit-preserving \
  --output /tmp/0065-paired.json

python scripts/analyze_vietmed_pair.py /tmp/0065-parent.json /tmp/0065-candidate0064.json \
  --samples 20000 --seed 20261129 --output /tmp/0065-vietmed.json

python scripts/analyze_dnu_v11_pair.py /tmp/0065-parent.json /tmp/0065-candidate0064.json \
  --samples 20000 --seed 20261129 --output /tmp/0065-dnu.json

python scripts/analyze_vimd_0039.py /tmp/0065-parent.json /tmp/0065-candidate0064.json \
  --samples 20000 --seed 20261129 --output /tmp/0065-vimd.json
```

Use `paired_bootstrap.py` for VIVOS. Use `analyze_vietmed_pair.py` for VietMed, `analyze_dnu_v11_pair.py` for DNU's official `normalize_text_v11`, and `analyze_vimd_0039.py` for ViMD's region-stratified uncertainty. Do not pool the datasets. These exact evaluation cohorts have been used once for 0064 and must not be used for tuning or another candidate-selection step. The aggregate report records the results; its source and inference hashes let reviewers check provenance without publishing the protected row-level material.
