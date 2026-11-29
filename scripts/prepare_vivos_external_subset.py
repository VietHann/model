#!/usr/bin/env python3
"""Extract a deterministic speaker-stratified sample from a VIVOS train shard."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("shard", type=Path)
    p.add_argument("--output-audio", type=Path, default=Path("datasets/vivos_vi/train/audio"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/vivos-vi-external-regression.jsonl"))
    p.add_argument("--per-speaker", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    a = p.parse_args()
    pf = pq.ParquetFile(a.shard)
    if "train-" not in a.shard.name:
        raise ValueError("refuse to read a non-training shard")
    metadata = pf.read(columns=["speaker_id", "path", "sentence"]).to_pylist()
    by_speaker = {}
    for i, row in enumerate(metadata):
        by_speaker.setdefault(row["speaker_id"], []).append(i)
    rng = random.Random(a.seed)
    selected = set()
    for speaker in sorted(by_speaker):
        ids = by_speaker[speaker]
        selected.update(rng.sample(ids, min(a.per_speaker, len(ids))))
    extracted = {}
    row_base = 0
    for rg in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg, columns=["audio"])
        blobs = table.column("audio").to_pylist()
        for j, audio_obj in enumerate(blobs):
            idx = row_base + j
            if idx in selected:
                if not audio_obj or not audio_obj.get("bytes"):
                    raise ValueError(f"missing embedded audio bytes at row {idx}")
                extracted[idx] = audio_obj["bytes"]
        row_base += len(blobs)
    if set(extracted) != selected:
        raise RuntimeError(f"extracted {len(extracted)}/{len(selected)} selected audio rows")

    a.output_audio.mkdir(parents=True, exist_ok=True)
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_audio = set()
    for idx in sorted(selected):
        item = metadata[idx]
        filename = Path(item["path"]).name
        blob = extracted[idx]
        digest = sha256_bytes(blob)
        if digest in seen_audio:
            raise RuntimeError(f"duplicate audio content detected: {filename}")
        seen_audio.add(digest)
        dest = a.output_audio / filename
        dest.write_bytes(blob)
        rows.append({
            "audio": str(dest.resolve()),
            "filename": filename,
            "speaker_id": item["speaker_id"],
            "reference": item["sentence"],
            "dataset": "VIVOS v1.0",
            "source_dataset": "duymanh1606/vietnamese_asr (HF mirror of AILAB/HCMUS VIVOS)",
            "source_split": "train",
            "evaluation_role": "external regression subset; no VIVOS test split accessed",
            "license": "CC-BY-NC-SA-4.0; academic/non-commercial use only",
            "selection_seed": a.seed,
            "audio_sha256": digest,
        })
    with a.manifest.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "manifest": str(a.manifest), "examples": len(rows),
        "speakers": len({x['speaker_id'] for x in rows}),
        "rows_in_training_shard": len(metadata),
        "speakers_in_training_shard": len(by_speaker),
        "audio_bytes_extracted": sum(len(extracted[i]) for i in selected),
        "speaker_counts": {s: sum(x['speaker_id'] == s for x in rows) for s in sorted(by_speaker)},
        "test_shard_read": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
