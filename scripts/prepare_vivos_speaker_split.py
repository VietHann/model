#!/usr/bin/env python3
"""Extract a speaker-disjoint train/validation split from the local VIVOS train shard.

Only the named training Parquet shard is read. No official test files are opened.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("shard", type=Path, default=Path("datasets/vivos_vi/raw/data/train-00000-of-00003.parquet"), nargs="?")
    p.add_argument("--audio-dir", type=Path, default=Path("datasets/vivos_vi/speaker-split/audio"))
    p.add_argument("--train-manifest", type=Path, default=Path("datasets/manifests/vivos-train-speakers-01-12.jsonl"))
    p.add_argument("--validation-manifest", type=Path, default=Path("datasets/manifests/vivos-validation-speakers-13-15.jsonl"))
    p.add_argument("--validation-speakers", default="VIVOSSPK13,VIVOSSPK14,VIVOSSPK15")
    a = p.parse_args()
    if "train-" not in a.shard.name:
        raise ValueError("refusing to read a non-training shard")
    pf = pq.ParquetFile(a.shard)
    metadata = pf.read(columns=["speaker_id", "path", "sentence"]).to_pylist()
    speakers = {row["speaker_id"] for row in metadata}
    validation_speakers = set(a.validation_speakers.split(","))
    if not validation_speakers or not validation_speakers < speakers:
        raise ValueError(f"validation speaker set must be a nonempty proper subset: {validation_speakers}; available={speakers}")

    train_manifest, val_manifest = [], []
    a.audio_dir.mkdir(parents=True, exist_ok=True)
    row_base = 0
    for rg in range(pf.metadata.num_row_groups):
        audio_rows = pf.read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
        for offset, audio_obj in enumerate(audio_rows):
            idx = row_base + offset
            row = metadata[idx]
            blob = audio_obj.get("bytes") if audio_obj else None
            if not blob:
                raise RuntimeError(f"missing audio bytes at row {idx}")
            filename = Path(row["path"]).name
            target = a.audio_dir / filename
            sh = digest(blob)
            if target.exists():
                if digest(target.read_bytes()) != sh:
                    raise RuntimeError(f"existing audio differs from source: {target}")
            else:
                target.write_bytes(blob)
            item = {
                "audio": str(target.resolve()),
                "filename": filename,
                "speaker_id": row["speaker_id"],
                "reference": row["sentence"],
                "dataset": "VIVOS v1.0",
                "source_dataset": "AILAB/HCMUS VIVOS via duymanh1606/vietnamese_asr HF mirror",
                "source_split": "train",
                "partition": "speaker_holdout_validation" if row["speaker_id"] in validation_speakers else "speaker_disjoint_training",
                "license": "CC-BY-NC-SA-4.0; academic/non-commercial use only",
                "source_row": idx,
                "audio_sha256": sh,
            }
            (val_manifest if row["speaker_id"] in validation_speakers else train_manifest).append(item)
        row_base += len(audio_rows)

    for path, rows in ((a.train_manifest, train_manifest), (a.validation_manifest, val_manifest)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print(json.dumps({
        "source_shard": str(a.shard), "source_rows": len(metadata),
        "training_rows": len(train_manifest), "training_speakers": sorted({x["speaker_id"] for x in train_manifest}),
        "validation_rows": len(val_manifest), "validation_speakers": sorted(validation_speakers),
        "speaker_overlap": sorted({x["speaker_id"] for x in train_manifest} & {x["speaker_id"] for x in val_manifest}),
        "audio_bytes_extracted_or_verified": sum((a.audio_dir / x["filename"]).stat().st_size for x in train_manifest + val_manifest),
        "test_shard_accessed": False,
        "train_manifest": str(a.train_manifest), "validation_manifest": str(a.validation_manifest),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
