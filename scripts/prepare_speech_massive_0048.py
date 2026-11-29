#!/usr/bin/env python3
"""Materialize the preregistered validated Speech-MASSIVE vi-VN cohort locally."""
import argparse
import hashlib
import json
import wave
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

REVISION = "ff792febc16187a21e5bca38fb02a55daf91dc05"
LICENSE = "CC-BY-NC-SA-4.0"
EXPECTED = {
    "validation-00000-of-00002.parquet": (
        "bcd5f497b49baf9dd5672e082c4e8d431dae410c19009615bbeeced616eeaf20",
        343773691,
    ),
    "validation-00001-of-00002.parquet": (
        "0392e589f7de814ce71755743ac8413d3d7aea5a9f6b605f884c4d344702586b",
        333895823,
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-dir", type=Path, required=True,
                   help="Directory containing the two pinned vi-VN validation Parquet files")
    p.add_argument("--output-dir", type=Path, required=True,
                   help="Local-only output directory; must not already exist")
    a = p.parse_args()
    if a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True)
    audio_dir = a.output_dir / "audio"
    audio_dir.mkdir()
    manifest_path = a.output_dir / "manifest.jsonl"

    file_rows = {}
    for name, (expected_hash, expected_size) in EXPECTED.items():
        source = a.source_dir / name
        if source.stat().st_size != expected_size or sha256(source) != expected_hash:
            raise RuntimeError(f"Pinned source integrity failure: {name}")
        file_rows[name] = pq.ParquetFile(source).metadata.num_rows

    manifest_hash = hashlib.sha256()
    selected = 0
    speakers = Counter()
    source_records = []
    total_audio_seconds = 0.0
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for name in EXPECTED:
            source = a.source_dir / name
            parquet = pq.ParquetFile(source)
            source_records.append({"file": name, "sha256": EXPECTED[name][0],
                                   "bytes": EXPECTED[name][1], "rows": file_rows[name]})
            for batch in parquet.iter_batches(
                columns=["id", "utt", "audio", "is_validated", "speaker_id"],
                batch_size=32,
            ):
                for row_index, row in enumerate(batch.to_pylist()):
                    if row["is_validated"] is not True:
                        continue
                    audio = row["audio"] or {}
                    data = audio.get("bytes")
                    speaker = row.get("speaker_id")
                    reference = row.get("utt")
                    if not data or not speaker or not reference:
                        raise RuntimeError("Validated row is missing audio, speaker ID, or reference")

                    clip_name = f"clip_{selected:05d}.wav"
                    clip_path = audio_dir / clip_name
                    clip_path.write_bytes(data)
                    with wave.open(str(clip_path), "rb") as wav:
                        channels = wav.getnchannels()
                        rate = wav.getframerate()
                        frames = wav.getnframes()
                        if channels < 1 or rate < 1 or frames < 1:
                            raise RuntimeError(f"Invalid WAV header in {clip_name}")
                        duration = frames / rate
                    total_audio_seconds += duration
                    speakers[str(speaker)] += 1
                    record = {
                        "dataset": "FBK-MT/Speech-MASSIVE",
                        "revision": REVISION,
                        "source_split": "validation",
                        "license": LICENSE,
                        "source_id": row["id"],
                        "source_shard": name,
                        "audio": str(clip_path.resolve()),
                        "audio_sha256": sha256(clip_path),
                        "audio_seconds": duration,
                        "audio_sample_rate": rate,
                        "audio_channels": channels,
                        "speaker_id": str(speaker),
                        "reference": reference,
                    }
                    encoded = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                    manifest.write(encoded.decode("utf-8"))
                    manifest_hash.update(encoded)
                    selected += 1

    if selected != 1978 or len(speakers) != 28:
        raise RuntimeError(f"Selection mismatch: {selected} rows, {len(speakers)} speakers")
    summary = {
        "dataset": "FBK-MT/Speech-MASSIVE",
        "revision": REVISION,
        "license": LICENSE,
        "selection": "all rows where is_validated is true",
        "source_files": source_records,
        "total_rows": sum(file_rows.values()),
        "selected_rows": selected,
        "selected_speaker_clusters": len(speakers),
        "audio_seconds": total_audio_seconds,
        "manifest_sha256": manifest_hash.hexdigest(),
        "per_item_data_local_only": True,
    }
    (a.output_dir / "selection-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
