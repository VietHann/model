#!/usr/bin/env python3
"""Fetch and materialize the pinned OpenBibleTTS Vietnamese test split locally."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


REPO = "davidguzmanr/open-bible-resources"
REVISION = "7fbf0a1fea60bea76dc93a9f82156fdda2ddcac7"
EXPECTED_ROWS = 1523
EXPECTED_SPEAKER_CLUSTER_SIZES = [64, 1459]
TEST_FILES = {
    "Vietnamese/test-00000-of-00002.parquet": {
        "size": 510858806,
        "sha256": "85a489b7e433a5fac9e8bafe8ffbfc163c40e4d2f8b61bd3454d2ff508a3904a",
    },
    "Vietnamese/test-00001-of-00002.parquet": {
        "size": 514479593,
        "sha256": "76a6f18e11d426036dd6ee11cfa9fada9b8ce30ff5d942ec7efde4eef0ab92af",
    },
}


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--metadata-output", type=Path, required=True)
    a = p.parse_args()
    a.audio_dir.mkdir(parents=True, exist_ok=False)

    audio_inventory = hashlib.sha256()
    manifest_rows = []
    speaker_counts = Counter()
    audio_bytes_total = 0
    seen = 0
    source_hashes = {}

    for relative_name, expected in TEST_FILES.items():
        parquet_path = Path(hf_hub_download(
            repo_id=REPO,
            filename=relative_name,
            repo_type="dataset",
            revision=REVISION,
        ))
        if parquet_path.stat().st_size != expected["size"]:
            raise RuntimeError(f"source shard size mismatch: {relative_name}")
        if sha_file(parquet_path) != expected["sha256"]:
            raise RuntimeError(f"source shard SHA-256 mismatch: {relative_name}")
        source_hashes[relative_name] = expected["sha256"]

        parquet = pq.ParquetFile(parquet_path)
        schema_names = parquet.schema_arrow.names
        if not {"audio", "text", "speaker_id"}.issubset(schema_names):
            raise RuntimeError(f"required columns missing from {relative_name}: {schema_names}")
        for batch in parquet.iter_batches(batch_size=32, columns=["audio", "text", "speaker_id"]):
            audio_column = batch.column(batch.schema.get_field_index("audio"))
            text_column = batch.column(batch.schema.get_field_index("text"))
            speaker_column = batch.column(batch.schema.get_field_index("speaker_id"))
            audio_data_column = audio_column.field("bytes")
            audio_path_column = audio_column.field("path")
            for idx in range(batch.num_rows):
                audio_bytes = audio_data_column[idx].as_py()
                source_audio_path = audio_path_column[idx].as_py()
                reference = text_column[idx].as_py()
                speaker_id = speaker_column[idx].as_py()
                if not isinstance(audio_bytes, bytes) or not audio_bytes:
                    raise RuntimeError(f"missing embedded audio at test row {seen}")
                if not isinstance(reference, str) or not reference.strip():
                    raise RuntimeError(f"empty reference at test row {seen}")
                if not isinstance(speaker_id, str) or not speaker_id:
                    raise RuntimeError(f"missing speaker label at test row {seen}")

                suffix = Path(source_audio_path or "audio.wav").suffix.lower()
                if suffix not in {".wav", ".mp3", ".flac", ".ogg"}:
                    raise RuntimeError(f"unexpected audio type at test row {seen}")
                filename = f"clip_{seen:05d}{suffix}"
                target = a.audio_dir / filename
                target.write_bytes(audio_bytes)
                audio_hash = hashlib.sha256(audio_bytes).hexdigest()
                audio_inventory.update(filename.encode("utf-8"))
                audio_inventory.update(bytes.fromhex(audio_hash))
                audio_bytes_total += len(audio_bytes)
                speaker_counts[speaker_id] += 1
                manifest_rows.append({
                    "audio": str(target.resolve()),
                    "filename": filename,
                    "reference": reference,
                    "dataset": "OpenBibleTTS / Open Bible resources - Vietnamese",
                    "source_split": "complete official test split; held-out verses, speakers overlap train",
                    "license": "CC-BY-SA-4.0",
                })
                seen += 1

    if seen != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} test rows, found {seen}")
    if sorted(speaker_counts.values()) != EXPECTED_SPEAKER_CLUSTER_SIZES:
        raise RuntimeError(f"speaker cluster size mismatch: {sorted(speaker_counts.values())}")

    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    with a.manifest.open("x", encoding="utf-8") as out:
        for row in manifest_rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "dataset": "OpenBibleTTS / Open Bible resources - Vietnamese",
        "repository": REPO,
        "revision": REVISION,
        "test_rows": seen,
        "source_shards_sha256": source_hashes,
        "speaker_label_count": len(speaker_counts),
        "speaker_cluster_sizes_sorted": sorted(speaker_counts.values()),
        "audio_bytes_extracted": audio_bytes_total,
        "audio_inventory_sha256_in_test_order_filename_plus_audio_sha256": audio_inventory.hexdigest(),
        "local_manifest_sha256": sha_file(a.manifest),
        "note": "Audio and transcript content are materialized locally only; this metadata omits speaker IDs and per-item text.",
    }
    a.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    a.metadata_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
