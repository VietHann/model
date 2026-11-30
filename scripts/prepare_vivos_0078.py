#!/usr/bin/env python3
"""Materialize the preregistered VIVOS speaker-disjoint 0078 cohort locally."""
import argparse
import hashlib
import json
import tempfile
import urllib.request
import wave
from pathlib import Path

import pyarrow.parquet as pq


REVISION = "851c7ed399625a22da0ddf4037c76fed830c30fe"
DATASET = "duymanh1606/vietnamese_asr"
SPEAKERS = [
    "VIVOSSPK23", "VIVOSSPK26", "VIVOSSPK27", "VIVOSSPK30", "VIVOSSPK32",
    "VIVOSSPK33", "VIVOSSPK34", "VIVOSSPK35", "VIVOSSPK38", "VIVOSSPK39",
    "VIVOSSPK45",
]
SHARDS = {
    "train-00001-of-00003.parquet": {
        "bytes": 616772234,
        "sha256": "f38a20005797e566b2a21730be4e0de8be7cce0417d9830bb04a8a00ccc3a891",
    },
    "train-00002-of-00003.parquet": {
        "bytes": 656491530,
        "sha256": "77c7dd6dabaaf7e07700feafe6c14971ab925dd6026968d71af7b291d85c05ac",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_verified(filename: str, destination: Path) -> None:
    url = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
        f"data/{filename}"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "model-research-0078/1"})
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as out:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)
            digest.update(block)
            size += len(block)
    expected = SHARDS[filename]
    if size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"pinned source mismatch for {filename}: bytes={size}, sha256={digest.hexdigest()}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root", type=Path,
        default=Path("/kaggle/working/code/research"),
    )
    parser.add_argument(
        "--audio-dir", type=Path,
        default=Path("/kaggle/working/code/research/datasets/vivos_vi/0078-audio"),
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("/kaggle/working/code/research/datasets/manifests/vivos-0078-fresh-speakers.jsonl"),
    )
    args = parser.parse_args()
    workspace = args.workspace_root.resolve()

    used_speakers = set()
    manifest_dir = workspace / "datasets/manifests"
    for prior_manifest in manifest_dir.glob("*vivos*.jsonl"):
        for line in prior_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            speaker = str(row.get("speaker_id", ""))
            if speaker.startswith("VIVOSSPK"):
                used_speakers.add(speaker)
    overlap = sorted(set(SPEAKERS) & used_speakers)
    if overlap:
        raise RuntimeError(f"fixed speakers overlap prior VIVOS manifests: {overlap}")

    args.audio_dir = args.audio_dir.resolve()
    args.manifest = args.manifest.resolve()
    if args.audio_dir.exists() or args.manifest.exists():
        raise FileExistsError("refusing to overwrite prior local 0078 output")

    with tempfile.TemporaryDirectory(prefix="vivos-0078-") as temp_dir:
        temp = Path(temp_dir)
        tables = {}
        candidates = []
        for filename in SHARDS:
            parquet_path = temp / filename
            download_verified(filename, parquet_path)
            parquet = pq.ParquetFile(parquet_path)
            # Use Arrow's top-level names: Parquet's flattened schema.names
            # exposes the nested audio.bytes leaf as if it were top-level.
            columns = set(parquet.schema_arrow.names)
            required = {"speaker_id", "path", "sentence", "audio"}
            if not required <= columns:
                raise RuntimeError(f"unexpected VIVOS schema in {filename}: {sorted(columns)}")
            metadata = parquet.read(columns=["speaker_id", "path", "sentence"]).to_pylist()
            tables[filename] = (parquet, metadata)
            for row_index, row in enumerate(metadata):
                if row["speaker_id"] in SPEAKERS:
                    candidates.append((row["speaker_id"], filename, row_index, row))

        found = {row[0] for row in candidates}
        missing = sorted(set(SPEAKERS) - found)
        if missing:
            raise RuntimeError(f"fixed speakers missing from pinned train shards: {missing}")
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        if len({Path(row[3]["path"]).name for row in candidates}) != len(candidates):
            raise RuntimeError("duplicate source filenames in fixed-speaker cohort")

        selected_indices = {}
        for _, filename, row_index, _ in candidates:
            selected_indices.setdefault(filename, set()).add(row_index)
        audio_blobs = {}
        for filename, (parquet, _) in tables.items():
            selected = selected_indices.get(filename, set())
            row_base = 0
            for row_group in range(parquet.metadata.num_row_groups):
                row_count = parquet.metadata.row_group(row_group).num_rows
                local_rows = [
                    index for index in range(row_base, row_base + row_count)
                    if index in selected
                ]
                if local_rows:
                    audio_rows = parquet.read_row_group(row_group, columns=["audio"])
                    values = audio_rows.column("audio").to_pylist()
                    for index in local_rows:
                        payload = values[index - row_base]
                        if isinstance(payload, dict):
                            payload = payload.get("bytes")
                        if not payload:
                            raise RuntimeError(f"missing audio payload at {filename} row {index}")
                        audio_blobs[(filename, index)] = payload
                row_base += row_count

        if len(audio_blobs) != len(candidates):
            raise RuntimeError(f"audio payload coverage {len(audio_blobs)}/{len(candidates)}")
        args.audio_dir.mkdir(parents=True)
        entries = []
        for speaker, filename, row_index, row in candidates:
            audio_bytes = audio_blobs[(filename, row_index)]
            audio_path = args.audio_dir / Path(row["path"]).name
            audio_path.write_bytes(audio_bytes)
            with wave.open(str(audio_path), "rb") as wav:
                if wav.getframerate() != 16000 or wav.getnchannels() != 1:
                    raise RuntimeError(f"unexpected audio format at {audio_path.name}")
            entries.append({
                "audio": str(audio_path),
                "filename": audio_path.name,
                "speaker_id": speaker,
                "reference": row["sentence"],
                "dataset": "VIVOS v1.0",
                "source_dataset": f"{DATASET} (HF mirror of AILAB/HCMUS VIVOS)",
                "source_split": "train",
                "evaluation_role": "fresh-speaker frozen-candidate diagnostic; all rows for preregistered speakers",
                "license": "CC-BY-NC-SA-4.0; academic/non-commercial use only",
                "source_revision": REVISION,
                "source_shard": filename,
                "source_row": row_index,
                "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
            })

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries),
        encoding="utf-8",
    )
    by_speaker = {}
    for row in entries:
        by_speaker[row["speaker_id"]] = by_speaker.get(row["speaker_id"], 0) + 1
    result = {
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "utterances": len(entries),
        "speaker_count": len(by_speaker),
        "speaker_utterance_counts": by_speaker,
        "audio_file_count": len(audio_blobs),
        "test_shard_accessed": False,
        "source_revision": REVISION,
        "source_shards": SHARDS,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
