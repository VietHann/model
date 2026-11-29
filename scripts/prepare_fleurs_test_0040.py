#!/usr/bin/env python3
"""Verify pinned FLEURS 0040 assets and create a local transcript-bearing manifest."""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

EXPECTED_ROWS = 857
EXPECTED_SPEAKERS = 347
EXPECTED_TSV_SHA256 = "eb744c2be5f677b49c35527d428a4f647294bd0f67abd790c296e91efaaffb93"
EXPECTED_ARCHIVE_SHA256 = "b359261216ef14b8eea159abce794e270c2a0be903218cf1e1e8f7c7c1565b5c"


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tsv", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--audio-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args()
    for path, expected, label in [
        (a.tsv, EXPECTED_TSV_SHA256, "TSV"),
        (a.archive, EXPECTED_ARCHIVE_SHA256, "audio archive"),
    ]:
        actual = digest_file(path)
        if actual != expected:
            raise RuntimeError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")

    rows = []
    with a.tsv.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            # Some raw TSV lines contain an unquoted tab in a later auxiliary
            # character-level field. The first four fields used by this run
            # (speaker, filename, reference, normalized reference) stay intact.
            if len(row) < 4 or not row[0] or not row[1] or not row[2].strip():
                raise RuntimeError("malformed metadata row")
            filename = row[1]
            if PurePosixPath(filename).name != filename or not filename.endswith(".wav"):
                raise RuntimeError(f"unsafe/non-WAV metadata filename: {filename!r}")
            rows.append(row)
    filenames = [r[1] for r in rows]
    speakers = {str(r[0]) for r in rows}
    if len(rows) != EXPECTED_ROWS or len(set(filenames)) != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} unique rows/audio names; got {len(rows)}")
    if len(speakers) != EXPECTED_SPEAKERS:
        raise RuntimeError(f"expected {EXPECTED_SPEAKERS} speakers; got {len(speakers)}")
    expected = set(filenames)
    found = set()
    a.audio_dir.mkdir(parents=True, exist_ok=False)
    manifest_rows = []
    with tarfile.open(a.archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.parts[0] != "test" or len(path.parts) != 2:
                raise RuntimeError(f"unexpected archive member path: {member.name!r}")
            filename = path.name
            if filename not in expected or filename in found:
                raise RuntimeError(f"unexpected or duplicate audio member: {member.name!r}")
            src = tar.extractfile(member)
            if src is None:
                raise RuntimeError(f"cannot read archive member: {member.name!r}")
            content = src.read()
            target = a.audio_dir / filename
            target.write_bytes(content)
            found.add(filename)
    if found != expected:
        raise RuntimeError(f"archive is missing {len(expected-found)} expected audio files")
    for row in rows:
        manifest_rows.append({
            "audio": str((a.audio_dir / row[1]).resolve()),
            "filename": row[1],
            "speaker_id": str(row[0]),
            "reference": row[2],
            "normalized_reference": row[3],
            "dataset": "google/fleurs",
            "config": "vi_vn",
            "source_split": "test",
            "evaluation_role": "0040 complete official test",
            "license": "CC-BY-4.0",
        })
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    with a.manifest.open("x", encoding="utf-8") as out:
        for row in manifest_rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "rows": len(rows),
        "speakers": len(speakers),
        "audio_files": len(found),
        "audio_bytes": sum((a.audio_dir / name).stat().st_size for name in found),
        "test_tsv_sha256": EXPECTED_TSV_SHA256,
        "audio_archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "manifest_sha256": digest_file(a.manifest),
    }, indent=2))


if __name__ == "__main__":
    main()
