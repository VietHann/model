#!/usr/bin/env python3
"""Verify the official FOSD v4 archive and materialize its full local manifest."""
import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

EXPECTED_ARCHIVE_SHA256 = "38daac2f6032c94841a75d40b99cd0071df6a3e2dcd2832f004cb73982f12706"
EXPECTED_ROWS = 25921


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_name(member_name: str) -> str:
    path = PurePosixPath(member_name)
    if len(path.parts) != 2 or path.parts[0] != "mp3" or path.name in {".", ".."}:
        raise RuntimeError(f"unexpected archive path: {member_name!r}")
    name = re.sub(r" \d+$", "", path.name)
    if not name.lower().endswith(".mp3"):
        raise RuntimeError(f"unexpected audio filename: {member_name!r}")
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--audio-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args()
    if sha_file(a.archive) != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError("official FOSD v4 archive SHA-256 mismatch")

    audio_by_name = defaultdict(list)
    transcript_raw = None
    with zipfile.ZipFile(a.archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            if info.filename == "transcriptAll.txt":
                if transcript_raw is not None:
                    raise RuntimeError("archive contains duplicate transcript files")
                transcript_raw = z.read(info)
                continue
            name = canonical_name(info.filename)
            h = hashlib.sha256()
            with z.open(info) as src:
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    h.update(block)
            audio_by_name[name].append((info, h.hexdigest()))
        if transcript_raw is None:
            raise RuntimeError("official transcriptAll.txt not found")
        # Duplicate file records in the official archive have collision suffixes.
        # Collapse only if the complete audio bytes are identical.
        for name, copies in audio_by_name.items():
            if len({digest for _, digest in copies}) != 1:
                raise RuntimeError(f"non-identical duplicate archive entries for {name}")

        rows = []
        for line_number, raw_line in enumerate(transcript_raw.decode("utf-8-sig").splitlines(), start=1):
            fields = raw_line.split("|")
            if len(fields) != 3:
                raise RuntimeError(f"transcript row {line_number} has {len(fields)} fields, expected 3")
            filename, reference, timing = (field.strip() for field in fields)
            if not filename or not filename.lower().endswith(".mp3") or not reference:
                raise RuntimeError(f"transcript row {line_number} has an empty/invalid filename or reference")
            rows.append((filename, reference, timing))
        names = [row[0] for row in rows]
        if len(rows) != EXPECTED_ROWS or len(set(names)) != EXPECTED_ROWS:
            raise RuntimeError(f"expected {EXPECTED_ROWS} unique transcript rows; got {len(rows)}")
        if set(names) != set(audio_by_name):
            raise RuntimeError(f"transcript/audio inventory mismatch: {len(set(names) ^ set(audio_by_name))} names")

        a.audio_dir.mkdir(parents=True, exist_ok=False)
        manifest_rows = []
        inventory_hash = hashlib.sha256()
        for filename, reference, _timing in rows:
            info, audio_digest = audio_by_name[filename][0]
            target = a.audio_dir / filename
            with z.open(info) as src, target.open("xb") as dst:
                while True:
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    dst.write(block)
            if sha_file(target) != audio_digest:
                raise RuntimeError(f"extracted audio hash mismatch for {filename}")
            inventory_hash.update(filename.encode("utf-8"))
            inventory_hash.update(bytes.fromhex(audio_digest))
            manifest_rows.append({
                "audio": str(target.resolve()),
                "filename": filename,
                "reference": reference,
                "dataset": "FPT Open Speech Dataset (FOSD)",
                "source_split": "full official version-4 release; no held-out split",
                "license": "CC-BY-4.0",
            })

    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    with a.manifest.open("x", encoding="utf-8") as out:
        for row in manifest_rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "dataset": "FPT Open Speech Dataset (FOSD) - Vietnamese",
        "record_doi": "10.17632/k9sxg2twv4.4",
        "archive_bytes": a.archive.stat().st_size,
        "archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "transcript_sha256": sha_bytes(transcript_raw),
        "transcript_rows": len(rows),
        "canonical_audio_files": len(audio_by_name),
        "duplicate_archive_records_collapsed_by_content_hash": sum(len(v) - 1 for v in audio_by_name.values()),
        "audio_collection_sha256_sorted_transcript_order_filename_plus_audio_sha256": inventory_hash.hexdigest(),
        "local_manifest_sha256": sha_file(a.manifest),
        "extracted_audio_bytes": sum((a.audio_dir / name).stat().st_size for name in names),
    }, indent=2))


if __name__ == "__main__":
    main()
