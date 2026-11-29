#!/usr/bin/env python3
"""Select a speaker/file/text-disjoint FLEURS train cohort for experiment 0052."""
import argparse
import csv
import hashlib
import json
import random
import re
import string
import tarfile
from pathlib import Path

TSV_SHA256 = "c714df11001942e0d1b3a00c0928828b30beb2e6331786032f7bf75d8ff88563"
ARCHIVE_SHA256 = "016a568afc1909cfaf9efb1a2fc2f1d3311e646d9b52d05dc2e84ac0c17c34ce"
PUNCTUATION = string.punctuation + "“”‘’…–—"
TRANS = str.maketrans("", "", PUNCTUATION)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().translate(TRANS)).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--exclusion-manifest-dir", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--speakers", type=int, default=30)
    parser.add_argument("--per-speaker", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    if sha256(args.tsv) != TSV_SHA256:
        raise RuntimeError("Pinned FLEURS train.tsv SHA-256 mismatch")
    if sha256(args.archive) != ARCHIVE_SHA256:
        raise RuntimeError("Pinned FLEURS train archive SHA-256 mismatch")

    used_speakers, used_filenames, used_references = set(), set(), set()
    manifest_files = sorted(args.exclusion_manifest_dir.glob("*fleurs*.jsonl"))
    if not manifest_files:
        raise RuntimeError("No prior FLEURS manifests found for overlap exclusion")
    for path in manifest_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("speaker_id") is not None:
                used_speakers.add(str(row["speaker_id"]))
            if row.get("filename"):
                used_filenames.add(row["filename"])
            if row.get("reference"):
                used_references.add(normalize(row["reference"]))

    rows = list(csv.reader(args.tsv.open(encoding="utf-8"), delimiter="\t"))
    eligible_by_speaker = {}
    for row in rows:
        if len(row) < 7:
            continue
        speaker, filename, reference = str(row[0]), row[1], row[2]
        if speaker in used_speakers or filename in used_filenames:
            continue
        if normalize(reference) in used_references:
            continue
        eligible_by_speaker.setdefault(speaker, []).append(row)

    eligible = sorted(
        speaker for speaker, items in eligible_by_speaker.items()
        if len(items) >= args.per_speaker
    )
    if len(eligible) < args.speakers:
        raise RuntimeError(f"Only {len(eligible)} eligible speakers remain")
    rng = random.Random(args.seed)
    speakers = sorted(rng.sample(eligible, args.speakers))
    selected = []
    for speaker in speakers:
        selected.extend(sorted(
            rng.sample(eligible_by_speaker[speaker], args.per_speaker),
            key=lambda row: row[1],
        ))

    wanted = {"train/" + row[1]: row for row in selected}
    args.audio_dir.mkdir(parents=True, exist_ok=True)
    materialized, records = set(), []
    with tarfile.open(args.archive, "r:gz") as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Cannot read pinned archive member {member.name}")
            data = source.read()
            row = wanted[member.name]
            output = args.audio_dir / Path(row[1]).name
            output.write_bytes(data)
            materialized.add(member.name)
            records.append({
                "audio": str(output.resolve()),
                "filename": row[1],
                "speaker_id": str(row[0]),
                "reference": row[2],
                "normalized_reference": normalize(row[2]),
                "duration_samples": int(row[5]),
                "gender": row[6],
                "dataset": "google/fleurs",
                "config": "vi_vn",
                "source_split": "train",
                "evaluation_role": "0052 fresh speaker/file/text-disjoint discovery",
                "license": "CC-BY-4.0",
                "selection_seed": args.seed,
                "audio_sha256": hashlib.sha256(data).hexdigest(),
            })
    if materialized != set(wanted):
        raise RuntimeError(f"Missing archive members: {sorted(set(wanted)-materialized)[:5]}")
    if len(records) != args.speakers * args.per_speaker:
        raise RuntimeError("Selected row count mismatch")
    if {r["speaker_id"] for r in records} & used_speakers:
        raise RuntimeError("Speaker overlap found after extraction")
    if {r["filename"] for r in records} & used_filenames:
        raise RuntimeError("Filename overlap found after extraction")
    if {r["normalized_reference"] for r in records} & used_references:
        raise RuntimeError("Normalized reference overlap found after extraction")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    print(json.dumps({
        "examples": len(records),
        "speakers": len({r["speaker_id"] for r in records}),
        "prior_speaker_overlap": 0,
        "prior_filename_overlap": 0,
        "prior_normalized_reference_overlap": 0,
        "eligibility_counts_before_draw": {
            "rows": sum(map(len, eligible_by_speaker.values())),
            "speakers_with_enough_rows": len(eligible),
        },
        "seed": args.seed,
        "manifest_sha256_local_only": sha256(args.manifest),
    }, indent=2))


if __name__ == "__main__":
    main()
