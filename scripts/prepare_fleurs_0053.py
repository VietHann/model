#!/usr/bin/env python3
"""Materialize the frozen fresh-speaker FLEURS cohort for experiment 0053."""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path


EXPERIMENT = "0053"
SEED = "20261129"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tsv", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--prior-manifest", type=Path, action="append", required=True)
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/fleurs0053"))
    a = p.parse_args()
    manifest_path = a.output_dir / "manifest.jsonl"
    audio_dir = a.output_dir / "audio"
    if manifest_path.exists() or audio_dir.exists():
        raise FileExistsError("0053 outputs already exist; refusing to overwrite the frozen sample")

    used_speakers: set[str] = set()
    used_filenames: set[str] = set()
    used_references: set[str] = set()
    for path in a.prior_manifest:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset") != "google/fleurs" or row.get("config") != "vi_vn":
                continue
            if row.get("source_split") != "train":
                continue
            used_speakers.add(str(row["speaker_id"]))
            used_filenames.add(str(row["filename"]))
            if row.get("normalized_reference"):
                used_references.add(str(row["normalized_reference"]))

    by_speaker: dict[str, list[list[str]]] = {}
    with a.tsv.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 7:
                continue
            speaker, filename, _reference, normalized = map(str, row[:4])
            if speaker in used_speakers or filename in used_filenames or normalized in used_references:
                continue
            by_speaker.setdefault(speaker, []).append(row)

    eligible = [speaker for speaker, rows in by_speaker.items() if len(rows) >= 2]
    eligible.sort(key=lambda speaker: (digest(f"{EXPERIMENT}|{SEED}|{speaker}"), speaker))
    speakers = eligible[:120]
    if len(speakers) != 120:
        raise RuntimeError(f"registered stop: only {len(speakers)} eligible speakers, expected 120")

    selected: list[list[str]] = []
    for speaker in speakers:
        rows = sorted(by_speaker[speaker], key=lambda row: (digest(f"{EXPERIMENT}|{SEED}|utterance|{row[1]}"), row[1]))
        selected.extend(rows[:2])

    audio_dir.mkdir(parents=True)
    wanted = {"train/" + row[1]: row for row in selected}
    found: set[str] = set()
    output_rows = []
    with tarfile.open(a.archive, "r:gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            source = tar.extractfile(member)
            if source is None:
                raise RuntimeError(f"could not read archive member {member.name}")
            content = source.read()
            row = wanted[member.name]
            target = audio_dir / Path(row[1]).name
            target.write_bytes(content)
            found.add(member.name)
            output_rows.append({
                "audio": str(target.resolve()),
                "filename": row[1],
                "speaker_id": str(row[0]),
                "reference": row[2],
                "normalized_reference": row[3],
                "duration_samples": int(row[5]),
                "gender": row[6],
                "dataset": "google/fleurs",
                "config": "vi_vn",
                "source_split": "train",
                "evaluation_role": "0053 fresh speaker and transcript disjoint frozen candidate replication",
                "license": "CC-BY-4.0",
                "selection_seed": int(SEED),
                "audio_sha256": hashlib.sha256(content).hexdigest(),
            })
            if len(found) == len(wanted):
                break
    if found != set(wanted):
        raise RuntimeError(f"archive is missing {len(set(wanted) - found)} selected members")
    if len(output_rows) != 240 or len({r["speaker_id"] for r in output_rows}) != 120:
        raise RuntimeError("selected cohort does not match 240 utterances / 120 speakers")
    if {r["speaker_id"] for r in output_rows} & used_speakers:
        raise RuntimeError("speaker overlap detected against prior FLEURS train manifests")
    if {r["filename"] for r in output_rows} & used_filenames:
        raise RuntimeError("filename overlap detected against prior FLEURS train manifests")
    if {r["normalized_reference"] for r in output_rows} & used_references:
        raise RuntimeError("normalized transcript overlap detected against prior FLEURS train manifests")
    manifest_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output_rows), encoding="utf-8")
    print(json.dumps({
        "experiment": EXPERIMENT,
        "examples": len(output_rows),
        "speakers": len({r["speaker_id"] for r in output_rows}),
        "eligible_speakers_before_selection": len(eligible),
        "prior_train_speaker_overlap": 0,
        "prior_train_filename_overlap": 0,
        "prior_normalized_reference_overlap": 0,
        "audio_bytes": sum((audio_dir / Path(r["filename"]).name).stat().st_size for r in output_rows),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
