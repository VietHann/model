#!/usr/bin/env python3
"""Materialize the preregistered transcript-disjoint FLEURS cohort for 0038."""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path


EXPERIMENT = "0038"
SEED = "20261129"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tsv", type=Path, default=Path("datasets/fleurs_vi/train.tsv"))
    p.add_argument("--archive", type=Path, default=Path("/tmp/fleurs-vi-train-0038.tar.gz"))
    p.add_argument("--audio-dir", type=Path, default=Path("datasets/fleurs_vi/fresh0038/audio"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/fleurs-fresh-0038.jsonl"))
    p.add_argument("--fit-manifest", type=Path, default=Path("datasets/manifests/fleurs-vi-train.jsonl"))
    a = p.parse_args()
    if a.manifest.exists() or a.audio_dir.exists():
        raise FileExistsError("0038 output already exists; refusing to overwrite the frozen sample")

    used_speakers, used_filenames = set(), set()
    for path in Path("datasets/manifests").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset") == "google/fleurs" and row.get("config") == "vi_vn" and row.get("source_split") == "train":
                used_speakers.add(str(row["speaker_id"]))
                used_filenames.add(str(row["filename"]))

    fit_rows = [json.loads(line) for line in a.fit_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    fit_texts = {str(row["normalized_reference"]) for row in fit_rows}
    if len(fit_rows) != 59:
        raise RuntimeError(f"expected the frozen 59-row FLEURS fit manifest, got {len(fit_rows)}")

    by_speaker = {}
    with a.tsv.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 7:
                continue
            speaker, filename, reference, normalized = map(str, row[:4])
            if speaker in used_speakers or filename in used_filenames or normalized in fit_texts:
                continue
            by_speaker.setdefault(speaker, []).append(row)

    eligible = [speaker for speaker, rows in by_speaker.items() if len(rows) >= 2]
    eligible.sort(key=lambda speaker: (digest(f"{EXPERIMENT}|{SEED}|{speaker}"), speaker))
    speakers = eligible[:60]
    if len(speakers) != 60:
        raise RuntimeError(f"registered stop: only {len(speakers)} eligible speakers, expected 60")
    selected = []
    for speaker in speakers:
        rows = sorted(by_speaker[speaker], key=lambda row: (digest(f"{EXPERIMENT}|{SEED}|utterance|{row[1]}"), row[1]))
        selected.extend(rows[:2])

    a.audio_dir.mkdir(parents=True)
    output_rows = []
    wanted = {"train/" + row[1]: row for row in selected}
    found = set()
    with tarfile.open(a.archive, "r:gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            row = wanted[member.name]
            src = tar.extractfile(member)
            if src is None:
                raise RuntimeError(f"could not read archive member {member.name}")
            content = src.read()
            target = a.audio_dir / Path(row[1]).name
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
                "evaluation_role": "0038 fresh speaker and fit-text-disjoint frozen-candidate replication",
                "license": "CC-BY-4.0",
                "selection_seed": int(SEED),
                "audio_sha256": hashlib.sha256(content).hexdigest(),
            })
            if len(found) == len(wanted):
                break
    if found != set(wanted):
        raise RuntimeError(f"archive is missing {len(set(wanted) - found)} selected members")
    if len(output_rows) != 120 or len({r["speaker_id"] for r in output_rows}) != 60:
        raise RuntimeError("selected cohort does not match the preregistered 120 utterances / 60 speakers")
    if {r["speaker_id"] for r in output_rows} & used_speakers:
        raise RuntimeError("speaker overlap detected against prior FLEURS train manifests")
    if {r["filename"] for r in output_rows} & used_filenames:
        raise RuntimeError("filename overlap detected against prior FLEURS train manifests")
    if {r["normalized_reference"] for r in output_rows} & fit_texts:
        raise RuntimeError("exact normalized transcript overlap detected against candidate fit data")
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output_rows), encoding="utf-8")
    print(json.dumps({
        "experiment": EXPERIMENT,
        "examples": len(output_rows),
        "speakers": len({r["speaker_id"] for r in output_rows}),
        "prior_train_speaker_overlap": 0,
        "prior_train_filename_overlap": 0,
        "candidate_fit_text_overlap": 0,
        "audio_bytes": sum((a.audio_dir / Path(r["filename"]).name).stat().st_size for r in output_rows),
        "manifest_sha256": hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
