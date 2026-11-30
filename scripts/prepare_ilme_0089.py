#!/usr/bin/env python3
"""Select and materialize the preregistered ILME FLEURS cohorts (experiment 0089)."""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

EXPERIMENT = "0089"
SEED = "20261130-ilme-0089-v1"
SPEAKERS_PER_COHORT = 200
MANIFESTS = {
    "fleurs-confirm-control-unchanged-0008.jsonl": "bd184d3b87cf737dbd43ac193f659161667e2e9ad70fa104ddc35d31a79df9a4",
    "fleurs-fresh-0038.jsonl": "51bd856f97b7c66d89c52bf3fb592030e37333416f5baa38ab0bc20fd6c396b7",
    "fleurs-vi-confirm-0008-alpha050-20261129.jsonl": "6b144460bbb2a245a47f6943d29b35ef34c2eec42c407e8ac22d79358b8fc80b",
    "fleurs-vi-confirm-0008-casefold-20261130.jsonl": "3f32c745d988d6976c125eb884590a53aa04b2be628695eaa59d2c5bec2fe022",
    "fleurs-vi-confirm-0008-fresh-20261201.jsonl": "1c430c92fcae93418690b05a63826ac8b907620c1544b1b56dedae8768f4f45f",
    "fleurs-vi-confirm-validation.jsonl": "23065869306182140726ddb5b601ff6c5db6a18a5eae6d2fabc5345de963cb6c",
    "fleurs-vi-confirm2.jsonl": "ec0aa6375263ee5aeaa762208889283992940e452d42797c5341e55046ccd0a9",
    "fleurs-vi-discovery-fresh-20261130.jsonl": "a16f56aa2e9e367f45750d5a362175b844896944a5374474b825310ef1b66619",
    "fleurs-vi-discovery.jsonl": "d6e990bc9ac6286e16664862af27a29c4cbfc8f2b0e67c60ce47cc774182934f",
    "fleurs-vi-train.jsonl": "3d25e66195ff146e9630b12a1cb335eedc08e3f73923ce266b9d54f1e9a15bbb",
}
TSV_SHA256 = "c714df11001942e0d1b3a00c0928828b30beb2e6331786032f7bf75d8ff88563"
ARCHIVE_SHA256 = "016a568afc1909cfaf9efb1a2fc2f1d3311e646d9b52d05dc2e84ac0c17c34ce"
ARCHIVE_BYTES = 1607278457


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalized_reference(text: str) -> str:
    return " ".join("".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).split())


def tsv_normalized(row: list[str]) -> str:
    return str(row[3]) if row[3] else normalized_reference(row[2])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prior-manifest-dir", type=Path, required=True,
                        help="Directory containing all ten pinned manifests listed in this script")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/ilme0089"))
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"output directory exists; refusing overwrite: {args.output_dir}")
    tsv_bytes = args.tsv.read_bytes()
    if sha256_bytes(tsv_bytes) != TSV_SHA256:
        raise ValueError("FLEURS train.tsv SHA256 does not match preregistration")
    if args.archive.stat().st_size != ARCHIVE_BYTES or sha256_file(args.archive) != ARCHIVE_SHA256:
        raise ValueError("FLEURS audio archive size/SHA256 does not match preregistration")

    prior_speakers: set[str] = set()
    prior_filenames: set[str] = set()
    prior_references: set[str] = set()
    prior_rows = 0
    for filename, expected_hash in MANIFESTS.items():
        path = args.prior_manifest_dir / filename
        data = path.read_bytes()
        if sha256_bytes(data) != expected_hash:
            raise ValueError(f"pinned prior manifest hash mismatch: {path}")
        for line in data.decode("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset") != "google/fleurs" or row.get("config") != "vi_vn" or row.get("source_split") != "train":
                continue
            prior_rows += 1
            prior_speakers.add(str(row["speaker_id"]))
            prior_filenames.add(str(row["filename"]))
            ref = row.get("normalized_reference") or normalized_reference(str(row.get("reference", "")))
            if ref:
                prior_references.add(str(ref))

    by_speaker: dict[str, list[list[str]]] = {}
    for row in csv.reader(tsv_bytes.decode("utf-8").splitlines(), delimiter="\t"):
        if len(row) < 7:
            continue
        speaker, filename, reference = str(row[0]), str(row[1]), str(row[2])
        normalized = tsv_normalized(row)
        if speaker in prior_speakers or filename in prior_filenames or normalized in prior_references:
            continue
        by_speaker.setdefault(speaker, []).append(row)
    eligible = [speaker for speaker, rows in by_speaker.items() if len(rows) >= 2]
    eligible.sort(key=lambda speaker: (digest(f"{EXPERIMENT}|{SEED}|{speaker}"), speaker))
    if len(eligible) < 2 * SPEAKERS_PER_COHORT:
        raise RuntimeError(f"registered stop: only {len(eligible)} eligible speakers; expected at least 400")

    chosen = {"discovery": eligible[:SPEAKERS_PER_COHORT],
              "confirmation": eligible[SPEAKERS_PER_COHORT:2 * SPEAKERS_PER_COHORT]}
    selections: dict[str, list[list[str]]] = {}
    for cohort, speakers in chosen.items():
        rows_out: list[list[str]] = []
        for speaker in speakers:
            rows = sorted(by_speaker[speaker], key=lambda row: (
                digest(f"{EXPERIMENT}|{SEED}|{cohort}|utterance|{row[1]}"), row[1]))
            rows_out.extend(rows[:2])
        selections[cohort] = rows_out
    if {r[1] for r in selections["discovery"]} & {r[1] for r in selections["confirmation"]}:
        raise RuntimeError("cross-cohort filename overlap")
    if {tsv_normalized(r) for r in selections["discovery"]} & {tsv_normalized(r) for r in selections["confirmation"]}:
        raise RuntimeError("cross-cohort normalized-reference overlap")

    args.output_dir.mkdir(parents=True)
    for cohort, rows in selections.items():
        with tarfile.open(args.archive, "r:gz") as archive:
            cohort_dir = args.output_dir / cohort
            audio_dir = cohort_dir / "audio"
            audio_dir.mkdir(parents=True)
            wanted = {"train/" + row[1]: row for row in rows}
            found: set[str] = set()
            records = []
            for member in archive:
                if member.name not in wanted:
                    continue
                source = archive.extractfile(member)
                if source is None or not member.isfile():
                    raise RuntimeError(f"invalid selected archive member: {member.name}")
                content = source.read()
                row = wanted[member.name]
                target = audio_dir / Path(row[1]).name
                target.write_bytes(content)
                found.add(member.name)
                records.append({
                    "audio": str(target.resolve()), "filename": row[1],
                    "speaker_id": str(row[0]), "reference": row[2],
                    "normalized_reference": tsv_normalized(row),
                    "duration_samples": int(row[5]), "gender": row[6],
                    "dataset": "google/fleurs", "config": "vi_vn", "source_split": "train",
                    "evaluation_role": f"0089 {cohort} fresh-speaker ILME cohort",
                    "license": "CC-BY-4.0", "selection_seed": SEED,
                    "audio_sha256": sha256_bytes(content),
                })
                if len(found) == len(wanted):
                    break
            if found != set(wanted) or len(records) != 400:
                raise RuntimeError(f"{cohort}: archive members missing or unexpected row count")
            (cohort_dir / "manifest.jsonl").write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8")
    print(json.dumps({"experiment": EXPERIMENT, "eligible_speakers": len(eligible),
                      "prior_fleurs_train_rows": prior_rows,
                      "cohorts": {k: {"speakers": len({str(r[0]) for r in v}), "utterances": len(v)}
                                  for k, v in selections.items()}}, indent=2))


if __name__ == "__main__":
    main()
