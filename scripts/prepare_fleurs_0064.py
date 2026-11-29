#!/usr/bin/env python3
"""Select and materialize preregistered 0064 FLEURS train fit/evaluation cohorts."""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

SEED = "20261129"
FIT_SPEAKERS = 300
EVAL_SPEAKERS = 240


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tsv", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--prior-manifest", type=Path, action="append", required=True)
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/fleurs0064"))
    a = p.parse_args()
    out = a.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {out}")

    used_speakers, used_filenames, used_refs = set(), set(), set()
    prior_rows = 0
    for path in a.prior_manifest:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset") != "google/fleurs" or row.get("config") != "vi_vn" or row.get("source_split") != "train":
                continue
            prior_rows += 1
            used_speakers.add(str(row["speaker_id"]))
            used_filenames.add(str(row["filename"]))
            if row.get("normalized_reference"):
                used_refs.add(str(row["normalized_reference"]))

    grouped = {}
    with a.tsv.open(encoding="utf-8", newline="") as f:
        for raw in csv.reader(f, delimiter="\t"):
            if len(raw) < 7:
                continue
            speaker, filename, reference, normalized = map(str, raw[:4])
            if speaker in used_speakers or filename in used_filenames or normalized in used_refs:
                continue
            grouped.setdefault(speaker, []).append({
                "speaker_id": speaker,
                "filename": filename,
                "reference": reference,
                "normalized_reference": normalized,
                "duration_samples": int(raw[5]),
                "gender": raw[6],
            })

    speakers = []
    for speaker, rows in grouped.items():
        refs = {}
        for row in rows:
            refs.setdefault(row["normalized_reference"], []).append(row)
        eligible_refs = []
        for ref, ref_rows in refs.items():
            if not ref or ref in used_refs or len(ref_rows) < 2:
                continue
            ref_rows.sort(key=lambda row: (digest(f"0064|{SEED}|utterance|{row['filename']}"), row["filename"]))
            eligible_refs.append((digest(f"0064|{SEED}|reference|{ref}"), ref, ref_rows))
        if eligible_refs:
            eligible_refs.sort(key=lambda item: (item[0], item[1]))
            speakers.append((digest(f"0064|{SEED}|{speaker}"), speaker, eligible_refs))
    speakers.sort(key=lambda item: (item[0], item[1]))

    # One reference group can be shared by distinct speaker IDs. Assign each normalized
    # reference to only the first eligible speaker in preregistered order.
    globally_used_refs = set(used_refs)
    eligible_speakers = []
    for _, speaker, ref_groups in speakers:
        available = [item for item in ref_groups if item[1] not in globally_used_refs]
        if not available:
            continue
        _, ref, rows = available[0]
        chosen = rows[:2]
        eligible_speakers.append((speaker, ref, chosen))
        globally_used_refs.add(ref)

    selected_fit = [row for _, _, rows in eligible_speakers[:FIT_SPEAKERS] for row in rows]
    selected_eval = [row for _, _, rows in eligible_speakers[FIT_SPEAKERS:FIT_SPEAKERS + EVAL_SPEAKERS] for row in rows]
    if {r["speaker_id"] for r in selected_fit} & {r["speaker_id"] for r in selected_eval}:
        raise RuntimeError("speaker overlap between fit and evaluation")
    if {r["normalized_reference"] for r in selected_fit} & {r["normalized_reference"] for r in selected_eval}:
        raise RuntimeError("normalized-reference overlap between fit and evaluation")

    if len(eligible_speakers) < FIT_SPEAKERS + EVAL_SPEAKERS:
        raise RuntimeError(f"registered stop: only {len(eligible_speakers)} eligible speakers; need {FIT_SPEAKERS + EVAL_SPEAKERS}")
    out.mkdir(parents=True, exist_ok=True)
    for role, rows in (("fit", selected_fit), ("evaluation", selected_eval)):
        (out / role / "audio").mkdir(parents=True)
        enriched = []
        for row in rows:
            enriched.append({
                **row,
                "dataset": "google/fleurs",
                "config": "vi_vn",
                "source_split": "train",
                "evaluation_role": f"0064 frozen {role} cohort",
                "license": "CC-BY-4.0",
                "selection_seed": int(SEED),
            })
        (out / role / "manifest.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in enriched), encoding="utf-8"
        )

    wanted = {
        ("train/" + row["filename"]): (role, row)
        for role, rows in (("fit", selected_fit), ("evaluation", selected_eval))
        for row in rows
    }
    found = set()
    with tarfile.open(a.archive, "r:gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            source = tar.extractfile(member)
            if source is None:
                raise RuntimeError(f"could not read archive member {member.name}")
            role, row = wanted[member.name]
            data = source.read()
            target = out / role / "audio" / Path(row["filename"]).name
            target.write_bytes(data)
            row["audio"] = str(target.resolve())
            row["audio_sha256"] = hashlib.sha256(data).hexdigest()
            row["audio_bytes"] = len(data)
            found.add(member.name)
    if found != set(wanted):
        raise RuntimeError(f"archive missing {len(set(wanted) - found)} selected audio files")

    for role, rows in (("fit", selected_fit), ("evaluation", selected_eval)):
        path = out / role / "manifest.jsonl"
        enriched = []
        for row in rows:
            audio_path = out / role / "audio" / Path(row["filename"]).name
            enriched.append({
                **row,
                "audio": str(audio_path.resolve()),
                "audio_sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                "audio_bytes": audio_path.stat().st_size,
            })
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in enriched), encoding="utf-8")

    summary = {
        "experiment": "0064",
        "prior_fleurs_train_rows_scanned": prior_rows,
        "eligible_speakers": len(eligible_speakers),
        "fit_utterances": len(selected_fit),
        "fit_speakers": len({r["speaker_id"] for r in selected_fit}),
        "evaluation_utterances": len(selected_eval),
        "evaluation_speakers": len({r["speaker_id"] for r in selected_eval}),
        "speaker_overlap": 0,
        "normalized_reference_overlap": 0,
        "fit_manifest_sha256": hashlib.sha256((out / "fit/manifest.jsonl").read_bytes()).hexdigest(),
        "evaluation_manifest_sha256": hashlib.sha256((out / "evaluation/manifest.jsonl").read_bytes()).hexdigest(),
        "audio_files_verified": len(found),
        "audio_bytes": sum((out / role / "audio" / Path(row["filename"]).name).stat().st_size for role, rows in (("fit", selected_fit), ("evaluation", selected_eval)) for row in rows),
    }
    (out / "selection-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
