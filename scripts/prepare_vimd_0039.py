#!/usr/bin/env python3
"""Select and locally materialize the preregistered ViMD test sample."""
import argparse
import hashlib
import json
import re
import string
from pathlib import Path

import pyarrow.parquet as pq


SEED = "20261129"
EXPERIMENT = "0039"
REGIONS = ("North", "Central", "South")
PUNCTUATION = string.punctuation + "“”‘’…–—"


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().translate(str.maketrans("", "", PUNCTUATION))).strip()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard-dir", type=Path, default=Path("/tmp/vimd0039/shards"))
    p.add_argument("--fit-manifest", type=Path, default=Path("datasets/manifests/fleurs-vi-train.jsonl"))
    p.add_argument("--audio-dir", type=Path, default=Path("/tmp/vimd0039/audio"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/vimd-test-0039.jsonl"))
    a = p.parse_args()
    if a.manifest.exists() or a.audio_dir.exists():
        raise FileExistsError("0039 output already exists; refusing to overwrite the frozen sample")

    shards = sorted(a.shard_dir.glob("test-*-of-00014.parquet"))
    if len(shards) != 14:
        raise RuntimeError(f"expected all 14 pinned ViMD test shards, found {len(shards)}")
    fit_rows = [json.loads(line) for line in a.fit_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(fit_rows) != 59:
        raise RuntimeError(f"expected the 59-row FLEURS fit manifest, got {len(fit_rows)}")
    fit_texts = {normalize(row["reference"]) for row in fit_rows}

    used_speakers, used_files, used_texts = set(), set(), set()
    for path in Path("datasets/manifests").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset") == "nguyendv02/ViMD_Dataset" and row.get("split") == "test":
                if row.get("speaker_id") is not None: used_speakers.add(str(row["speaker_id"]))
                if row.get("filename") is not None: used_files.add(str(row["filename"]))
                if row.get("reference") is not None: used_texts.add(normalize(row["reference"]))

    by_speaker = {region: {} for region in REGIONS}
    total_rows = 0
    for shard in shards:
        table = pq.read_table(shard, columns=["region", "filename", "text", "speakerID"])
        rows = table.to_pylist()
        total_rows += len(rows)
        for row in rows:
            region = row["region"]
            speaker = str(row["speakerID"])
            filename = str(row["filename"])
            text = str(row["text"])
            if region not in by_speaker or speaker in used_speakers or filename in used_files:
                continue
            normalized = normalize(text)
            if normalized in fit_texts or normalized in used_texts:
                continue
            by_speaker[region].setdefault(speaker, []).append({**row, "normalized": normalized})

    selected_by_region = {}
    eligibility = {region: sum(len(rows) >= 2 for rows in groups.values()) for region, groups in by_speaker.items()}
    if any(eligibility[region] < 20 for region in REGIONS):
        raise RuntimeError(f"registered stop rule: insufficient eligible speakers by region: {eligibility}")
    for region in REGIONS:
        speakers = [s for s, rows in by_speaker[region].items() if len(rows) >= 2]
        speakers.sort(key=lambda s: (digest(f"{EXPERIMENT}|{SEED}|{region}|{s}"), s))
        selected = []
        for speaker in speakers[:20]:
            utterances = sorted(by_speaker[region][speaker], key=lambda r: (digest(f"{EXPERIMENT}|{SEED}|utterance|{r['filename']}"), r["filename"]))
            selected.extend(utterances[:2])
        selected_by_region[region] = selected
    chosen = [row for region in REGIONS for row in selected_by_region[region]]
    if len(chosen) != 120 or len({r["speakerID"] for r in chosen}) != 60:
        raise RuntimeError("selection does not match 120 rows and 60 unique speakers")

    chosen_names = {str(row["filename"]) for row in chosen}
    audio_dir = a.audio_dir
    audio_dir.mkdir(parents=True)
    audio_data = {}
    for shard in shards:
        table = pq.read_table(shard, columns=["filename", "audio"])
        for row in table.to_pylist():
            filename = str(row["filename"])
            if filename in chosen_names:
                payload = row["audio"].get("bytes") if row["audio"] else None
                if not payload:
                    raise RuntimeError(f"missing embedded audio for selected row {filename}")
                audio_data[filename] = payload
        if len(audio_data) == len(chosen_names):
            break
    if set(audio_data) != chosen_names:
        raise RuntimeError(f"audio missing for {len(chosen_names - set(audio_data))} selected rows")

    output = []
    for row in chosen:
        filename = str(row["filename"])
        audio_path = audio_dir / Path(filename).name
        payload = audio_data[filename]
        audio_path.write_bytes(payload)
        output.append({
            "audio": str(audio_path.resolve()),
            "filename": filename,
            "speaker_id": str(row["speakerID"]),
            "reference": str(row["text"]),
            "normalized_reference": row["normalized"],
            "province_code": int(row["province_code"]) if row.get("province_code") is not None else None,
            "province_name": row.get("province_name"),
            "region": str(row["region"]),
            "gender": row.get("gender"),
            "dataset": "nguyendv02/ViMD_Dataset",
            "split": "test",
            "evaluation_role": "0039 one-time frozen-candidate dialect test evaluation",
            "license": "CC-BY-NC-ND-4.0",
            "selection_seed": int(SEED),
            "audio_sha256": hashlib.sha256(payload).hexdigest(),
        })
    if {r["speaker_id"] for r in output} & used_speakers or {r["filename"] for r in output} & used_files:
        raise RuntimeError("selected rows overlap a prior ViMD test manifest")
    if {r["normalized_reference"] for r in output} & fit_texts:
        raise RuntimeError("selected transcript overlaps the frozen candidate fit set")
    for region in REGIONS:
        regional = [r for r in output if r["region"] == region]
        if len(regional) != 40 or len({r["speaker_id"] for r in regional}) != 20:
            raise RuntimeError(f"regional balance invariant failed for {region}")

    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8")
    print(json.dumps({
        "experiment": EXPERIMENT,
        "test_metadata_rows_scanned": total_rows,
        "eligible_speakers_by_region": eligibility,
        "selected_utterances": len(output),
        "selected_speakers": len({r["speaker_id"] for r in output}),
        "utterances_by_region": {region: sum(r["region"] == region for r in output) for region in REGIONS},
        "speaker_overlap_with_prior_vimd_test_manifests": 0,
        "filename_overlap_with_prior_vimd_test_manifests": 0,
        "exact_fit_text_overlap": 0,
        "selection_manifest_sha256_local_only": hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        "audio_bytes": sum((audio_dir / Path(r["filename"]).name).stat().st_size for r in output),
    }, indent=2))


if __name__ == "__main__":
    main()
