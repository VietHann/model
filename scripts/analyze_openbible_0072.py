#!/usr/bin/env python3
"""Verify and aggregate frozen candidate 0064 on the complete OpenBibleTTS test."""
import argparse
import hashlib
import json
import re
import string
from pathlib import Path

from jiwer import cer, process_words

PARENT_SHA256 = "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
PATCH_SHA256 = "8acbcd7da571eb66e6b7878e1ec41605936dd69fdb1611b09315c9b34205216a"
CANDIDATE_SHA256 = "6e1ba9558a3ebc0552caae4ae3976272996925390b45bac9a107a723fb8d5aff"
REVISION = "7fbf0a1fea60bea76dc93a9f82156fdda2ddcac7"
MANIFEST_SHA256 = "b98ea2c764ea92b259e377c1526fd2875e268bb3f459bcd4a9a314fdd9c06ea9"
SOURCE_METADATA_SHA256 = "75b5294609b623ff424a4049ef64e7c5fbfa2dfcd441dc3a78cf677f379d1ff6"
AUDIO_INVENTORY_SHA256 = "755c23879b8665358e509bcc9d68768d308e7e4f108debb1bb3a24197f76f801"
SOURCE_SHARDS = {
    "Vietnamese/test-00000-of-00002.parquet": "85a489b7e433a5fac9e8bafe8ffbfc163c40e4d2f8b61bd3454d2ff508a3904a",
    "Vietnamese/test-00001-of-00002.parquet": "76a6f18e11d426036dd6ee11cfa9fada9b8ce30ff5d942ec7efde4eef0ab92af",
}
PUNCTUATION = string.punctuation + "“”‘’…–—"
TRANS = str.maketrans("", "", PUNCTUATION)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower().translate(TRANS)).strip()


def score(refs, hyps):
    word = process_words(refs, hyps)
    return {
        "WER": word.wer,
        "CER": cer(refs, hyps),
        "substitutions": word.substitutions,
        "deletions": word.deletions,
        "insertions": word.insertions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-metadata", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checks = [
        (args.manifest, MANIFEST_SHA256, "manifest"),
        (args.source_metadata, SOURCE_METADATA_SHA256, "source metadata"),
        (args.parent_checkpoint, PARENT_SHA256, "parent checkpoint"),
        (args.candidate_checkpoint, CANDIDATE_SHA256, "candidate checkpoint"),
        (args.patch, PATCH_SHA256, "candidate patch"),
    ]
    for path, expected, label in checks:
        if sha256(path) != expected:
            raise RuntimeError(f"{label} hash mismatch")

    metadata = json.loads(args.source_metadata.read_text(encoding="utf-8"))
    if metadata["revision"] != REVISION or metadata["test_rows"] != 1523:
        raise RuntimeError("pinned source revision or row count mismatch")
    if metadata["source_shards_sha256"] != SOURCE_SHARDS:
        raise RuntimeError("pinned source shard hashes mismatch")
    if metadata["audio_inventory_sha256_in_test_order_filename_plus_audio_sha256"] != AUDIO_INVENTORY_SHA256:
        raise RuntimeError("pinned audio inventory hash mismatch")

    entries = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    parent = json.loads(args.parent_run.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate_run.read_text(encoding="utf-8"))
    parent_items, candidate_items = parent["items"], candidate["items"]
    if len(entries) != 1523 or len(parent_items) != 1523 or len(candidate_items) != 1523:
        raise RuntimeError("expected full 1,523-row paired comparison")

    inventory = hashlib.sha256()
    refs, parent_hyps, candidate_hyps = [], [], []
    for source, p_item, c_item in zip(entries, parent_items, candidate_items):
        filename = source["filename"]
        source_path = Path(source["audio"]).resolve()
        if p_item["filename"] != filename or c_item["filename"] != filename:
            raise RuntimeError("paired filename/order mismatch")
        if Path(p_item["audio"]).resolve() != source_path or Path(c_item["audio"]).resolve() != source_path:
            raise RuntimeError("paired audio path mismatch")
        if p_item["reference"] != source["reference"] or c_item["reference"] != source["reference"]:
            raise RuntimeError("paired reference mismatch")
        if not source_path.is_file():
            raise RuntimeError(f"missing local audio: {filename}")
        audio_hash = sha256(source_path)
        inventory.update(filename.encode("utf-8"))
        inventory.update(bytes.fromhex(audio_hash))
        refs.append(normalize(source["reference"]))
        parent_hyps.append(normalize(p_item["hypothesis"]))
        candidate_hyps.append(normalize(c_item["hypothesis"]))

    if inventory.hexdigest() != AUDIO_INVENTORY_SHA256:
        raise RuntimeError("audio inventory hash mismatch")

    parent_score = score(refs, parent_hyps)
    candidate_score = score(refs, candidate_hyps)
    result = {
        "experiment_id": "0072-frozen-0064-openbible-vietnamese-test",
        "status": "completed_once_on_complete_pinned_test_split",
        "dataset": "OpenBibleTTS / Open Bible resources - Vietnamese",
        "repository": metadata["repository"],
        "revision": REVISION,
        "license": "CC BY-SA 4.0; attribute Open Bible and OpenBibleTTS authors",
        "scope": "Complete 1,523-verse test split; held-out verses, speakers overlap train",
        "source_integrity": {
            "test_rows": len(entries),
            "test_shards_sha256": SOURCE_SHARDS,
            "source_metadata_sha256": SOURCE_METADATA_SHA256,
            "audio_inventory_sha256_test_order_filename_plus_audio_sha256": AUDIO_INVENTORY_SHA256,
            "manifest_sha256": MANIFEST_SHA256,
            "audio_seconds": parent["audio_seconds"],
        },
        "speaker_metadata": {
            "diarization_label_count": metadata["speaker_label_count"],
            "cluster_sizes_sorted": metadata["speaker_cluster_sizes_sorted"],
            "speaker_disjoint_from_train": False,
        },
        "parent_checkpoint_sha256": PARENT_SHA256,
        "candidate_patch_sha256": PATCH_SHA256,
        "candidate_checkpoint_sha256": CANDIDATE_SHA256,
        "parent_run_sha256": sha256(args.parent_run),
        "candidate_run_sha256": sha256(args.candidate_run),
        "inference": "PyTorch FP32 greedy search on CUDA; unchanged preprocessing and decoding settings",
        "normalization": "lowercase, punctuation stripped, whitespace collapsed; digits preserved",
        "parent": parent_score,
        "candidate_0064": candidate_score,
        "delta_candidate_minus_parent": {
            "WER": candidate_score["WER"] - parent_score["WER"],
            "CER": candidate_score["CER"] - parent_score["CER"],
        },
        "changed_hypotheses": sum(a != b for a, b in zip(parent_hyps, candidate_hyps)),
        "limitations": [
            "Verse-held-out only; both diarization-generated speaker labels also occur in train, with severe cluster imbalance.",
            "Read scripture with narrow vocabulary; this does not establish conversational, dialect, or speaker-held-out generalization.",
            "Automatic speaker labels may be wrong and model pretraining overlap is unknown.",
            "This split was previously evaluated for candidate 0008; the comparison is new only for frozen candidate 0064.",
            "Complete-split point estimates only; no speaker-cluster interval is meaningful with two train-overlapping labels.",
            "Do not tune, select, threshold, or promote candidate 0064 based on this result; the parent remains default.",
        ],
        "retention": "Aggregate metrics and hashes only; audio, transcripts, speaker IDs, filenames, and item-level outputs remain local.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
