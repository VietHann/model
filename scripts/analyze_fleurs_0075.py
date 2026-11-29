#!/usr/bin/env python3
"""Build an aggregate-only summary for the frozen 0064 FLEURS diagnostic."""
import argparse
import hashlib
import json
import re
import string
from pathlib import Path

from jiwer import cer, process_words


EXPECTED = {
    "test_tsv_sha256": "eb744c2be5f677b49c35527d428a4f647294bd0f67abd790c296e91efaaffb93",
    "archive_sha256": "b359261216ef14b8eea159abce794e270c2a0be903218cf1e1e8f7c7c1565b5c",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        text.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—")),
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parent_run", type=Path)
    parser.add_argument("candidate_run", type=Path)
    parser.add_argument("bootstrap", type=Path)
    parser.add_argument("--preregistration", type=Path, default=Path("experiments/0075-preregistration-frozen-0064-fleurs-test.json"))
    parser.add_argument("--prior-aggregate", type=Path, default=Path("reports/fleurs-test-0040-aggregate.json"))
    parser.add_argument("--execution-note", type=Path, required=True,
                        help="Execution provenance matching the inference runs being summarized")
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/fleurs-0075-aggregate.json"))
    args = parser.parse_args()

    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    prior = json.loads(args.prior_aggregate.read_text(encoding="utf-8"))
    execution_note = json.loads(args.execution_note.read_text(encoding="utf-8"))
    parent = json.loads(args.parent_run.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate_run.read_text(encoding="utf-8"))
    bootstrap = json.loads(args.bootstrap.read_text(encoding="utf-8"))
    parent_items, candidate_items = parent["items"], candidate["items"]
    if [row["filename"] for row in parent_items] != [row["filename"] for row in candidate_items]:
        raise ValueError("parent and candidate runs do not have identical ordered filenames")
    if [row["speaker_id"] for row in parent_items] != [row["speaker_id"] for row in candidate_items]:
        raise ValueError("parent and candidate speaker assignments differ")
    speakers = {str(row["speaker_id"]) for row in parent_items}
    if len(parent_items) != 857 or len(speakers) != 347:
        raise ValueError(f"unexpected coverage: {len(parent_items)} items, {len(speakers)} speakers")

    for path, expected, label in (
        (args.tsv, EXPECTED["test_tsv_sha256"], "pinned test TSV"),
        (args.archive, EXPECTED["archive_sha256"], "pinned audio archive"),
    ):
        if sha256(path) != expected:
            raise ValueError(f"{label} hash differs from the frozen preregistration")

    refs = [normalize(row["reference"]) for row in parent_items]
    parent_hyps = [normalize(row["hypothesis"]) for row in parent_items]
    candidate_hyps = [normalize(row["hypothesis"]) for row in candidate_items]
    parent_words = process_words(refs, parent_hyps)
    candidate_words = process_words(refs, candidate_hyps)
    parent_cer = cer(refs, parent_hyps)
    candidate_cer = cer(refs, candidate_hyps)
    prior_parent = prior["parent"]
    parent_reproduction = {
        "prior_experiment": prior["experiment_id"],
        "WER_matches_exactly": parent_words.wer == prior_parent["WER"],
        "CER_matches_exactly": parent_cer == prior_parent["CER"],
    }
    if not all((parent_reproduction["WER_matches_exactly"], parent_reproduction["CER_matches_exactly"])):
        raise ValueError("re-run parent metrics do not reproduce experiment 0040")
    delta_wer = candidate_words.wer - parent_words.wer
    delta_cer = candidate_cer - parent_cer
    boot_delta = bootstrap["delta_candidate_minus_reference"]
    if abs(delta_wer - boot_delta["WER"]) > 1e-12 or abs(delta_cer - boot_delta["CER"]) > 1e-12:
        raise ValueError("point estimates in paired bootstrap do not match this analysis")

    audio_files = sorted(args.audio_dir.glob("*.wav"))
    if len(audio_files) != 857:
        raise ValueError(f"expected 857 extracted audio files, got {len(audio_files)}")
    audio_digest = hashlib.sha256()
    for audio in audio_files:
        audio_digest.update(audio.name.encode("utf-8"))
        audio_digest.update(bytes.fromhex(sha256(audio)))

    report = {
        "experiment_id": prereg["experiment_id"],
        "dataset": "google/fleurs vi_vn official test",
        "revision": prereg["source"]["revision"],
        "license": prereg["source"]["dataset_license"],
        "split_history": "Previously evaluated for candidate 0008 in 0040; new comparison is for frozen 0064 and is not an untouched replication.",
        "source_integrity": {
            "test_tsv_sha256": sha256(args.tsv),
            "archive_sha256": sha256(args.archive),
            "audio_files": len(audio_files),
            "audio_bytes": sum(path.stat().st_size for path in audio_files),
            "audio_collection_sha256_sorted_filename_and_file_sha256": audio_digest.hexdigest(),
            "local_manifest_sha256": sha256(args.manifest),
        },
        "sample": {
            "utterances": len(parent_items),
            "speaker_clusters": len(speakers),
            "audio_seconds": parent["audio_seconds"],
        },
        "normalization": prereg["analysis"]["normalization"],
        "execution_provenance": execution_note["execution"],
        "release_repository_sources": execution_note["release_repository_sources"],
        "execution_source_comparison": execution_note["source_comparison"],
        "parent_reproduction_check": parent_reproduction,
        "parent": {
            "WER": parent_words.wer,
            "CER": parent_cer,
            "substitutions": parent_words.substitutions,
            "deletions": parent_words.deletions,
            "insertions": parent_words.insertions,
        },
        "candidate_0064": {
            "WER": candidate_words.wer,
            "CER": candidate_cer,
            "substitutions": candidate_words.substitutions,
            "deletions": candidate_words.deletions,
            "insertions": candidate_words.insertions,
        },
        "delta_candidate_minus_parent": {
            "WER": delta_wer,
            "WER_95pct_speaker_cluster_CI": boot_delta["WER_95pct_CI"],
            "CER": delta_cer,
            "CER_95pct_speaker_cluster_CI": boot_delta["CER_95pct_CI"],
            "bootstrap_replicates": bootstrap["replicates"],
            "bootstrap_seed": bootstrap["seed"],
        },
        "changed_hypotheses": sum(
            left["hypothesis"] != right["hypothesis"]
            for left, right in zip(parent_items, candidate_items)
        ),
        "frozen_models": {
            "parent_checkpoint_sha256": prereg["frozen_models"]["parent_checkpoint_sha256"],
            "candidate_checkpoint_sha256": prereg["frozen_models"]["candidate_checkpoint_sha256"],
            "candidate_patch_sha256": prereg["frozen_models"]["patch_sha256"],
        },
        "limitations": [
            "The complete official FLEURS test split was previously evaluated for candidate 0008; this is a reused-corpus diagnostic for frozen 0064, not an untouched replication.",
            "This is read-speech evidence from the same source as earlier FLEURS experiments, not evidence of new-domain generalization.",
            "Model pretraining overlap with FLEURS is unknown.",
            "Do not use this result to tune, select, threshold, or promote candidate 0064; the parent remains default.",
        ],
        "retention": "Audio, TSV, transcript-bearing manifest, and per-item hypotheses remain local; only aggregate metrics and hashes are released.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
