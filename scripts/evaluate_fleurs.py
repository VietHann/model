#!/usr/bin/env python3
"""Local baseline on the FLEURS vi_vn dev split; never reads the test split."""
import argparse
import csv
import json
import re
import string
import sys
import time
from pathlib import Path

from jiwer import cer, process_words


def normalize(text: str) -> str:
    # Report a transparent case/punctuation normalization. Digits are preserved;
    # number-to-spoken normalization could mask numeric recognition errors.
    table = str.maketrans("", "", string.punctuation + "“”‘’…–—")
    return re.sub(r"\s+", " ", text.lower().translate(table)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", type=Path, default=Path("datasets/fleurs_vi/dev"))
    ap.add_argument("--model-dir", type=Path, default=Path("gipformer1.5-68M-rnnt"))
    ap.add_argument("--precision", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--decoder", choices=["greedy_search", "modified_beam_search"], default="greedy_search")
    ap.add_argument("--beam-size", type=int, default=4)
    ap.add_argument("--provider", choices=["cpu", "cuda"], default="cuda",
                    help="ONNX Runtime execution provider (defaults to CUDA when available)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output", type=Path, default=Path("reports/fleurs-dev-baseline.json"))
    args = ap.parse_args()
    sys.path.insert(0, str(Path("upstream/gipformer").resolve()))
    from infer_onnx import create_recognizer, load_model, read_audio

    # --model-dir uses names selected by precision.
    import infer_onnx
    infer_onnx.ONNX_FILES["int8"] = {k: v.replace(".onnx", ".int8.onnx") for k, v in infer_onnx.ONNX_FILES["fp32"].items()}
    paths = load_model(args.precision, model_dir=str(args.model_dir.resolve()))
    recognizer = create_recognizer(paths, num_threads=2, decoding_method=args.decoder, provider=args.provider)
    tsv = args.split_dir / "dev.tsv"
    audio_root = args.split_dir / "audio" / "dev"
    rows = []
    with tsv.open(encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            if len(r) >= 7:
                rows.append({"speaker_id": r[0], "filename": r[1], "reference": r[2], "duration_samples": int(r[5]), "gender": r[6]})
    if args.limit:
        rows = rows[:args.limit]
    result_rows = []
    total_audio = total_elapsed = total_decode_only = 0.0
    for i, row in enumerate(rows, 1):
        path = audio_root / row["filename"]
        samples, sr = read_audio(str(path))
        start = time.perf_counter()
        stream = recognizer.create_stream()
        stream.accept_waveform(sr, samples)
        decode_start = time.perf_counter()
        recognizer.decode_streams([stream])
        decode_elapsed = time.perf_counter() - decode_start
        elapsed = time.perf_counter() - start
        hyp = stream.result.text.strip()
        row.update({"hypothesis": hyp, "elapsed_seconds": elapsed, "decode_only_seconds": decode_elapsed, "audio_seconds": len(samples) / sr})
        result_rows.append(row)
        total_audio += len(samples) / sr
        total_elapsed += elapsed
        total_decode_only += decode_elapsed
        if i % 50 == 0 or i == len(rows):
            print(f"decoded {i}/{len(rows)}")

    refs = [normalize(r["reference"]) for r in result_rows]
    hyps = [normalize(r["hypothesis"]) for r in result_rows]
    words = process_words(refs, hyps)
    raw_words = process_words([r["reference"] for r in result_rows], [r["hypothesis"] for r in result_rows])
    summary = {
        "dataset": "google/fleurs vi_vn dev",
        "license": "CC-BY-4.0 (dataset card)",
        "split": "dev only; official test not accessed",
        "normalization": "lowercase, strip punctuation, collapse whitespace; digits preserved",
        "word_unit_note": "Whitespace token WER in Vietnamese approximates syllable error rate; also report CER.",
        "model_precision": args.precision,
        "decoder": args.decoder,
        "provider": args.provider,
        "beam_size": args.beam_size if args.decoder == "modified_beam_search" else None,
        "examples": len(result_rows),
        "WER": words.wer,
        "CER": cer(refs, hyps),
        "WER_raw": raw_words.wer,
        "CER_raw": cer([r["reference"] for r in result_rows], [r["hypothesis"] for r in result_rows]),
        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,
        "audio_seconds": total_audio,
        "inference_seconds_end_to_end": total_elapsed,
        "decode_only_seconds": total_decode_only,
        "RTF": total_elapsed / total_audio if total_audio else None,
        "items": result_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "items"}, ensure_ascii=False, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
