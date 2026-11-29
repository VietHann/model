#!/usr/bin/env python3
"""Rescore saved ASR outputs with an additional Vietnamese spoken-number view.

The original digit-preserving normalization is kept alongside this alternate view.
This is a diagnostic metric, not the model authors' unpublished benchmark code.
"""
import argparse
import json
import re
import string
from pathlib import Path

from jiwer import cer, process_words
from vietnormalizer import VietnameseTextProcessor
import vietnormalizer


def base_norm(text: str) -> str:
    table = str.maketrans("", "", string.punctuation + "“”‘’…–—")
    return re.sub(r"\s+", " ", text.lower().translate(table)).strip()


def score(refs, hyps):
    w = process_words(refs, hyps)
    return {
        "WER": w.wer,
        "CER": cer(refs, hyps),
        "substitutions": w.substitutions,
        "deletions": w.deletions,
        "insertions": w.insertions,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/spoken-number-rescore.json"))
    a = p.parse_args()
    run = json.loads(a.run.read_text(encoding="utf-8"))
    processor = VietnameseTextProcessor()
    items = run["items"]
    refs_digit = [base_norm(x["reference"]) for x in items]
    hyps_digit = [base_norm(x["hypothesis"]) for x in items]

    # The author's model card reports number-to-spoken normalization. The
    # Vietnamese processor is a public rule-based proxy; we retain the exact
    # outputs so linguistic edge cases can be audited.
    refs_spoken = [base_norm(processor.process_vietnamese_text(x["reference"])) for x in items]
    hyps_spoken = [base_norm(processor.process_vietnamese_text(x["hypothesis"])) for x in items]
    has_digits = [bool(re.search(r"\d", x["reference"]) or re.search(r"\d", x["hypothesis"])) for x in items]
    digit_examples = sum(has_digits)
    def slice_metrics(mask, refs, hyps):
        if not any(mask):
            return None
        return score([r for r, keep in zip(refs, mask) if keep], [h for h, keep in zip(hyps, mask) if keep])
    out = {
        "source_run": str(a.run),
        "dataset": run.get("dataset"),
        "examples": len(items),
        "number_bearing_examples": digit_examples,
        "normalizer": "vietnormalizer==0.2.3 VietnameseTextProcessor.process_vietnamese_text; then lowercase, strip punctuation, collapse whitespace",
        "normalizer_scope": "secondary diagnostic proxy only; expands number/date/time/currency/unit forms and may make pronunciation choices; original metric retained",
        "original_digit_preserving": score(refs_digit, hyps_digit),
        "spoken_number_proxy": score(refs_spoken, hyps_spoken),
        "spoken_number_proxy_slices": {
            "number_bearing_utterances": {"examples": digit_examples, **(slice_metrics(has_digits, refs_spoken, hyps_spoken) or {})},
            "utterances_without_digit_strings": {"examples": len(items) - digit_examples, **(slice_metrics([not x for x in has_digits], refs_spoken, hyps_spoken) or {})},
        },
        "items": [
            {
                "filename": x.get("filename"),
                "speaker_id": x.get("speaker_id"),
                "reference": x["reference"],
                "hypothesis": x["hypothesis"],
                "reference_spoken_proxy": r,
                "hypothesis_spoken_proxy": h,
            }
            for x, r, h in zip(items, refs_spoken, hyps_spoken)
        ],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, ensure_ascii=False, indent=2))
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
