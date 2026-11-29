#!/usr/bin/env python3
"""Explain paired ASR candidate changes at utterance and edit-span level."""
import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from vietnormalizer import VietnameseTextProcessor


def norm(text, spoken, processor):
    if spoken:
        text = processor.process_vietnamese_text(text)
    text = text.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))
    return re.sub(r"\s+", " ", text).strip()


def char_spans(ref, hyp):
    out = []
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(ref, hyp):
        if tag != "equal":
            out.append({"op": tag, "ref": ref[i1:i2], "hyp": hyp[j1:j2]})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--spoken-numbers", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    x, y = json.loads(a.baseline.read_text()), json.loads(a.candidate.read_text())
    if len(x["items"]) != len(y["items"]):
        raise ValueError("sample counts differ")
    processor = VietnameseTextProcessor() if a.spoken_numbers else None
    rows = []
    categories = Counter()
    ref_tokens = Counter()
    for bx, cy in zip(x["items"], y["items"]):
        if bx["filename"] != cy["filename"] or bx["speaker_id"] != cy["speaker_id"]:
            raise ValueError("item IDs or speaker IDs differ")
        r = norm(bx["reference"], a.spoken_numbers, processor)
        hb = norm(bx["hypothesis"], a.spoken_numbers, processor)
        hc = norm(cy["hypothesis"], a.spoken_numbers, processor)
        wb, wc = Levenshtein.distance(r.split(), hb.split()), Levenshtein.distance(r.split(), hc.split())
        cb, cc = Levenshtein.distance(r, hb), Levenshtein.distance(r, hc)
        dw, dc = wc - wb, cc - cb
        if dw < 0 and dc < 0: cat = "WER_and_CER_better"
        elif dw < 0 and dc == 0: cat = "WER_only_better"
        elif dw == 0 and dc < 0: cat = "CER_only_better"
        elif dw == 0 and dc == 0: cat = "unchanged"
        elif dw > 0 and dc > 0: cat = "WER_and_CER_worse"
        elif dw > 0 and dc == 0: cat = "WER_only_worse"
        elif dw == 0 and dc > 0: cat = "CER_only_worse"
        else: cat = "mixed"
        categories[cat] += 1
        if dw or dc:
            rows.append({
                "filename": bx["filename"], "speaker_id": bx["speaker_id"],
                "reference": bx["reference"], "baseline": bx["hypothesis"], "candidate": cy["hypothesis"],
                "baseline_word_errors": wb, "candidate_word_errors": wc, "delta_word_errors": dw,
                "baseline_char_errors": cb, "candidate_char_errors": cc, "delta_char_errors": dc,
                "character_edits_baseline": char_spans(r, hb), "character_edits_candidate": char_spans(r, hc),
                "category": cat,
            })
            if cat in ("CER_only_better", "WER_and_CER_better", "WER_only_better"):
                ref_tokens.update(r.split())
    out = {
        "baseline": str(a.baseline), "candidate": str(a.candidate),
        "normalization": "spoken-number-proxy" if a.spoken_numbers else "digit-preserving",
        "examples": len(x["items"]), "changed_error_utterances": len(rows),
        "utterance_categories": dict(categories),
        "rows": sorted(rows, key=lambda q: (q["delta_char_errors"], q["delta_word_errors"])),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=2))
    print("Saved", a.output)


if __name__ == "__main__":
    main()
