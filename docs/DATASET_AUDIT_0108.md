# Dataset audit 0108 — VLSP 2026 ASR coverage and DataTang conversational speech

Date: 2026-11-30

## Scope

Metadata-only check of the official VLSP 2026 campaign listing and a newly surfaced 500-hour Vietnamese conversational speech listing from DataTang/Nexdata. No audio or transcript files were opened, streamed, or downloaded; no samples were requested and no vendor was contacted.

## Findings

### VLSP 2026

The [official campaign page](https://vlsp.org.vn/node/208) lists eight shared tasks: edge-device speaker recognition, conversational non-verbal TTS, speech quality assessment, and five text tasks. It does not list an ASR shared task. The [ViNV-TTS task description](https://vlsp.org.vn/node/210) says its corpus is built from podcasts and talk shows using an automated construction pipeline, with short multi-speaker segments, transcripts containing non-verbal tags, and speaker IDs. It has public Train/Dev and Public Test portions plus a held-out Private Test, but the public test is part of an announced task and should be treated as benchmark-exposed. The page does not publish corpus duration, item/speaker counts, source-specific rights for independent ASR scoring, or transcript QA beyond the described construction. This is a potentially useful source for TTS/non-verbal research, not a fresh independent ASR benchmark at present.

### DataTang/Nexdata 500-hour Vietnamese conversational speech

The [Nexdata GitHub README](https://github.com/Nexdata-AI/500-Hours-Vietnamese-Conversational-Speech-Data-by-Mobile-Phone) describes about 500 hours of face-to-face free discussion among about 750 Vietnamese speakers, manually transcribed, with speaker identification and gender annotation. It specifies mobile-phone recording at 16 kHz mono in quiet indoor rooms and labels the license “Commercial License.” The public description does not provide a versioned train/dev/test manifest, counts of independent sessions or conversation pairs, held-out speaker/source rules, transcript QA protocol beyond the broad “high accuracy” and “95% accuracy rate” claims, or permission to publish aggregate WER/CER. The advertised commercial license means public reproducibility cannot be assumed.

## Decision

Neither source clears the independent evaluation gate. VLSP 2026 has no ASR shared task in its published lineup; ViNV-TTS is a benchmark-exposed TTS source with public test data and unresolved rights/QA detail for independent ASR evaluation. DataTang/Nexdata is a stronger metadata lead for naturally conversational speech and speaker clustering, but its commercial terms, quiet recording conditions, unspecified split design, and unsubstantiated transcript accuracy leave it uncleared. Do not acquire, score, or report results on either source without appropriate written terms and a source/speaker/session-level manifest. Continue seeking a versioned, explicitly licensed, independently held-out corpus with human-checked references.

## Sources

- [VLSP 2026 official shared-task list](https://vlsp.org.vn/node/208)
- [VLSP 2026 ViNV-TTS task and dataset description](https://vlsp.org.vn/node/210)
- [DataTang/Nexdata 500-hour Vietnamese conversational speech README](https://github.com/Nexdata-AI/500-Hours-Vietnamese-Conversational-Speech-Data-by-Mobile-Phone)
