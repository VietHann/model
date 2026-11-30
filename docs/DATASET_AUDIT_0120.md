# Dataset follow-up audit 0120 — VN-SpeechMix for ASR evaluation

Date: 2026-11-30

## Scope

Metadata-only review of the public VN-SpeechMix toolkit documentation, ViMD paper record, and ViMD license metadata. No audio was downloaded or rendered, no gated VN-SpeechMix metadata was accessed, and no access was requested.

## Findings

VN-SpeechMix is a two-speaker speech-separation benchmark, not a documented ASR benchmark. Its toolkit describes 26,000 fully overlapped mixtures (113.26 hours), derived from 17,401 ViMD utterances and 12,048 speakers. It provides source references for separation and checks mixture/reference additivity, but the public documentation reviewed does not establish human-verified transcript references or an ASR scoring protocol.

The published splits contain 18,000 train, 3,000 validation, and 5,000 test mixtures. The toolkit documents maximum utterance reuse of 3/8/12 by split and reports 15 repeated unordered source pairs, including nine in test. It says its validator checks speaker and utterance leakage, but the public summary does not give enough detail to establish a source- and speaker-disjoint test. Regardless, the source corpus is ViMD, already used in this project's experiments, so VN-SpeechMix cannot serve as fresh independent evidence for the current model comparison.

VN-SpeechMix metadata/code are described as CC BY-NC 4.0; the underlying ViMD is CC BY-NC-ND 4.0. The toolkit itself says users remain responsible for complying with ViMD terms and any additional authorization. Its metadata release is gated. These conditions do not clear creation or use of derived mixtures for this project's evaluation.

## Decision

Do not access or score VN-SpeechMix under the current evaluation protocol. It may be a useful separation diagnostic in an appropriately authorized study, but it does not meet the fresh ASR-test gate: it is derived from a spent source corpus, is designed for separation, and public documentation does not verify eligible human ASR references or permission for this use. No model inference was run.

## Sources

- [VN-SpeechMix toolkit and reproducibility documentation](https://github.com/quocnhut134/VN-SpeechMix)
- [VN-SpeechMix gated metadata release](https://huggingface.co/datasets/pervasiveaidataresearchlab2025/VN-SpeechMix_Dataset)
- [ViMD paper](https://arxiv.org/abs/2410.03458)
- [ViMD dataset card and license metadata](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset)
- [Experiment 0039 and ViMD test status](../experiments/0039-conversation-corpus-evaluation-protocol-draft.md)
