# Research note 0088: internal-LM correction as a decoding-time follow-up

Date: 2026-11-30

## Why revisit decoding

Experiments 0008 and 0064 changed only `joiner.output_linear.bias`; both remain provisional CER-focused tradeoffs. The project has already shown that blank and non-blank output biases interact, and its local traces do not establish a causal mechanism. A separate decoding-time hypothesis is therefore worth recording: some RNN-T domain errors may reflect a mismatch between the model's implicit prediction prior and the target text domain, rather than an acoustic-model defect.

## Literature

Zhou et al. formulate RNN-T language-model integration as combining the acoustic-conditioned RNN-T posterior with an external LM while subtracting an estimate of the RNN-T's internal LM (ILM). Their paper compares density-ratio and neural ILM estimates, including estimates that reuse the prediction/joint network with the encoder contribution removed or replaced by a global representation. The method is a decoding-time correction with fixed base-model parameters; their systematic evaluations are on LibriSpeech and TED-LIUM, not Vietnamese Gipformer. Their derivation also emphasizes that ordinary RNN-T normalizes over labels plus blank, while the ILM is defined over non-blank labels, so a naive token-prior subtraction can change blank behavior unintentionally.

Zeyer et al. likewise report ILM prior correction for an RNN-T transducer, but their architecture has a separate non-blank label distribution, making LM estimation/integration easier than in a standard blank-inclusive Gipformer joiner. Unni et al. describe a different approach, acoustic LOOKAHEAD, to reduce text-prior-driven hallucinations; this requires changing how the prediction representation uses future acoustic context and is not a simple post-training patch for the released model.

## Fit to this repository

An ILM-correction prototype could reuse frozen Gipformer parameters and make no checkpoint change, which would cleanly separate decoding calibration from experiments 0008/0064. The viable first step is a read-only API feasibility check: confirm that the local Icefall/Gipformer decoder exposes per-token non-blank scores and a reliable way to evaluate the prediction/joiner network without acoustic context. Do not approximate the correction by subtracting the existing learned joiner bias; that is not an ILM estimate.

If the API supports it, a small preregistered development sweep would need to:

1. Freeze parent and candidate checkpoints and the inference/runtime versions.
2. Estimate ILM scores with a method justified for this standard blank-inclusive RNN-T, explicitly handle blank and EOS terms, and verify numerical behavior on synthetic logits.
3. Compare uncorrected decoding, a blank/length-reward control, and ILM correction with the same beam, candidate set, and normalization.
4. Freeze scales on a discovery split and evaluate once on untouched speakers; report WER, CER, insertion/deletion/substitution, decode time, and paired speaker-cluster uncertainty.
5. Keep all prior spent official test splits out of tuning and selection. A read-speech-only result would remain narrow evidence and cannot justify a conversational robustness claim.

## Go/no-go

This is a research direction, not an experimental result. The literature supports the mechanism for RNN-T LM integration in other languages/domains, but does not establish that Gipformer's current encoder/prediction/joiner implementation permits a faithful ILM estimate, nor that a suitable untouched target-domain corpus is available. Next code action should be a read-only decoder API inspection only; implement no score changes until the blank handling, LM source, data split, and preregistered comparison are specified.

## References

- Zhou, Zheng, Schlüter, and Ney. 2021. [On Language Model Integration for RNN Transducer based Speech Recognition](https://arxiv.org/abs/2110.06841).
- Zeyer, Merboldt, Michel, Schlüter, and Ney. 2021. [Librispeech Transducer Model with Internal Language Model Prior Correction](https://www.isca-archive.org/interspeech_2021/zeyer21_interspeech.html), Interspeech 2021, doi:10.21437/Interspeech.2021-1510.
- Unni, Mittal, Jyothi, and Sarawagi. 2023. [Improving RNN-Transducers with Acoustic LookAhead](https://www.isca-archive.org/interspeech_2023/unni23_interspeech.html), Interspeech 2023.
- Project history: [`docs/ROADMAP.md`](ROADMAP.md), experiments 0008, 0009, 0010, 0012, 0052, 0064 and analysis 0073.
