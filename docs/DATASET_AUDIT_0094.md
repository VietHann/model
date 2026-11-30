# Dataset audit 0094: ViMedCSS medical code-switching speech

Date: 2026-11-30  
Status: promising ASR stress-test lead; not cleared as an independent conversational cohort

## Findings

The [LREC 2026 paper](https://arxiv.org/abs/2602.12911) describes ViMedCSS as Vietnamese medical speech with English and other code-switched terms. It was curated from more than 13,000 public-platform medical videos; over 700 hours were processed and the paper reports a 34.57-hour final corpus. The [Hugging Face card](https://huggingface.co/datasets/tensorxt/ViMedCSS) exposes audio, transcripts, source-video links, and train/validation/test/hard splits. Its card totals 32.64 hours across 15,818 rows, which differs from the paper's 34.57-hour total and should be reconciled before relying on counts.

The Hub lists CC BY 4.0 in dataset metadata, but its card says the source material comes from YouTube for research purposes and asks users to verify rights for their use. The paper's ethics statement likewise says the extracted YouTube content is used for research. The repository file listing contains metadata CSVs and audio Parquet shards but no separate license file. The release therefore does not establish how the declared license applies to all underlying source recordings or to the medical lexicon used during construction. Do not assume the metadata tag resolves those source-rights questions.

The paper reports a two-annotator review of 500 utterances, with Cohen's kappa of 0.65 for the reviewed transcription/code-switch labels. It also reports manual alignment checks. This is useful quality evidence, but it does not establish uniformly verified references for every test row. The card's field list includes transcript, topic, source video, and segment times, but no stable speaker ID. The paper says its ordinary splits preserve speaker and topic diversity, but does not say speakers or source videos are disjoint across train, validation, and test. The dedicated hard split is designed for rare code-switched terms, not unseen speakers.

### Follow-up: benchmark exposure

The paper's test results expose the 1,615-utterance Test split and 658-utterance Hard split, reporting WER, CER, code-switched-term WER, and non-code-switched WER for seven ASR systems. It also reports multiple fine-tuning and contextualization results on those same splits. The published test and hard references are therefore already used for model comparison and adaptation research, and should not be treated as untouched evidence in this project. This reinforces audit 0094's existing exclusion; it does not change the source-rights or split-independence questions.

This project already spent the official VietMed test split in experiment 0035. ViMedCSS is also built from online medical video, and the retained VietMed manifest does not contain original video IDs. Exact source overlap therefore cannot currently be ruled out. ViMedCSS is medical/code-switch speech; its card does not establish that examples are multi-party conversation, so it does not fill the project's conversational-speech gap.

## Decision

Keep ViMedCSS as a high-value candidate for a future medical/code-switching diagnostic, not as an independent conversation result. Before any audio use, resolve the license/source-rights basis with the publisher, obtain reliable speaker and source-video group identifiers, confirm split construction and overlap against the spent VietMed test, and reconcile the reported corpus totals. If later cleared, preregister a narrow code-switching evaluation and keep it separate from conversational/noisy claims.

This review used the paper, Hub card, and repository file listing only. No audio shards or metadata CSVs were downloaded, no access request was sent, and no inference was run.

## Sources

- Nguyen et al., [ViMedCSS: A Vietnamese Medical Code-Switching Speech Dataset & Benchmark](https://arxiv.org/abs/2602.12911), LREC 2026.
- [ViMedCSS Hub card and file listing](https://huggingface.co/datasets/tensorxt/ViMedCSS).
- Project's spent VietMed test protocol: [`0035-preregistration-vietmed-test-0008.json`](../experiments/0035-preregistration-vietmed-test-0008.json).
