# Model provenance audit 0082 — Gipformer 1.5 training-data disclosure

Date: 2026-11-30

## Question and scope

Check whether the upstream Gipformer 1.5 model card or a derivative model card clarifies pretraining overlap relevant to this project's evaluation results. This is a public-document review only; no model artifact was downloaded or modified.

## Evidence

The [official Gipformer 1.5 model card](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) lists benchmark columns for VIVOS, Common Voice, VLSP-T1, VietMed, FLEURS, ViMD, and other test sets. It does not publish the training mixture, split-level training manifest, or item-level overlap audit. The [upstream GitHub README](https://github.com/ggroup-ai-lab/gipformer) provides the same benchmark list and likewise does not identify the training data.

A separate Hugging Face model, [`nhatminh/gipformer1.5-68M-gip15e6`](https://huggingface.co/nhatminh/gipformer1.5-68M-gip15e6), describes itself as a fine-tune of the official base. Its card says its *own* fine-tuning used a mixture including FLEURS, VietMed, FOSD, and other sources, and warns that some FLEURS/VietMed test sentences occur in that mixture. It also reports a text overlap between about 15% of VIVOS test sentences and FOSD training text for that derivative. These are claims about the derivative's subsequent training and its reported comparisons; they do not establish the official base's training composition or overlap.

## Assessment

The official base's pretraining overlap remains unknown. Its published benchmark list confirms evaluation coverage, not data exclusion. The derivative card is evidence that overlap can occur in later fine-tuning pipelines, but attributing its training data or contamination to the official checkpoint would be unsupported.

For this project, continue to describe FLEURS/VIVOS results as same-corpus or within-corpus diagnostics where applicable. The preregistered candidate 0064 fit used FLEURS train data; the new-speaker VIVOS 0078 cohort reduces speaker reuse within VIVOS but does not establish independence from the model's unknown pretraining. No model decision changes.

## References

- [Official Gipformer 1.5 model card](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
- [Official Gipformer source repository](https://github.com/ggroup-ai-lab/gipformer)
- [Separate gip15e6 derivative model card](https://huggingface.co/nhatminh/gipformer1.5-68M-gip15e6)
