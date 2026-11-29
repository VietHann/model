# Dataset source audit 0066: G-Group AI Lab domain test sets

**Review date:** 2026-11-29

**Purpose:** Check whether the recently surfaced technology, education, finance, and public-administration speech benchmarks can provide independent evaluation for Gipformer candidate 0064.

**Handling:** Reviewed the public dataset cards/viewer metadata and the public Gipformer 1.5 model card only. No dataset audio was downloaded or played, no access agreement was accepted, and no contact or access request was made.

## Public releases

All four releases expose a single `test` split and carry a CC BY-NC 4.0 badge/card statement:

| Dataset | Items | Card description |
|---|---:|---|
| `g-group-ai-lab/vi-asr-tech-test` | 508 | Technology speech, including consumer-electronics reviews, software tutorials, programming, and IT walkthroughs |
| `g-group-ai-lab/vi-asr-edu-test` | 495 | Education speech, including exam, university, and training topics |
| `g-group-ai-lab/vi-asr-finance-test` | 529 | Finance speech, including markets, trading, banking, and crypto |
| `g-group-ai-lab/vi-asr-pubadmin-test` | 515 | Public-administration speech, including procedures and civil records |

The public cards describe short real-world Vietnamese clips, expose audio and reference text, and show no train/validation split. Their listed fields are utterance ID, audio, text, and duration. The documentation reviewed does not describe how speakers or source recordings were separated, how references were human-verified, or the source-media rights and consent basis. Speaker IDs are not among the listed fields, so speaker-cluster uncertainty cannot be estimated from the documented release.

## Relationship to Gipformer

The Gipformer 1.5 model card names all four releases as public benchmarks, provides WER scores for them, and claims the model has the best WER on each. The model and these dataset releases are published by the same G-Group AI Lab organization. This establishes that the benchmark scores were part of the model's public evaluation record; it does **not** prove that the audio was used for training or that the test sets were otherwise leaked. It does mean these sets are not independent confirmation of the base model's advertised benchmark performance, and the public documentation does not provide enough provenance to rule out selection or source overlap.

## Decision

Do not register these sets as independent candidate-confirmation evidence now. The CC BY-NC 4.0 statements alone do not resolve the missing source-media/consent provenance, reference-verification method, or speaker/source-held-out design. Their small single test splits and absent speaker IDs also limit uncertainty analysis. If the provenance and annotation protocol are documented later, they may support a separately preregistered **narrow domain diagnostic**; they must not be described as broad natural-speech evidence or pooled as independent speakers.

No data were downloaded, no audio was played, and no model inference or tuning occurred. Candidate 0064 remains provisional; the original checkpoint remains the default. See `docs/ROADMAP.md` for the next research direction.

## Sources

- [G-Group technology test card](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-tech-test)
- [G-Group education test card](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-edu-test)
- [G-Group finance test card](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-finance-test)
- [G-Group public-administration test card](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-pubadmin-test)
- [Gipformer 1.5 model card and benchmark table](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
