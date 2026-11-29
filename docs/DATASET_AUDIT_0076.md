# Dataset audit 0076: DNU-ViSpeech v1.1 training-label coverage

## Question

Can the current public DNU-ViSpeech release support a small adaptation experiment whose checkpoint can be selected against its validation split?

## Pinned source and scope

- Dataset: [`TrangLe2108/DNU-ViSpeech`](https://huggingface.co/datasets/TrangLe2108/DNU-ViSpeech)
- Repository revision inspected: `33b2a469901cb71b243403254d3cfef25170526c` (2026-10-05)
- License shown by the release: CC BY-NC 4.0; the source card says commercial use is prohibited.
- Scope: public `train/metadata.csv` and `validation/metadata.csv` only. No audio or test-split data were downloaded, opened, or evaluated.
- Metadata SHA-256: train `fb35ce404152acf0f47748cc6747ec9c6fee2997e5210742552105d1867d89c4`; validation `b32afb02d5e0539ce8e8322ed3ca6c633a1cc22e098847c4386a7b0bfd0f9157`.

## Findings

| Split | Rows | `verification_level=verified` | `verification_level=reviewed` | `verification_level=none` | Other relevant fields |
|---|---:|---:|---:|---:|---|
| Train | 22,616 | 175 | 179 | 22,262 | 60 `human_corrected`; remaining 22,556 `prompt_confirmed` |
| Validation | 5,109 | 1 | 0 | 5,108 | All 5,109 `prompt_confirmed`, `accepted`, and `passed` |

Only 354 of 22,616 training rows (1.57%) are marked reviewed or verified. The validation split has one verified row (0.02%); the other 5,108 are not marked as utterance-level reviewed or verified. These figures are computed directly from the pinned public metadata; they do not independently establish transcript correctness.

The current dataset card authorizes the public release, describes written participant consent, and recommends train-only fitting with validation for checkpoint selection and test-only final evaluation. It also explicitly warns that training verification depth varies. The official test split is already spent in prior project work and must not be reused for this candidate.

## Decision

Do not start a DNU fine-tuning experiment from this release under the current evidence plan. Although the card permits research use, its available validation labels have almost no utterance-level verification coverage, making checkpoint selection too weak for a meaningful accuracy claim. Restricting training to reviewed/verified rows would leave only 354 training examples and would not fix the validation limitation.

No audio was downloaded, no inference or training was run, and no model weights changed. The dataset remains a possible source for a clearly labeled exploratory read-speech adaptation study if a more strongly reviewed validation set becomes available. Any such study must retain the CC BY-NC attribution and must not use the spent test split.

## References

- [Official dataset card](https://huggingface.co/datasets/TrangLe2108/DNU-ViSpeech), sections “Train/Validation/Test Protocol”, “Transcription Procedure”, “Ethics and Consent”, and “Licensing”.
- Pinned raw metadata: [`train/metadata.csv`](https://huggingface.co/datasets/TrangLe2108/DNU-ViSpeech/resolve/33b2a469901cb71b243403254d3cfef25170526c/data/train/metadata.csv) and [`validation/metadata.csv`](https://huggingface.co/datasets/TrangLe2108/DNU-ViSpeech/resolve/33b2a469901cb71b243403254d3cfef25170526c/data/validation/metadata.csv).
