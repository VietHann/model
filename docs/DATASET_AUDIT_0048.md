# Dataset source audit 0048: Speech-MASSIVE Vietnamese validation

**Review date:** 2026-11-29  
**Purpose:** Find a directly released, attributed Vietnamese speech source with a human-validated reference and speaker metadata for a frozen, noncommercial evaluation.  
**Handling:** Reviewed the dataset provider's documentation and the Interspeech paper. No dataset files, audio, or row-level content have been downloaded or inspected. No access conditions were accepted.

## Source assessment

The official [Speech-MASSIVE dataset card](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE) declares CC-BY-NC-SA-4.0 and documents public `vi-VN` validation data, a `speaker_id` field, and an `is_validated` field. It reports 2,033 validation rows, 1,978 human-validated rows, 28 speakers and 2.10 hours (the latter counts all rows, including invalid ones). Its paper describes the corpus as recordings of MASSIVE spoken-language-understanding prompts; the audio is therefore prompted read speech rather than spontaneous conversation.

The provider says it separates the test split into a different repository to reduce contamination. That separate test repository currently requires accepting provider conditions, so it is excluded from this work. The public validation split is available in the main repository. The paper reports that some recordings may not perfectly match the source reference, so the preregistered run uses only rows marked `is_validated=true`, without output-based selection.

## Decision and registered experiment

This source is suitable for one frozen, noncommercial validation comparison, subject to the share-alike license and the limits above. Experiment 0048 pins the dataset revision and frozen checkpoint hashes, defines the validated-row selection, requires speaker-cluster bootstrap, prohibits tuning, and limits publication to aggregate results. The test repository and `train_115` split will not be accessed.

Do not describe the result as conversational robustness or a final held-out test. Do not promote candidate 0008 from this validation result. First download and verify the pinned validation files, inspect the prescribed metadata fields, freeze the selected manifest, then run the registered comparison once.

## Sources

- [Speech-MASSIVE official dataset card](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE)
- [Speech-MASSIVE Interspeech 2024 paper](https://www.isca-archive.org/interspeech_2024/lee24i_interspeech.pdf)
- [Separate Speech-MASSIVE test repository and access condition](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test)
- [Experiment 0048 preregistration](../experiments/0048-preregistration-speech-massive-validation-0008.json)
