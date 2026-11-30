# Dataset audit 0085: Mozilla Common Voice spontaneous Vietnamese check

Date: 2026-11-30

## Question

Does Mozilla Data Collective currently provide an openly licensed spontaneous-speech ASR dataset in Vietnamese that could extend this project's read-speech evidence?

## Method

Checked Mozilla's current Common Voice dataset catalog and its dataset documentation. No dataset archive was downloaded.

## Findings

The official catalog lists Common Voice Scripted Speech 27.0 for Vietnamese under CC0-1.0. It does not list a Vietnamese locale among the current Common Voice Spontaneous Speech 5.0 entries. The spontaneous entries shown are for other locales (including Chinese, Sabah Malay, Scots, Sena, and others). The official documentation says the scripted and spontaneous archives are distributed through Mozilla Data Collective and that Common Voice language datasets are CC0.

Thus Vietnamese Common Voice remains a potentially useful scripted-speech resource, but this catalog check does not identify a new spontaneous/conversational Vietnamese cohort. The scripted release is not independent conversational evidence and should not be represented as such. Existing Common Voice evaluations are already in the project benchmark; do not treat the current release as a new untouched split without checking release lineage, speaker overlap, and prior use.

## Decision

Close this lead for natural-speech evaluation at present. No data were downloaded and no model evaluation was run. Continue looking for a directly authorized Vietnamese conversational/noisy cohort with human-checked references and defensible speaker/source groups. The parent checkpoint remains default; candidate 0064 remains provisional.

## Sources

- Mozilla Common Voice dataset catalog: https://commonvoice.mozilla.org/vi/datasets
- Common Voice dataset documentation: https://common-voice.github.io/common-voice-docs/en/datasets/
