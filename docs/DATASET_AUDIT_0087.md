# Dataset audit 0087: VLSP 2026 ViNV-TTS conversational corpus

Date: 2026-11-30

## Question

Does the new VLSP 2026 ViNV-TTS shared-task corpus provide an independently usable natural Vietnamese speech set for a frozen ASR diagnostic?

## Findings

The official VLSP task page describes a multi-speaker corpus built from Vietnamese conversational sources such as podcasts and talk shows. It says the data are segmented into utterances with transcripts, speaker IDs, and inline tags for laughter, breathing, sniffing, and throat-clearing. The page describes public train/dev and public-test portions, plus a held-out private test for the TTS shared task.

This is a strong technical fit for studying spontaneous speech and non-verbal events, but the task page does not state a dataset license, source-media permissions, or whether an external ASR evaluation and publication of aggregate results are allowed. The source content comes from podcasts/talk shows and is described as being assembled by an automated pipeline; that description alone does not establish reuse rights. The challenge rules about external data govern participating systems and do not grant rights to this corpus. Do not use its private test; do not access or evaluate any portion until VLSP confirms the applicable dataset agreement and permissions for this project's intended use.

The corpus is also not a pristine independent sample merely because it is new: podcast and talk-show sources may overlap with prior training data or benchmarks. A public participant implementation describes setup as requiring an HF token with read access to the model/data repositories, and a released participant model card says the ViNV-TTS task data are not redistributed with the model. This corroborates that the task page is not itself an unrestricted dataset download or reuse grant. If authorized access is later granted, first request source-level metadata, split definitions, speaker grouping, transcript provenance, and any overlap exclusions. Then preregister a one-time frozen parent/candidate comparison on an allowed split, excluding the contest private test.

## Decision

Add ViNV-TTS as a high-priority permission/provenance lead, not as a cleared benchmark. No registration, access request, download, or inference was performed. The parent checkpoint remains default and candidate 0064 remains provisional.

## Primary reference

- Official VLSP task page: https://vlsp.org.vn/node/210
- VLSP general resource access instructions: https://vlsp.org.vn/vi/resources
- Participant implementation documenting gated data setup: https://github.com/AndrewNgo-ini/vlsp2026-vinvtts-witake
- Participant model card stating task data are not redistributed: https://huggingface.co/trinhtrantran122/Higgs-TTS-3-4b-ViNV-LoRA-B12
