# Dataset audit 0112 — FutureBeeAI conversation corpus license follow-up

Date: 2026-11-30

## Scope

Metadata-only recheck of the FutureBeeAI Vietnamese General Conversation page and its linked standard license. No samples were requested or opened, no purchase was made, and no vendor contact was sent.

## Findings

The [dataset page](https://www.futurebeeai.com/dataset/speech-dataset/general-conversation-vietnamese) describes spontaneous two-speaker Vietnamese conversations, human-verified verbatim speaker-segmented/time-coded transcripts, a double QA pass, 18–70 age coverage, and a commercial license. It still contains conflicting inventory values: the header says 50 speech hours and 70 participants (last updated June 2025), while the detailed sections say 30 hours and 60 speakers, with conversation files ranging 15–60 minutes. It states that free samples require contacting the vendor; none were requested.

The linked [standard data license](https://www.futurebeeai.com/policies/ai-data-license-agreement) permits AI/ML model training, validation, and testing, as well as academic/scientific research, after purchase. It prohibits dataset redistribution and says a separate signed agreement can override its terms. It does not explicitly say whether aggregate WER/CER may be published, and it gives no corpus-specific test manifest or speaker/session cluster allocation. The page's claims are vendor descriptions and have not been independently checked.

## Decision

This is one of the stronger conditional collection leads because the public standard terms expressly include model testing and academic research, and the described speaker age range is adult. It remains uncleared: resolve the conflicting inventory, determine how many independent recording/session clusters exist, identify an untouched speaker/session-held-out evaluation portion, document transcript QA and consent/provenance, and obtain written permission for aggregate metric publication. A licensed test cohort could be created only under an appropriately authorized institutional/adult process and without weakening the project's 60-independent-cluster gate. Do not request samples, purchase, contact the vendor, or access data in this project.

## Sources

- [FutureBeeAI Vietnamese General Conversation dataset page](https://www.futurebeeai.com/dataset/speech-dataset/general-conversation-vietnamese)
- [FutureBeeAI standard Data Usage & Licensing Policy](https://www.futurebeeai.com/policies/ai-data-license-agreement)
- [Earlier screen in `DATASET_AUDIT_0084.md`](DATASET_AUDIT_0084.md)
