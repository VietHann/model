# Dataset audit 0115 — SpeechData.ai Vietnamese conversational speech

Date: 2026-11-30

## Scope

Review of the public Hugging Face dataset card and provider's Vietnamese catalog page only. No sample was requested or accessed, and no vendor contact or purchase was made.

## Findings

The Hugging Face card describes 2,000 hours of spontaneous two-person Vietnamese conversation from 200 native speakers, with one channel per speaker, human-verified time-aligned transcripts, speaker metadata, and signed commercial-use consent. It lists commercial training and evaluation rights. However, the card is metadata only; audio is not hosted there. Its page update says in-stock datasets start at $35/hour, while the Vietnamese card lists $65/hour.

The provider's own Vietnamese page currently says it has no Vietnamese dataset in stock: Vietnamese audio is recorded to order, transcripts are human-produced if ordered, and work begins with a pilot. That page quotes prices from $65/hour. This conflicts with the Hugging Face card's 2,000-hour in-stock description and leaves actual inventory, price, transcript coverage, and the relationship between the listed card and a new custom collection unresolved.

Neither page documents a fixed source/speaker/session manifest, a pre-separated untouched evaluation partition, transcript error-review procedure beyond the general “human-verified” claim, or terms specifically allowing publication of aggregate WER/CER. Speaker metadata and consent claims are promising but need itemized documentation under a written agreement before any evaluation.

## Decision

This is a promising conditional commercial route for a future authorized adult/institutional project, but not a currently cleared corpus. The inventory and pricing conflict and missing independent held-out partition prevent it from passing the evaluation gate. Do not request a sample, contact the provider, or purchase under the current project constraints. If reconsidered later, require written resolution of inventory and price, explicit local ASR and aggregate-metric publication rights, consent/provenance documentation, human transcript QA details, and a frozen speaker/session-held-out partition before any audio or inference.

## Sources

- [SpeechDataAI Vietnamese Conversational Speech dataset card](https://huggingface.co/datasets/SpeechDataAI/vietnamese-conversational-speech)
- [SpeechData.ai Vietnamese speech page](https://www.speechdata.ai/datasets/vietnamese)
