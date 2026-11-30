# Dataset audit 0110 — UC Irvine Viet Stories oral histories

Date: 2026-11-30

## Scope

Metadata-only screen of UC Irvine's Viet Stories: Vietnamese American Oral History Project as a possible source of natural spoken Vietnamese with transcripts. No individual oral-history record, transcript, audio, or video was opened, played, or downloaded; no participant or archive staff was contacted.

## Findings

UC Irvine Library reports that more than 220 oral histories are available online, with audio/video recordings and transcripts in English and Vietnamese. A separate collection description reports over 400 oral histories in total, with 221 then online and additional recordings still being processed. These are first-person life-history interviews from Vietnamese Americans in Southern California; individual interviews could provide natural monologue/interviewer speech and a natural utterance domain. The public descriptions do not give a Vietnamese-only count, duration distribution, or stable machine-readable speaker/session manifest.

The [project's About page](https://sites.uci.edu/vaohp/about/) says the resources are available for research and scholarship and requests attribution to Viet Stories/UCI Libraries. It does not explicitly grant permission for automated ASR evaluation, extraction of model test clips, public release of WER/CER, or redistribution of derived audio segments. The [project FAQ](https://sites.uci.edu/vaohp/about/frequently-asked-questions/) describes recorded interviews and narrators choosing materials to make public. Public oral-history access and archival consent do not by themselves establish permission for this distinct computational use. The collection contains identifiable personal narratives, so privacy and minimization need special care even if a subset is technically accessible.

The project makes oral-history transcripts available, but the public metadata reviewed does not report a corpus-wide transcript QA audit, verbatim policy adherence, or alignment quality. Transcript availability alone is not evidence that each transcript is a suitable ASR reference.

## Decision

Viet Stories is a stronger academic lead for natural interview speech than generic web-crawled conversation listings: it has a substantial archive, bilingual transcript coverage, and potentially useful interview-level grouping. It is not cleared as a test set. Before any access or scoring, an appropriately authorized research process would need written confirmation that computational ASR evaluation and aggregate metric publication are allowed, a Vietnamese-language inventory, transcript QA expectations, and an interview-level manifest suitable for a privacy-preserving held-out test. Do not access individual records or contact the archive from this project. Do not use identifiable oral-history material for model decisions without that review.

## Sources

- [UC Irvine Viet Stories project overview and copyright/attribution note](https://sites.uci.edu/vaohp/about/)
- [UCI Libraries announcement: more than 220 oral histories online](https://news.lib.uci.edu/libraries-news/viet-stories-oral-history-project-now-calisphere)
- [2025 collection update: 400+ total, 221 available online, others still processing](https://repositories.cdlib.org/uc/item/82d8d70b)
- [Viet Stories FAQ describing recording and public-release process](https://sites.uci.edu/vaohp/about/frequently-asked-questions/)
