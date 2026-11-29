# Dataset source audit 0057: Tatoeba Vietnamese audio availability

**Review date:** 2026-11-29  
**Purpose:** Resolve whether Tatoeba offers a usable licensed Vietnamese audio cohort and whether contributor metadata supports speaker grouping.  
**Handling:** Queried Tatoeba's public read API and downloaded only its public audio metadata export to `/tmp` for schema inspection. No audio files, sentence text exports, or user-level metadata were retained in the repository; no inference was run.

## Findings

- The public sentence API reports 33,334 Vietnamese (`vie`) sentences. The same endpoint reports **0** when filtered to `lang=vie&has_audio=yes`. A control query for English returns audio-bearing sentences, so the filter is functioning for at least one language.
- Tatoeba's audio search endpoint is explicitly under `/unstable/`; querying it with `lang=vie` also returned zero recordings. Treat this as an observed API result, not proof that no Vietnamese recordings exist.
- The current official `sentences_with_audio.tar.bz2` export is a compact TSV with sentence ID, audio ID, contributor username, license, and attribution URL. It does not include sentence language. Linking it to language would require another complete data source or per-sentence lookup; the much larger sentence exports were not downloaded.
- Tatoeba documentation describes audio contributors recording and submitting audio, which supports treating the contributor as the recording contributor. It does not guarantee for every legacy/imported record that the contributor is the voice speaker. Even if a Vietnamese cohort is found, contributor-based grouping would need record-level validation before making a speaker-disjoint claim.
- Tatoeba says each audio's license is selected by its contributor, and a blank license does not permit reuse outside Tatoeba. Any later use would need to filter each recording by its own license and preserve its required attribution.

## Decision

Do not register a Tatoeba experiment yet. The API currently exposes no Vietnamese audio-bearing sentences, and the public audio export alone cannot map recordings to Vietnamese. The unstable endpoint and lack of record-level speaker confirmation leave both sample availability and a speaker-independent design unresolved. No audio was downloaded or reused.

This audit supersedes the earlier assumption that only license/speaker provenance remained unknown: the current API observation adds a zero-count result, but does not resolve availability because the audio endpoint is unstable and the metadata export is not language-indexed.

## Sources

- [Tatoeba sentence search API](https://api.tatoeba.org/openapi.json)
- [Tatoeba audio search API](https://api.tatoeba.org/openapi.json)
- [Tatoeba official downloads and per-audio license notes](https://tatoeba.org/en/downloads)
- [Tatoeba audio contribution instructions](https://en.wiki.tatoeba.org/articles/show/contribute-audio2)
