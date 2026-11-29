# Dataset source audit 0050: NIDiT multi-dialect read speech and UniData telephone speech

**Review date:** 2026-11-29  
**Purpose:** Check two newly surfaced Vietnamese audio leads for independent evaluation.  
**Handling:** Reviewed public provider pages and repository documentation only. No gated terms were accepted, no contact was sent, no audio or transcript files were downloaded, and no inference was run.

## Candidate screening

| Source | Evidence of fit | Unresolved access/evaluation conditions | Decision |
|---|---|---|---|
| NIDiT multi-dialect Vietnamese read speech | The official Vietnamese dataset page describes 420 hours of volunteer read speech from three regions, with transcripts, WAV/FLAC/TSV files, gender/age/region balance, automated audio checks, transcript comparison, and a stated filtering step for noisy recordings. It lists version 2.0 and a data-handling agreement. | Access is conditional and the terms are not publicly specified on the catalog page. Public documentation does not give row-level speaker IDs, split construction, a held-out test protocol, exact license/retention rules, or whether agreement permits local evaluation and aggregate publication. The English catalog currently says its example entries are illustrative, while the Vietnamese record is specific; rely on the latter only as a catalog description, not proof of access rights. | Strongest new lead so far, but do not download or request access under this project. Reconsider only with an authorized route and written terms that permit the proposed use, plus a versioned speaker-disjoint evaluation subset and transcript provenance. |
| UniData Vietnamese telephone speech | The public repository describes 10+ hours of telephone dialogue and 20+ speakers, which could suit conversational/noisy evaluation. | Full access is offered through a sales contact, with no explicit license or public evaluation split. Its README contradicts itself by calling the audio both Vietnamese and Slovenian. The described labels are only ID, language, format, and minutes; no transcript/reference field is documented. | Not usable as a public ASR evaluation source. Do not contact or purchase; reconsider only if a noncommercial research license, verified Vietnamese references, source consent, and speaker-disjoint test are explicitly documented. |

## Conclusion and next action

NIDiT could provide the most promising multi-dialect read-speech lead found in this audit series, but the dataset is access-controlled and the public listing does not provide the terms or test metadata needed to register an experiment. Do not treat a catalog description as permission. Keep it as a future lead; maintain the current rule that no additional dataset is accessed unless rights, references, split design, and speaker provenance are explicit. UniData remains a commercial lead with unresolved language and transcript documentation.

## Sources

- [NIDiT Vietnamese dataset record](https://nidit.gov.vn/du-lieu-ai/danh-muc/bo-du-lieu-tieng-noi-doc-van-ban-tieng-viet-da-vung-mien)
- [NIDiT English data catalog](https://nidit.gov.vn/en/data)
- [UniData public repository and README](https://github.com/UniData-NLP/vietnamese-speech-recognition)
