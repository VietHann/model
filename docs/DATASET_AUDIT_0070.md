# Dataset source audit 0070: phone-call and news speech benchmarks

**Review date:** 2026-11-29  
**Scope:** Public cards, papers, and repository documentation only. No access request, agreement acceptance, or audio download was made.

| Source | Public evidence | Assessment |
|---|---|---|
| `sierra-research/mu-bench` (μ-Bench) | The paper and project describe 4,270 utterances across five locales from 250 real phone calls; Vietnamese contributes 975 utterances. Human annotators provide word-level caller transcripts. Conversation IDs support conversation-level resampling. The audio is behind an access gate. Its card lists CC BY-NC 4.0 but also requires testing-only use, forbids redistribution, and requires secure deletion at completion or within 10 days. | Strong technical fit for a narrow real-phone-speech diagnostic, especially for names and other high-impact fields. Access is gated with additional conditions and the source does not provide an ungated evaluation route. Do not request or accept the terms in this project; no audio or transcripts were accessed. |
| ViASR (Nguyen et al., PACLIC 2023) | The paper describes 4,276 transcribed chunks totaling about 32 hours, collected from Vietnamese news videos and spanning three geographic regions. A current secondary catalog says the dataset is available by request. | Potential news-domain data, but an open, pinned release, terms for underlying video audio, source/speaker grouping, and test split details were not established from the public materials. Do not contact the authors or access a gated/request-only release. |

μ-Bench would be useful for a future frozen-model diagnostic only if access is provided under terms that an appropriately authorized researcher can accept and comply with. Its single public split and conversation-level clusters would not support claims about speaker-held-out generalization. ViASR would need a directly accessible, clearly authorized release and sufficient provenance before it could be considered.

No candidate was evaluated and no weights changed. See audits 0041 and 0069 for related gated sources. Continue searching for an ungated release with clear rights, human-checked references, and source/speaker grouping.

## Sources

- [μ-Bench paper](https://arxiv.org/abs/2609.32082)
- [μ-Bench dataset card and access terms](https://huggingface.co/datasets/sierra-research/mu-bench)
- [μ-Bench project page](https://research.sierra.ai/mubench/)
- [ViASR paper](https://aclanthology.org/2023.paclic-1.38/)
- [ViASR paper PDF](https://aclanthology.org/2023.paclic-1.38.pdf)
- [Vietnamese ASR dataset catalog](https://github.com/lienlt10/awesome-vietnamese-speech-datasets)
