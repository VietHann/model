# Candidate 0013 — VIVOS last-stack and joiner fine-tune

This is an experimental checkpoint produced by one training run on 3,000 utterances from 12 speakers in the VIVOS training split. It fine-tunes the final encoder stack and joiner (5,377,076 trainable parameters) for one epoch from the Gipformer 1.5 68M parent checkpoint.

**This checkpoint has not been evaluated for ASR accuracy and is not recommended as the default model.** Training loss is not evidence of recognition quality. No validation or test result for candidate 0013 is claimed here.

## Files and integrity

- `model.pt` SHA-256: `2d16eef65669ee4beaa899f6268ccb24c93d8165f3bfc69ccc083b88389a5c26`
- Parent checkpoint SHA-256: `7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2`
- `config.json`, `bpe.model`, and `tokens.txt` are included for loading the checkpoint.
- Training settings and data scope are summarized in `candidate.json`. No audio, transcripts, or per-utterance outputs are included.

## Data attribution and use

Training used the VIVOS Vietnamese speech corpus, prepared read speech. VIVOS was created by Hieu-Thi Luong and Hai-Quan Vu at HCMUS / AILAB. Cite: Hieu-Thi Luong and Hai-Quan Vu, “A non-expert Kaldi recipe for Vietnamese Speech Recognition System,” WLSI/OIAF4HLT 2016. [Corpus record and terms](https://zenodo.org/records/7068130) · [Paper](https://aclanthology.org/W16-5207/).

The corpus is licensed **CC BY-NC-SA 4.0** and is stated to be for academic purposes. This candidate artifact is provided for non-commercial research under those terms. Attribute the source, link the license, and indicate that this checkpoint is a fine-tuned model; do not use it commercially. The upstream Gipformer parent checkpoint has its own MIT license; this does not remove the VIVOS restrictions applicable to this candidate. See [`LICENSE`](LICENSE).
