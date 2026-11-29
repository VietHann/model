# Dataset source audit 0051: SMEW-TECH processed VIVOS

**Review date:** 2026-11-29  
**Purpose:** Determine whether a newly surfaced VIVOS derivative offers an unused external test set.  
**Handling:** Read the dataset card and public Hub file-path metadata only. No audio, transcripts, or content shards were downloaded; no inference was run.

## Findings

The `SMEW-TECH/asr-vi` card names the resource “MCP Cloudwords VIVOS Processed ASR Dataset,” declares CC-BY-NC-SA-4.0, and describes audio, transcriptions, duration, speaker IDs, and file IDs. The current reviewed revision is `bff525761ff9c97f0f88fd585b79b26b1c1d6c69`.

The public file tree contains 760 WAV paths under `test/waves`, grouped into 19 `VIVOSDEV` speaker folders with 40 files each. This matches the size and speaker count of the original VIVOS test set already evaluated once in experiment 0036. The file paths therefore strongly indicate this is the same spent VIVOS test split, not a new independent corpus. Audio and transcript byte identity were not checked. The `train/waves` tree contains only 159 WAV paths, all under one `VIVOSSPK01` folder, despite the card's generic description of train/test data.

## Decision

Do not run another comparison on this derivative. Its test set appears to duplicate the already-spent VIVOS test; the available train tree is incomplete and single-speaker. No new evaluation evidence was added. Keep experiment 0036's boundary in force: do not tune or report another test result from these same VIVOSDEV recordings.

## Sources

- [SMEW-TECH/asr-vi dataset card](https://huggingface.co/datasets/SMEW-TECH/asr-vi)
- [Pinned revision file tree](https://huggingface.co/datasets/SMEW-TECH/asr-vi/tree/bff525761ff9c97f0f88fd585b79b26b1c1d6c69)
- [Original VIVOS record](https://zenodo.org/records/7068130)
- [Experiment 0036 preregistration and result](../experiments/0036-preregistration-vivos-official-test-0008.json)
