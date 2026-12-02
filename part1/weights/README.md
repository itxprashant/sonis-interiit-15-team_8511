# weights/

| Folder | What | Size |
|---|---|---|
| `byt5_<language>/byt5_best/` | ByT5-small post-ASR corrector of the language, trained on pairs (ASR transcript -> the Vaani pool's own human transcript) (from google/byt5-small @ 68377bdc, or from the Bhojpuri corrector, whichever had the lower dev WER). | 1.2 GB each |
| `byt5_<language>/artifacts/conv3a.json` | spelling rules: word -> the spelling the training transcripts use most (>= 3 uses by >= 2 speakers). | — |
| `byt5_<language>/artifacts/cap.json` | change cap tau chosen on dev: a ByT5 output is used only if it changes <= tau of the characters. | — |
| `byt5_<language>/artifacts/report.md`, `selection.json` | dev and test results; which start point won (not present for Bhojpuri, which has one run). | — |
| `byt5_<language>/artifacts/lexicon.json` | English words annotated in the training transcripts (not used by the pipeline). | — |
| `romanization/<language>_lexicon.tsv` | Devanagari word -> Latin spelling for every word labelled English (two Gemma-4-31B-it passes). `src.post_asr.romanize --final` applies it when no new labels are made. | < 1 MB |

**Licences.** The four ByT5 correctors are Derivatives, under the Indic Open Model License v1.0 (section 0), of
indic-transcribe-core (Bhojpuri, Maithili) and indic-transcribe-flex (Chhattisgarhi), whose transcriptions are their
training inputs; the Magahi corrector starts from the Bhojpuri one. They are made available under the Indic Open Model
License v1.0 (`../LICENSES/INDIC_OPEN_MODEL_LICENSE-1.0.md`); their base, google/byt5-small, is Apache-2.0
(`../LICENSES/Apache-2.0.txt`).
Built with indic-transcribe-core from Bodhan AI / AI4Bharat. Built with indic-transcribe-flex from Bodhan AI / AI4Bharat.
The romanization lexicons are words of Vaani transcripts (CC-BY-4.0) with a script label from Gemma-4-31B-it (Apache-2.0).

The public pretrained checkpoints are not stored here: `tools/download.py models` fetches them at their
pinned revisions into `models/`.
