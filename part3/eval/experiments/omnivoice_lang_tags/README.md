# omnivoice_lang_tags

**Question.** OmniVoice has `<|lang_start|>` / `<|lang_end|>` tokens. Does marking the English runs of a code-mixed reply with them
change how it is spoken?

**What the eval does today.** `eval/runner/audio.py` sends the frontend text as-is with `language=hi|ta`. OmniVoice turns that into a
style prefix `<|lang_start|>hi<|lang_end|>` once per clip (`omnivoice/models/omnivoice.py`, `_prepare_inference_inputs`). Training builds
the same prefix from one `language_id` per utterance (`omnivoice/data/processor.py`). The tags never appear inside the text, so inline use
is out of distribution. Both tags are single special tokens (ids 151670 / 151671).

**Inputs.** The first 5 hi-en and 5 ta-en rows of `eval/data/handwritten/final.jsonl` with 2 or more English runs. Text = gold
`normalised` (native script + Latin English). Variants (`variants.py`): `plain`; `wrap` = `<|lang_start|>English run<|lang_end|>`;
`switch` = `<|lang_start|>en<|lang_end|>run<|lang_start|>hi<|lang_end|>`. Voices: `default` (the eval's FLEURS `ref_hi` / `ref_ta`) and
`member_k` (team enrolment, English, 15 s; kept in `outputs/`, not committed). Seed 0 per clip. Duration is pinned to the untagged
estimate (the char-weight estimator would otherwise count the tags as speech).

**Criterion.** Listening only: are English runs clearer, is the switch smoother, are any tags read out or do they cause artefacts.

**Run.** `python -m eval.experiments.omnivoice_lang_tags.run --voice member_k=<dir>` (CPU: about 200 s per clip on 2 cores).
Output: `outputs/omnivoice_lang_tags/index.html` + `wav/`.
