# frontend/bridge: delivering the spoken text to the voice system (the older voice path)

This is the older voice path. The bench's default voice is Part 2's submitted inference with the bridge off (`TTS_VOICE=part2_frozen`,
the voice of the end-term outputs; `eval/runner/README.md`); `TTS_VOICE=part2` (Part 2's development folder, not shipped) has it off
too. The bridge runs only with `TTS_VOICE=omnivoice` (base OmniVoice), where `RIME_BRIDGE` chooses between it
and one plain `generate` call. `RIME_BRIDGE` defaults on in `frontend/settings.py`, but the default voice path does not use it.

Part 3's output is a string. The voice system (OmniVoice, Part 2's TTS) does not read a string the way a person would, so the
same words can come out rushed, with a dropped word, or with pauses in the wrong places. The bridge changes **how the text is
delivered**, never **what it says**: where the voice system is called, what silence is held between the calls, how long each phrase
is, how the model is guided, and (for a slow voice) the prompt's own pauses. It is the study's arrangement "B"
(`docs/reports/prosody_goal.md`; the frozen study code is `eval/experiments/prosody_research/`).

`RIME_BRIDGE=0` (or `off`) turns it off; then `speak` is exactly one `model.generate` call on the plain text.

```python
from frontend import bridge
wav, info = bridge.speak(model, spoken_text, prompt_wav, prompt_text, "hi")      # one reply -> one waveform
info = bridge.dry_run(spoken_text, "ta")                                          # the plan only: no model, no audio
```

## Why: the length rule

OmniVoice fixes a reply's length before it speaks. Every character of the reply and of the prompt's transcript has a weight
(Latin 1.0, Indic 1.8, vowel sign and virama 0, punctuation 0.5, space 0.2). The prompt says how many seconds one unit of weight
takes, and the reply gets its weight times that, in frames (25 a second). Then the model fills exactly that many frames.

- **Fast prompt** (under 0.070 seconds per unit): the reply gets a short canvas. The model rushes, loses a comma's pause and
  sometimes drops a word, most often inside a number or a code.
- **Slow prompt** (0.070 and over): the reply gets spare frames, and the model fills them with the pauses it heard in the prompt,
  including inside a number.

Which type a voice is comes from its prompt alone (`prompt.seconds_per_weight`: the prompt's audio frames after the package's
own trimming, over the weight of its transcript).

## The four arrangements

| voice | name | in plain words |
|---|---|---|
| Hindi, fast prompt | `S4X42p` | One call per sentence. Inside a sentence a short silence is held at each comma (the plan's pause less 0.2 s, made of the voice's own pause). Guidance pushes text 4 / prompt 2. The first call covers at most 5 s of speech and runs under the package's own guidance, so audio can start early. A phrase gets no fewer seconds than its syllables take at a fast native read rate. |
| Tamil, fast prompt | `Pj` | One call per phrase, cut at the source's commas and full stops, never inside a fact, a name or a spelled code. Fixed silences between phrases: 0.30 s after a comma, 0.50 s after a full stop. Each phrase gets the package's own length for its short text. |
| Hindi, slow prompt | `StW331pkc` | The prompt is tightened: every pause inside it is cut to 0.10 s, its speech and transcript untouched. One call per sentence, full-length silences held, guidance text 3 / tightened prompt 3 / served voice 1, first call capped and plain. The last phrase of a call is written into the start of the next call's grid as context and cut from its audio (fewer pitch jumps, no stray opening words). A phrase that holds a spelled code gets at least the seconds the untightened prompt would give it (the code floor). |
| Tamil, slow prompt | `HtW331` | The tightened prompt, held silences, guidance 3 / 3 / 1, one call for the whole reply. (A reply too long for one grid falls back to sentence calls; `info["fallback"]`.) |

The threshold and table are `arrangement.py` (`choose`). A reply of one phrase has nothing to cut or hold: it is one plain call
(under the tightened prompt for a slow voice).

**Held silences.** OmniVoice fills a grid of audio tokens and never changes a filled cell. The bridge writes the silence into the
cells where the plan wants a pause before generation starts, and the model places the words around them. The silence is made from
a pause the model itself wrote for this voice (found in eight neutral calibration replies, `data/calibration.json`); digital
silence made whole phrases go unspoken.

**What it uses from the text.** From the span renderer: the spoken string, and (when you pass the render `trace`) the glued endings
and the protected groups. Marks (none / minor / major) are read from the punctuation on each word. See "What the text side uses".

## Limits

Measured effects, the evidence and the costs of each arrangement: `docs/reports/prosody_goal.md`, `docs/results.md`.

- Questions are still read as statements: the `?` barely moves pitch in Hindi and not at all in Tamil.
- Pitch can jump at joins between calls. The carried phrase softens this for Hindi sentence calls; Tamil `Pj` has it.
- Line breaks of the source are not available (the renderer folds white space), so only punctuation marks cut.
- Languages: Hindi and Tamil. Any other language is one plain `generate` call.
- Calibration runs once per voice and prompt: eight short replies per prompt that needs the voice's own pause
  (`info["calibration_seconds"]`); Tamil `Pj` needs none.
- The threshold and the table are the current best, not a confirmed rule per language.

## What the text side uses from the renderer

`text.py` reads one of three things and never changes a word:

| input | what it gives |
|---|---|
| a spoken string | words, the mark after each word from its punctuation; no protected groups, no glue |
| the span renderer's `trace` (`render.render(..., trace=trace)`; the bench's trace rows have it) | `trace["tagged"]` (the `<hi>..</hi><en>..</en>` text) says which endings the source glued onto a stem (`OTP|க்கு` is written with no space); `trace["rendered"]` (one record per fact, name and short-form span: `leaf`, spoken `text`) gives the protected groups, located in the spoken words in order |
| a `text.Reply` | the same, built once |

Protected: every non-plain span record (facts, names, short forms, spelled codes). Spelled codes are leaves `ID`, `EMAIL`,
`LETTERS` (they drive the code floor). A record whose words are not found in the spoken text (a later edit changed them) is left
unprotected and counted in `info["unlocated_groups"]`. The renderer exposes no per-word source marks, so they are derived from
punctuation: sentence marks `. ! ? । …` are major; any other mark except brackets and quotes is minor.

## Use and switches

```python
bridge.speak(model, text, prompt_wav, prompt_text, lang, *, enabled=None, seed=None, voice=None, arrangement=None, on_call=None)
```

- `text`: the spoken string, a render `trace`, or a `text.Reply`.
- `prompt_wav`: a path or `(waveform, sample_rate)`; `prompt_text`: its transcript; `lang`: `"hi"` or `"ta"` (a pair such as `"hi-en"` works).
- `enabled`: overrides `RIME_BRIDGE`, which overrides `bridge.ENABLED = True`. `seed`: the torch seed of the clip (default derived from
  the text through `shared.rng.rng_for`, seed 4). `voice`: a prepared `prompt.Voice` (default one per model and prompt, kept for the
  process). `arrangement`: force one by name. `on_call(k, raw)`: called with each call's raw audio as it is made.
- Returns `(wav float32 at model.sampling_rate, info)`. `info`: `enabled`, `arrangement`, `voice_type`, `seconds_per_weight`, `phrases`,
  `sentences`, `cuts` (word index, mark, pause), `calls` (phrases, frames, generation seconds, `unspoken` phrases), `first_audio_seconds`,
  `generation_seconds`, `calibration_seconds`, `fallback`, `unlocated_groups`, `seed`.

| file | does |
|---|---|
| `__init__.py` | `speak`, `dry_run`, `is_enabled`, the switch; re-exports `choose`, `ARRANGEMENTS`, `BY_LANGUAGE`, `as_reply` |
| `text.py` | spoken text -> words, marks, groups, glue (`Reply`) |
| `plan.py` | phrases (cuts, min-words guard), sentences, silences, floors |
| `prompt.py` | length rule, `seconds_per_weight`, `tighten`, `own_pause`, `Voice` (served and tightened prompt, calibration) |
| `arrangement.py` | the table, `choose(seconds_per_weight, lang)`, threshold 0.070 |
| `generate.py` | the grid path (held silences, split guidance, sentence calls, first-call cap, carried phrase, code floor) on a loaded `omnivoice.OmniVoice` |
| `audio.py` | silence detector and the join |

Dependency: `omnivoice==0.2.1` (the grid path calls its private `_generate_iterative`, `_preprocess_all`, `_prepare_inference_inputs`,
`_predict_tokens_with_scoring`). A different version needs the parity checks below first.

## The benchmark

With `TTS_VOICE=omnivoice`, `eval/runner/audio.py` reads `RIME_BRIDGE` (via `eval/runner/config.py`, default on). Both settings run one clip at a time (batch 1) with the runner's reference voice for its pair, torch seeded per text from `TTS_SEED` (default 4, `_clip_seed`). Off, each clip is
one plain `generate` through `speak(enabled=False)`. On, each clip goes through `speak`, and `tts.json` records `bridge`, each clip's
arrangement, calls and generation seconds. A run keeps one setting; the two runs use different `OUT_DIR`s. With `TTS_VOICE=part2_frozen` (the default) or `TTS_VOICE=part2` the bridge is always off. Commands: `eval/runner/README.md`, `eval/RUNBOOK.md`.

## How Part 2 merges it

Part 2's code is not in this repo. The bridge replaces Part 2's single `generate` call for one reply; the rest of Part 2 stays.

**Part 2's final system.** Part 2's code lives in its own folder (the submitted `part2/` beside `part3/` in code.zip; its
development folder on the cluster, `docs/cluster/cluster.md`, is not shipped). Its `long_generate`
cuts a long text at sentence and clause marks into chunks of at most about 10 s and joins them with short silences: a
re-implementation of this bridge's `Pj` arrangement without held silences, calibration or protected spans. It does not import
`frontend/bridge`, so speaking a bridged text through `long_generate` would cut it twice. Part 3's evals speak through
Part 2's submitted inference (`TTS_VOICE=part2_frozen`) with this bridge off.

**What Part 2 passes**

1. A loaded `omnivoice.OmniVoice` (0.2.1) on its GPU, the same object it uses today.
2. The speaker's prompt: the reference wav (path, or `(tensor, sr)`) and its transcript, as it gives `generate` today as `ref_audio` / `ref_text`.
3. The language: `"hi"` or `"ta"`.
4. The Part 3 text: the spoken string. Better: pass the render `trace` (`render(..., trace=trace)`, or `SpanFrontend.__call__(raw, pair, trace=trace)`) so cuts never fall inside a fact and glued endings stay glued.

**The call.** `wav, info = frontend.bridge.speak(model, text, prompt_wav, prompt_text, lang, seed=its_seed)`. It returns the same kind of
waveform `model.generate(...)[0]` returns (float32, `model.sampling_rate`), so Part 2's downstream (encoding, streaming to the caller,
level handling) is unchanged. The bridge applies the generator's own level rule for a quiet prompt itself. Call `frontend.bridge.prompt.voice_for(model,
prompt_wav, prompt_text, lang)` (not re-exported from `frontend.bridge`) once at start-up (or let the first reply do it) so calibration is not paid by a caller.

**The switch.** `RIME_BRIDGE=0` in Part 2's environment gives back today's behaviour exactly (one `generate`). No code change is needed to roll back.

**Its reseed / check chain.** If Part 2 generates, checks the audio and generates again with another seed, keep that chain around
`speak`: each attempt is one `speak` call with the attempt's seed. The bridge itself makes no choice between generations (it
generates once per call and never keeps one of several), but note decision D3 of the study: under the safer reading of the rules a
check-then-regenerate chain counts as a forbidden post-hoc choice, and that reading applies to Part 2's chain with or without the bridge.
The study's escalation ladder (A3) is research-only for that reason.

**Streaming.** Pass `on_call`: it receives each call's raw audio as it is made. The first call is capped at 5 s of speech and takes
about 1 s; the next sentences are generated while it plays. `info["calls"][k]["generation_seconds"]` says how long each took. Raw audio of
a call is before the join; to play it, cut it to its speech and add the plan's pause (`audio.join_segments`). The simple route is to
wait for `speak` to return the whole clip.

**Dependency.** `omnivoice==0.2.1`, `numpy`, `torch` (and `torchaudio` when the prompt is a tensor at another sampling rate). Nothing else.

**GPU check:** `frontend/bridge/tests` with the real model (`RIME_OMNIVOICE=<model folder>`), run on the cluster with
`submit -q standard -l walltime=00:30:00 -v CODE=<synced repo> frontend/bridge/tests/cluster_gpu.sh`. It covers: with nothing held the grid loop equals the package sample for sample (hi, ta); every arrangement returns audio with no phrase left unspoken; off is one call; the tightened prompt keeps its transcript.

**Parity checklist after merging** (run on the GPU box with Part 2's real model and speaker):

1. `RIME_OMNIVOICE=<model folder> pytest frontend/bridge/tests/test_gpu.py`: the loop equals `_generate_iterative` sample for sample with
   nothing held; every arrangement returns audio; off is one call; the tightened prompt keeps the transcript.
2. `bridge.speak(..., enabled=False)` and Part 2's old call give the same audio for the same seed (same arguments, one call).
3. The speaker's `seconds_per_weight` is what you expect (Part 2 speaker 0.060 to 0.063 -> fast: `S4X42p` / `Pj`) and
   `info["arrangement"]` matches.
4. On 20 replies with a number, a code and a name: no `info["calls"][k]["unspoken"]`, the ASR transcript has every fact the plain call has,
   first audio under about 1.5 s.
5. Tamil and Hindi each: the word sequence of the transcript matches the plain call's up to the pauses (the bridge changes no word).
6. One reply of 25 s or more: it completes (sentence-call fallback for Tamil slow, `fitted` calls for Hindi).
7. With `RIME_BRIDGE=0` the whole system is byte-identical to before the merge.

## Tests

`pytest frontend/bridge/tests` on a laptop: text and plan (cuts never inside a protected group, words identical in every arrangement),
the threshold, `tighten` on synthetic audio, the grid arithmetic, `speak` off = one call (mock model), and the grid path against a tiny fake
model that uses the package's own sampler (held cells stay; with nothing held `fill` equals the package's `_generate_iterative`
sample for sample). `test_gpu.py` needs CUDA and `RIME_OMNIVOICE` and skips otherwise.
