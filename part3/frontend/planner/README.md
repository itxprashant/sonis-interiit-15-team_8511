# frontend/planner: decide the meaning, then let the renderer read it

Part of the final system: tagger -> planner -> span renderer (`frontend/renderer/`; pipeline in `docs/part3_overview.md`). A span's
reading can depend on its meaning (`25m` metres, a bare `Dr`, `2:15 ghante` a clock). The planner runs between the tagger and
the renderer. When a span's reading depends on its
meaning, it picks the meaning from the tagger's labels and from context cues. It then rewrites the span into a
written form the renderer already reads correctly, and that form has only the chosen meaning. Without a decision the reply goes
through unchanged, so the planner can only change the spans it decides.

```
from frontend.planner import plan, render
p = plan(words, labels, pair)              # Plan(words, labels, src, decisions): src[i] = input word of new word i, None if new
render(raw, labels, pair, word_native, name_translit, trace=rec, attr_p=None, v14=None, reader=None)   # the arguments of frontend.renderer.render.render except `conf`
```

## Short-form meanings (`sense_pair.py`, `sense_mlm.py`)

After the rules, a ranker reads the meaning of a tagged short form with several meanings. Table: `frontend/data/short_senses.tsv`
(key, meaning, spellings). The rules read the reply first (D13, the renderer's `short_sense` and TITLE readers). A word the tagger
tagged SHORT or TITLE (or LETTERS written with its dot) whose spelling has several meanings (Dr, St, Dt, Cr, Sec, Pt, Col, Sr, min)
goes to the ranker `RIME_SENSE` names, with the rules' reading (the trace). A picked meaning rewrites the word as that English
word (labelled EN, dot dropped, glued ending and punctuation kept) and the reply is read again. A plain word is never read (the
tagger guard).

- `sense_pair.py`, two weights folders read the same way. `RIME_SENSE=lora` (the default): one frozen MuRIL with LoRA
  adapters, span and pair parts (system L12 of `frontend/experiments/short_sense_pair/`; shipped as two adapters on MuRIL-large,
  `weights/sense_lora_large_2`; the twelve-adapter folders `weights/sense_lora_large`, `weights/sense_lora` are earlier), weights `$SENSE_LORA` (its
  `base` is the MuRIL they were trained on; since 2 Dec MuRIL-large, a link to the shared encoder: `docs/components/frontend.md`). Each LoRA'd linear of the base carries all its adapters' updates stacked, and
  the parts that read the same tokens run as one forward: two per reply (span parts, pair parts). peft is not needed to run
  it. `RIME_SENSE=pair`: six fully fine-tuned MuRIL scorers (system B), weights
  `$SENSE_PAIR` (a research option: not shipped, set it yourself). The mix is the parts' mean log-probability. Where the rules left the form as written (`rules_sense` None) the
  top meaning is written; where they read a meaning it is overridden only when another leads by the manifest's margin (set on
  dev-R tune, per folder).
- `sense_mlm.py` (`RIME_SENSE=l2r`): base MuRIL, only for a form the rules left as written (`left_as_written`); each meaning's
  spelling is put in place of the form and scored in the reply (sum over its subwords of log p(subword | it and the later ones
  masked)); it writes when the best beats the next by 2 nats (`TAU`). It shares the transliterator's `MaskedLMScorer`.

`SpanFrontend(sense=...)` is the seam (`pick(words, labels, pair, trace=...)`): a bare `SpanFrontend` loads no model;
`build_frontend` and the bench's `spans` attach one. `RIME_SENSE=0` = the rules alone. `trace["sense"]` lists the picks;
`fe.meta()["sense"]` counts tagged forms, forms read, picks and ms per form. A meaning added to the table is read by the rules and
by `l2r`; L12 and B leave its family to the rules (`unknown` in the meta) until their span heads are retrained with it. A new
family needs its own evidence first (`frontend/experiments/short_sense_pair/`, `frontend/experiments/short_sense_rerank/`; numbers:
`docs/results.md`).

Runner: `spans` (`eval/runner/frontends.py: SpanRenderer`) runs the planner; `spans_noplan` is the renderer alone. Per-word side
data (transliteration, attribute probabilities) follows `Plan.src`; words the planner inserts get none.

## Decisions (docs/plans/frontend_v7_planner.md)

| decision | forms | meanings -> written form | evidence |
|---|---|---|---|
| D13 short forms | `Dr` `St` `Dt` `min` (also with a glued Tamil ending, `Drனு`), only on a word the tagger tagged (a plain `dr` is डर; a LETTERS one only with its dot: `DR site` stays letters) | debit, Drive / Street / District / dated / minimum, minutes | a name after it; a capitalised place word before it (punctuation breaks the link); ledger words (`statement`, `entry`, `Cr`, an amount before it); office words after `Dt.`; a number word before `min`; a noun after `min` |
| D12 race distance | `5k`, `10 k` near run / race words (not before `steps`, `followers`, ...) | km `5 km` (also when the tagger said MONEY) | `RUN` cue within 5 words |
| D14 product / model / medicine numbers | `iPhone 15`, `Galaxy S24 Ultra`, `S24PLUS`, `Dolo 650`, `Boeing 737-800`, `A320neo` | model: the span becomes `ID.en~model`, read in English as the name is said (`fifteen`, `S twenty four ultra`, `six fifty`, `seven thirty seven eight hundred`); the words stay | one strong cue: a model suffix (glued, or a capitalised suffix word after a capitalised name), a brand before it, a medicine form word before the name (`Tab.`, `Syrup`); not a count after it (`10 tablets`, `500 mg`), a label or currency word before it, a year without a suffix, a piece of a longer code. `docs/plans/tags_v8_id_model.md` |
| D7 clock-shaped durations | `2:15 ghante`, `2.30 mins`, `4:20 HOURS`, `1:10 மணி நேரம்` | `2 hours 15 minutes`, `2 minutes 30 seconds`; Tamil becomes one DATETIME span (`ஒரு மணி பத்து நிமிடம்`) | an hour / minute unit after it; hour < 13; not followed by `tak` / `baje` / `pe` |
| D15 mixed fraction | `3 1/2` tagged CARDINAL + FRACTION | one FRACTION span (`साढ़े तीन`, not `तीन आधा`); a proper fraction only, nothing between the words, a lone whole number | label repair, no cue |
| D16 Bhojpuri / Awadhi function word | a word of `frontend/data/<language>_function_words.tsv` tagged NAME | plain word | the word list |
| D17 head count | a 4-5 digit ID (no leading zero) | CARDINAL | no ID cue before it, and a head-count noun right after (`12000 लोग`) or a total word before (`कुल 45000`); not money or a unit after |
| D18 dotted clock | `2.45` tagged CARDINAL | DATETIME | a time cue within two words (`baje`, `PM`, `सुबह`, `மணி`), or the end of a clock range (`2.45 se 4.30`); not next to a unit / currency / label word; minutes <= 59 |
| D19 dotted short form called NAME | `Supdt.`, `Vill.`, `Dr.` + a name, `Dr.` before a function word | SHORT / TITLE (+ the name) | the short-form, title or short_sense tables know the dotted word |
| D20 Roman numeral | `II`, `X` after a heading word (`Phase`, `Class`, `कक्षा`) tagged ID / LETTERS / NAME / SHORT | CARDINAL | lexicon `cue_roman_head` |
| D21 caps ordinal | `23RD` tagged ID | ORDINAL | the shape |
| D23 spelled capitals | a 2-3 capital NAME no name table knows; a lowercase acronym left plain (`pnr`, lexicon `cue_lower_acronym`) | LETTERS | spelled only with no vowel (`RJ`) or when `frontend/data/acronyms.tsv` / `acronym_stats.tsv` spell it (`SBI`); `JIO`, `OLA`, `RAM` stay names |
| D24 split amount | `4 lakh` + `50 thousand` as two MONEY spans | one MONEY span | the first ends in a scale word, no currency in the second, no comma between |
| D26 separator in a code | an EMAIL / ID / PHONE span ending in `/` or a pipe | the separator leaves the span | the shape |
| D27 run time | `42:18` near a run word (lexicon `cue_run`) or a distance (`5km`, a non-MONEY `5k`) | MEASURE (minutes, seconds) | minutes 13+ or a run word within 3 words; never with a clock word or a clock preposition next to it (`baje`, `PM`, `pe`, `ko`, `tak`, `at`, `by`, `9:45 se pehle`, `க்கு`) |
| D31 vehicle plate | an ID span whose next one or two words complete a plate (`DL 3C` + `AB 4567`, often tagged as two ID spans with plain or LETTERS words between) | one ID span over the plate | the plate shape (state code, 1-2 digits and an optional letter, 1-3 letters, 4 digits) and a state code of the RTO list |

D15 to D18 repair a label the words settle (`docs/plans/endterm_tagger_renderer_fixes.md` R4-R6): they change a label only, the words stay. D7, D12 and D13 score the meanings, and each rewrites only when the best meaning beats the runner-up by at least 1 and differs
from what the renderer already does. D14 has one meaning: it needs one strong cue and declines on any counter-cue. Cue words are lexicons of the rule book, one file per language: `frontend/renderer/rules/{en,hi,ta,te}/planner.star`
(`cue_address`, `cue_bank`, `cue_head_count`, `duration_hour`, `after_unit_stop`, `ending_at_cs` ...), read through
`Engine.cue` / `Engine.phrase`; `cues.py` keeps only the two data-file word tables (`function_words.tsv`, `<language>_function_words.tsv`).
They are general domain vocabulary, not words taken from dev-R or eval rows. A reply sees the rows of en, hi, ta and its own
matrix language (`Engine.cue_langs`), so a word listed under Hindi still counts in a Tamil reply. Language
behaviour is a policy or a term, not a branch: `language(duration_style = "time")` (Tamil: `h:mm மணி நேரம்` stays one DATETIME
span, the phrase is a multi-word row of `duration_hour`), `terms = {"minute_word": ...}` (the word D13 writes for `min` as
minutes). A new language adds `rules/<code>/planner.star`; the lexicon names are the ones above. `tests/test_cue_lexicons.py`
holds the snapshot of the earlier Python sets (`cue_sets_snapshot.json`) and one planner golden line per language.

## Results

Evidence for the decisions: `frontend/experiments/plan_spans/`; numbers: `docs/results.md`. The meaning verdict on a run is
`python -m eval.scoring.devr_meaning RUN_DIR`. Slash scores (`130/85`) and the metre / minutes paths of D12 are not planner
decisions: the tagger's SCORE leaf and the renderer's MEASURE.glued settle them.

## Not here yet

- The decisions are rules. The learned sense resolver (P2) is removed (`docs/archive/README.md`).
- The actor-critic loop is in the backlog: `docs/plans/frontend_v7_planner.md`.
