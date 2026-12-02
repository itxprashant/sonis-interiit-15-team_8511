# Goal 2 plan: tagger v6, a real two-level tagger (parent classes -> context-bearing subclasses), relabelled data and a renderer that reads it (2026-11-19)

Autonomous run on branch `tagger-v5-sprint`. Live status goes in `docs/plans/sprint_state.md` (the state file the compaction hook prints).
This file changes only through dated "Plan change" lines at the bottom. Goal 1 (v5) is closed: plan `tagger_two_level_sprint.md`,
state `sprint_state_v5.md`, report `docs/reports/tagger_v5_sprint.md`.

## 0. Why a second goal, and what we already know

v5 added 3 leaf classes (TITLE, SHORT, SCORE) and relabelled data. The renderer still reads a flat 14-class world: TITLE and SHORT collapse to
ABBREVIATION, and all other context comes from neighbouring-token rules. **Goal 2 redesigns the tag set: level 1 is a handful of parent
classes, level 2 is a subclass per parent that carries the old leaf class AND the context that decides the reading** (ordinal gender, code vs
quantity, read style, look-alike kind). The data is relabelled for it, the tagger predicts both levels, and the renderer reads the subclass,
with today's rule as the fallback whenever the subclass is only known down to its old leaf or is uncertain.

| Fact | Source |
|---|---|
| v5 (e2_v5_plus_v1) beats V2 (trained on 411k rows): val e2e facts/names/others/reply 95.4/90.6/88.7/94.5 vs 94.5/90.6/86.6/93.0; test 94.9/91.6/85.0/94.6 vs 94.2/91.6/83.2/93.5 | `docs/reports/tagger_v5_sprint.md` §6-§7 |
| Scheme (flat v16 / root+sub `two` / range-as-composition `comp`) is within seed noise (up to 1.7 others). Better definitions in the data are the lever, not the CRF layout | `tagger/experiments/two_level/README.md` E3 |
| Scaling on v5 relabelled rows is flat after ~10k rows. Adding 100k rule-mapped gemma_v1 rows gives +0.4 facts | same, E2 |
| Remaining v5 losses: PLAIN e2e (-2.7 val, -7.6 test), FRACTION (test -4.7), CARDINAL (-2.5), MONEY tag_ok -2.9; others-ID 66.7, ORDINAL e2e 66.7 (test) | report §6-§7, `outputs/tagger_v5/test_*/REPORT.md` |
| Sub-kinds the v5 schema left to code (date/time/year, unit kind, PAN/IFSC shape, ordinal noun gender, fraction + unit) | `docs/tags_v5.md` §4 |
| Member C: a masked-numeral MuRIL role head (ID vs quantity from context only, abstain band 0.30-0.70) reaches 843/1000 vs 673 (practical frontend) on a fresh Tamil set, but changes 39/200 "leave alone" replies; an agreement gate cuts that to 17 | `docs/research/tamil_1000_sentence_comparison.md` |
| Member C: rule-enumerated legal edits + learned selector + exact executor (Sarvam-M 24B frozen + small head); boundary/item traces with source offsets; evidence gating; calendar-year guard; decimal money fix (already merged) | `docs/research/sarvam_role_adapter_architecture.md`, `frontend/editor/`, `docs/research/part3_research_agents_notes.md` |
| Gemma 31B labelling throughput (v5a, full token output): about 6.7k rows per job-hour (120k rows in about 3 h over 6 standard jobs) | goal-1 state file |
| The cluster: submit with `ssh cluster '... submit'` (user) only, never `eval/jobs/run.sh` (it submits as user). Wrap ssh in `timeout`. flash I/O stalls; `sync.sh` can end with rsync 24 and no `.synced_sha` (md5-check key files instead). Queue at 09:45: standard 56 running / 21 held, debug 16 queued | goal-1 state file |

No "Astra" branch exists on origin. The two newest research branches (`member_c-retrieval-research`, `research/part3-audio-prosody`, both by
member_c, 19 Nov 01:xx) are merged here (88ce3c6, 547e148). The prosody tests frozen against the pre-sprint renderer are xfail
(`eval/experiments/prosody_research/conftest.py`) until re-frozen (task P6).

## 0b. Kept from goal 1 (build on it, do not throw it away)

v6 is built on top of v5. Every item below stays as it is unless an S/M arm beats it by more than seed noise (1.7 others):

| Keep | What exactly | How v6 uses it |
|---|---|---|
| **Range handling** (user: keep it) | v4a/v5 RANGE definition: the joining word (`se`, `to`, `से`, `முதல்`, a lone dash) is INSIDE one RANGE span; scores, ratios and doses are not ranges (SCORE); `rule16` turns v3e `NUM se/to NUM` into one RANGE; `tags/range.py` reads it. It gave the biggest e2e gain (RANGE +9). Range-as-composition stays available as a decode rule (digit-dash-digit run, `KIND JOIN KIND`) | RANGE is a NUM subclass with the same span definition. Level 2 only adds the range kind (money/time/date/measure/count/year), which the reader takes instead of guessing from the ends. Prompt v6 copies the v5a range rules word for word. No-regression gate: RANGE e2e on validation ≥ v5's |
| SCORE, TITLE, SHORT | the three v5 leaves and their readers (`tags/score.py`, title path, short-form expansion, plain short forms `RIME_PLAIN_SHORT`) | become subclasses under NUM / ABBR with the same definitions |
| Prompt v5a | eval-aligned definitions, named hard cases (`dataset_generation/data/tagging_v5/prompt.py`) | prompt v6 = v5a + parent/subclass output + look-alike kinds; leaf definitions are not rewritten |
| v5 data | `v5_train` 115,634 (58k real relabelled + 57k Gemma synthetic), `v5_dev`, `gemma_v1_rule16` (411k mapped by rule) on the cluster `tagger_v5/data/` | reused as-is: leaf labels → partial `leaf.*` labels, D4 fills in the context; v5 synthetic briefs are the seed for D2 |
| Best tagger and recipe | `e2_v5_plus_v1` (v16 CRF, v5_train + 100k rule16 rows, 20k steps, lr 5e-5, bs 32, seed 4) | reference B0 in every table and the runtime default if v6 does not win; the same recipe for M and L |
| Renderer v5 + round 2 | TITLE/SHORT/SCORE readers, plain short forms, bracket fix (8a025f2), MONEY currency fix (660583d), Tamil date before தேதி (a4d8de3) | the base; v6 consumers only add on top, behind `RIME_ATTRS` until they win |
| Judge v2 | Gemma 31B xgrammar check, 94.9 % agreement with hand reading | evaluation of the M winner and the L run |
| Tooling | `two_level/{build_data,train,collect,accept}.py`, `jobs/{build,train,test}.batch`, `arms.tsv` pattern, 14-class projection when scoring tag_ok | forked into `attr_v6/`, not rewritten |
| Lessons | volume is flat after ~10k relabelled rows (definitions matter more); scheme layout was within seed noise; tag_ok must be scored after the 14-class projection; the cluster: ssh cluster + submit only, md5-check after sync | the S/M/L staging, seed-5 checks, scoring code, ops |
| Dossier | `outputs/tagger_v5/dossier_val/tables.md`, `two_level/p1/{definition_diff,meta_patterns}.md` | F1's input for the subclass inventory |

## 1. Goals (what "done" means at 14:30)

| # | Goal | Evidence at the end |
|---|---|---|
| H1 | **Schema v6**: level 1 = 5 parents (NUM, CODE, ABBR, NAME, PLAIN) + reading language; level 2 = subclasses per parent = old leaf x context (every parent has them, PLAIN included: look-alike kinds). Each subclass names its renderer consumer and the rule default it replaces | `docs/tags_v6.md`, `shared/semiotic.py` additions (old sets untouched), lossless projection to v16 and 14, gold-subclass oracle on validation |
| H2 | **Relabelled data at scale (open models only)**: v6 parent + subclass labels from Gemma 31B, covering real rows, synthetic positives per subclass cell and look-alike negatives for every class. Size is set by a scaling ladder against V2 (411k) | The cluster `member_a/tagger_v6/data/`, manifest (prompt sha1, decode settings, counts per subclass x pair x source) |
| H3 | **Tagger v6**: one MuRIL, parent CRF + subclass heads. Head design decided by ablation: independent per-parent heads vs one shared head with a parent constraint mask (vs a factored leaf + context head), + masked-numeral role head with abstention. Ablations on small samples, the winner scaled up | `tagger/experiments/attr_v6/` results tables (ablation at S, confirmation at M, final at L) |
| H4 | **Renderer v6**: `route.py` passes subclasses to readers. Each reader uses a subclass's context value only where the oracle showed a gain. With attributes absent the output is byte-identical to HEAD | golden tests per attribute; identity check on validation with v5 and V2 labels |
| H5 | **Evaluation on validation only** (strict + judge v2 where time allows), plus Member C's Tamil-1000 set as an extra held-out check. The test split is NOT used this session (it was used once in goal 1) | `docs/reports/tagger_v6_goal2.md`, LOGBOOK, docs |

## 2. Schema v6 (draft; F1 reviews it, N1 freezes it by 10:45)

**Level 1: parents** (BIO CRF, 9 labels + reading language per token as today):

| Parent | Old leaf classes it groups | Why one parent |
|---|---|---|
| NUM | MONEY, MEASURE, DATETIME, CARDINAL, ORDINAL, FRACTION, RANGE, SCORE | all are spoken by number readers; span extent is the hard part, the kind is mostly local |
| CODE | PHONE, EMAIL, ID, LETTERS | spelt or digit-read strings |
| ABBR | TITLE, SHORT | written short forms spoken in full |
| NAME | NAME | transliterated words |
| PLAIN (= O) | PLAIN | ordinary words; level 2 marks look-alikes |

**Level 2: subclasses per parent** (draft values; `leaf.context`). The rule: a context value exists only if (a) context, not the span's own
surface, decides it, or (b) the surface decides it but the renderer guesses wrong today. Every leaf also has `leaf.default` ("read as
today"). Surface-decided values still get rule-derived targets so the head learns them for free.

| Parent | Subclasses (leaf: context values) | Renderer consumer / what changes |
|---|---|---|
| NUM | MONEY: `amount`, `per_unit` (₹500/kg), `implied_cur` (`500 rupaye`), `scale_kept` (2.5 crore) | `_currency_follows`, money reader |
| | MEASURE: `unit`, `percent`, `per` (km/h), `temperature`, `dimension` (10x12) | `_spell_units`, measure reader |
| | DATETIME: `date`, `time`, `year`, `date_time`, `day_range`, `duration`, `ta_date_noun` (தேதி follows) | date/time joins, `canonical_ta_numeric` |
| | CARDINAL: `quantity`, `code_like` (digit by digit), `year_like`, `version`, `count_noun` | Member C's role (§5 P1) |
| | ORDINAL: `masc`, `fem`, `ta_date`, `rank`, `suffix_only` | `hindi_agree`, Tamil date ordinal |
| | FRACTION: `fraction`, `decimal`, `with_unit`, `mixed` (2½) | fraction reader |
| | RANGE (goal-1 span definition, joiner inside, §0b): `money`, `time`, `date`, `measure`, `count`, `year` (+ joiner `word`/`dash`/`slash` as a rule field) | `tags/range.py` (kind from level 2 instead of guessed from the ends) |
| | SCORE: `score`, `ratio`, `dose` (1-0-1), `out_of` (4.9/10) | `tags/score.py` |
| CODE | PHONE: `mobile`, `landline_std`, `toll_free`, `short_dial`, `intl` | phone grouping |
| | ID: `digits`, `grouped`, `alnum_spell`, `word_code` (UPI-like handle), `vehicle`, `pan_ifsc` | ID reader read style |
| | LETTERS: `spell`, `acronym_word` | letters reader |
| | EMAIL: `email`, `url`, `handle` | email reader |
| ABBR | TITLE: `honorific`, `rank_title`; SHORT: `expand`, `keep`, `number_marker` (No. before a number) | title path, short-form expansion |
| NAME | `person`, `brand_org`, `in_code` (name inside an email/UPI) | transliteration, email reader |
| PLAIN | `plain`, `lookalike_num` (one/ek as words), `lookalike_abbr` (IT, US, `No` vs `No.`), `lookalike_code` (Hb, CPU said as a word), `lookalike_name`, `lookalike_date` (May/March as verbs/names) | none at runtime; explicit negatives for training, false-positive rate per kind |

About 60 subclasses in all (F1 trims it). Below, "attribute" means the context part of a subclass (`fem` in `ORDINAL.fem`). Projection is lossless: subclass → leaf (v16) → 14 (`schemes.TO14`), so every old consumer and
scorer still runs, and v6 can be compared with v5/V2 on leaf and 14-class accuracy.

Encoding: token labels = parent BIO; each span carries `{"i": start, "j": end, "p": "NUM", "s": "ORDINAL.fem"}`. A span whose leaf is known
but whose context is not (rule-mapped bulk rows) carries `"s": "ORDINAL.*"`: a **partial label**, trained by maximising the summed
probability of that leaf's subclasses, so the old 411k leaf labels remain usable as level-2 supervision. PLAIN look-alikes are labelled
only where the data marks them (D3, Gemma); other O tokens get no level-2 loss.

## 3. Data (H2): "as large as needed", decided by a ladder, every kind of example

Two Gemma 31B passes (vLLM + xgrammar JSON, seed 4, temperature 0; prompt `dataset_generation/data/tagging_v6/prompt.py`):

| Set | What | Pass | Target size | Why |
|---|---|---|---|---|
| D1 real-relabel | gemma_v1 real (non-claude_synth) rows, stratified: all rows with a digit/symbol/capital run + 20 % span-free rows (eval rate) | full v6 (leaf + attr) | 120k | real text, new definitions |
| D2 synth-positive | Gemma-written agent replies from Claude-written briefs per (class, attr, pair) cell, about 60 cells x 1k | full v6 | 60k | rare cells (FRACTION 113 spans in all of gemma_v1; ORDINAL fem; SCORE dose; ID word_code) |
| D3 look-alikes | Gemma-written replies seeded by a decoy catalogue: every class's "looks like X, is not X" (No/No., IT, Hb, years-as-codes, 3-1 score vs range vs date, Hotel 7, `one` as pronoun, May/March, Member C-style same-digits ID/count pairs in new frames, NOT the Tamil-1000 topics or frames) | full v6 | 40k | false positives (PLAIN e2e loss) |
| D4 attr-only | existing leaf-labelled rows: v5_train (115,634) + gemma_v1_rule16 (rest of 411k). The prompt shows the sentence with one span marked and asks only for its subclass (xgrammar choice over that leaf's subclasses); rows not reached keep a partial label `leaf.*`. Short output, so it should be ~3-5x faster than a full pass | attr-only | up to 400k rows | reach the 400k scale cheaply. Leaf labels already exist |
| R | rule targets: the surface-decided attributes on every row (date/time/year, percent, pan_ifsc, ...) | code | all | free supervision, checked against Gemma on D1 |

Look-alikes are counted per class: each leaf class must have at least 1k look-alike negatives across D1+D3 (manifest table). Language pairs are
balanced hi-en / ta-en, and code-mixing and script mix follow the eval rates (`eval/data/README.md`).

**Staging (small first, scale what works):** shards are ordered so each finished one is usable alone (`labels_<set>_<k>.jsonl`).

| Stage | Rows | Ready by | Used for |
|---|---|---|---|
| S | 30k (D1 10k + D2 10k + D3 10k) + D4 on 30k v5_train rows | ~11:45 | all ablations (§4), 6k steps each |
| M | 100k (D1 40k + D2 30k + D3 30k) + D4 on v5_train | ~13:00 | confirm the winner, seed 5, flat-v16 reference at the same size |
| L | everything: D1-D3 220k + D4 up to 400k | may run past 14:30 | the one pre-registered final run (§7) |

Budget: no more than 10 concurrent standard jobs (fewer if the queue holds more than ~25 jobs). D1-D3 220k full ≈ 33 job-hours; D4 400k
attr-only ≈ 15-25 job-hours. Gemma jobs for stage L may run past 14:30 (user, 19 Nov). Gemma, Claude roles: Claude writes the briefs, decoy
catalogue, templates and the critic rules; Gemma writes every training sentence and every training label. Claude-written text is never trained on.

Acceptance (gate before stage S): prompt v6 labels the validation inputs (1,187 rows). Accept if (1) leaf agreement with gold ≥ the v5a prompt's
on the same rows, (2) attribute agreement with gold-derived attributes ≥ 85 % on the attributes the oracle keeps, and (3) look-alike false
positives on a D3 smoke ≤ 5 %. One revision is allowed (F2 analyses the disagreements). After that, go ahead with the best prompt.

Gold attributes for validation: derived by code from the eval facts' accepted readings (e.g. the ID read style from the accepted reading, ORDINAL gender
from the Hindi form, DATETIME kind from the fact type) in `tagger/experiments/attr_v6/gold_attrs.py`. They are used for acceptance, the oracle and
attribute accuracy, never for training.

## 4. Tagger v6 (H3)

`tagger/experiments/attr_v6/train.py` (fork of `two_level/train.py`, which already has a root CRF + masked sub head):
- MuRIL-base, **parent BIO CRF** (9 labels) + reading language.
- **Span representation** for level 2: [start, end, mean of the span, mean of a ±3-token context window outside the span] (ablation: per-token
  sub logits summed over the span, the goal-1 `two` way).
- **Level-2 heads**, the main ablation (the user expects independent heads to be cleaner; measure it):
  - `ind`: one independent head per parent (NUM, CODE, ABBR, NAME, PLAIN-lookalike), each an MLP over only its own subclasses; the
    predicted parent picks the head.
  - `mask`: one shared head over all ~60 subclasses, masked to the predicted parent's subclasses at train and decode.
  - `fact` (cheap third): a leaf head + a context head masked to the leaf's values (leaf and context factored).
  Loss = CRF + λ · level-2 CE (partial labels summed per leaf), λ ∈ {0.5, 1}.
- **Masked role head (Member C P1)**: for NUM/CODE spans with digits, a second pass with the digits masked (`frontend/editor/value_mask.py`
  idea), a logistic head `quantity` vs `code_like`. Decode: p ≥ 0.70 quantity, ≤ 0.30 code_like, otherwise abstain. Agrees with level 2 →
  use; disagrees or abstains → `leaf.default` (rule).
- Output: per-token v16 labels (projected) + spans with parent, subclass and probability. `--emit v14` still works.

**Ablations at stage S** (30k rows, 6k steps, seed 4; each arm ≈ 15-20 min on one GPU; arms in `tagger/experiments/attr_v6/arms.tsv`):

| Arm | Change (one per row vs `S-ind`) | Question |
|---|---|---|
| S-flat16 | flat v16 CRF on the same rows (subclasses projected to leaves) | does the parent/subclass split lose leaf accuracy? |
| S-ind | parents + independent heads, span-pooled, λ 1 | base |
| S-mask | shared masked head | independent vs single constrained head |
| S-fact | factored leaf + context | is factoring better than a flat subclass set? |
| S-tok | per-token sub logits instead of span pooling | representation |
| S-λ.5 | λ 0.5 | loss balance |
| S-role | + masked role head | Member C's role head |
| S-nolook | without D3 look-alikes (rows replaced by D1) | do look-alikes cut false positives (PLAIN e2e, per-kind FP)? |
| S-nopartial | without D4 / partial-label rows | is the leaf-only bulk worth it? |

Gates for every arm: no regression beyond seed noise on the v5 wins (RANGE, ORDINAL, ABBREVIATION e2e) vs B0.
Metrics per arm (validation): parent span F1, leaf accuracy (projected), subclass accuracy against gold subclasses, look-alike FP rate,
e2e facts/names/others with the renderer v6, and with `RIME_ATTRS=0` (leaf only) to separate tagger gains from renderer gains.

**Scale-up (stage M, 100k, 20k steps)**: the best 1-2 S configs, the winner with seed 5, and S-flat16's config at M as the reference.
"Matches the 400k performance" = e2e facts and others on validation ≥ B0 (e2_v5_plus_v1) and tag_ok (14-class projection) ≥ V2. The final L run uses
the M winner's config unchanged.

## 5. Renderer v6 (H4) and Member C's ideas

1. **Oracle first** (`frontend/experiments/attr_oracle/`): render validation with gold subclasses vs gold leaves only. Only
   subclasses with an oracle gain (or that fix a listed wrong case) get a consumer. Order consumers by gain.
2. `route.to_reader_labels(tokens, labels, pair, report=None, attrs=None)`: attributes ride along on the reader labels, `None` = today's path.
   Every consumer: `if attr is None or attr == "default": <today's rule>`. A golden test per consumer (`frontend/regex_based/tests/test_attrs_v6.py`).
3. Identity check after every renderer commit: validation `regex@decode` and `@e2e` with v5 and V2 labels (no attrs) stay byte-identical.

| P | Idea from Member C | Use here |
|---|---|---|
| P1 | Masked-numeral role head with abstention (843/1000 Tamil; over-edits 39/200) | tagger head for the CARDINAL/ID role (§4, arm S-role); agreement gate with level 2, so "abstain = rule" |
| P2 | Rule-enumerated legal edits + learned selector + exact executor | the subclass → reader mapping IS the executor; candidates per span = the subclasses legal for the surface (e.g. `code_like` only if all digits). Mask illegal subclasses at decode. The Sarvam-M 24B selector is not adopted (too heavy for runtime) |
| P3 | Item / boundary traces with source offsets | per-attribute accuracy and error analysis: map each fact to its reader item and the attribute that drove it |
| P4 | Evidence gating, calendar-year guard | a learned attribute may override a rule only with p ≥ 0.8; year-like guard keeps 4-digit years in 1900-2099 out of `code_like` unless the context head is confident |
| P5 | Fresh Tamil-1000 role set | extra held-out eval (`dataset_generation/data/pronunciation_editor/tamil_role_1000.py`), scored on identifier / quantity / both / keep. Never used in training data or frames |
| P6 | Prosody handoff sidecar | out of scope. Re-freeze its cases on this renderer only if time is left after 13:15 (pure bookkeeping) |

## 6. Agent and model policy (asked by the user, 19 Nov)

- **Main agent: Opus only** (the session model). It owns the plan, the state file, every cluster submission, renderer code, commits and decisions.
- **Fable subagents** (`Agent(model: "fable")`) for deep thinking only. At most 4 in the session, each with a self-contained brief (goal, the exact
  files to read, what is already ruled out, output format ≤ 500 words + at most one file under the scratchpad). Each brief says: no further
  subagents, no cluster jobs, no commits, stop after about 25 tool calls. Follow-ups go through `SendMessage` to the same agent, never a new spawn.
  Planned calls:
  - F1 (10:00, parallel with G1): critique schema v6 (§2) against `docs/tags_v5.md`, `outputs/tagger_v5/dossier_val/tables.md`,
    `tagger/experiments/two_level/p1/meta_patterns.md`, `route.py` reader entry points. Output: the keep / drop / merge list per attribute
    with the consumer and the rule default.
  - F2 (~10:50, only if acceptance fails): disagreement analysis of prompt v6 on validation → prompt edits.
  - F3 (~11:40, before the stage-S ablations are submitted): review the `attr_v6/train.py` diff for bugs that would waste the GPU ladder (masking, ignore
    index, span alignment, the decode path).
  - F4 (~13:45): error analysis of the stage-M winner vs B0 on validation verdict diffs → top fixable causes for the report.
- **Sonnet subagents** (`model: "sonnet"`) for mechanical work: decoy-catalogue expansion into brief files, golden-test writing from a spec, table
  collection, docs/LOGBOOK sync, Tamil-1000 scoring glue. Log watching uses Monitor, not agents.
- No `Workflow` runs. The agents listed here are approved by this plan; anything else needs the user's yes first.
- Token hygiene: the main agent never asks a subagent what one grep answers; subagent reports are kept short and the main agent writes their
  conclusions into the state file instead of re-reading dumps.

## 7. Timeline (IST, 19 Nov)

All research, ablations and analysis end by 14:30. After 14:30 only the pre-registered stage-L run keeps going (Gemma labelling, then its
training and evaluation, chained with `afterok` and submitted before 14:30); the agent may keep working after 14:30 only to collect, analyse
and document that run. No new configurations, arms or prompts after 14:30.

| Time | Milestone | Done when |
|---|---|---|
| 09:55-10:15 | N0 setup | state file, `tagger/experiments/attr_v6/` + `dataset_generation/data/tagging_v6/` skeletons with READMEs, F1 launched |
| 10:00-10:45 | N1 schema v6 + gold subclasses + oracle | `docs/tags_v6.md` frozen, `gold_attrs.py`, oracle table (gold subclasses vs gold leaves) |
| 10:15-11:00 | N2 prompt v6 + acceptance | validation relabel scored against the §3 gates; D3 smoke |
| 11:00 → | N3 data jobs | all D1-D4 shards submitted in stage order (S, then M, then L), ≤ 10 concurrent; S ready ~11:45, M ~13:00, L may run past 14:30 |
| 10:45-11:40 | N4 trainer v6 | parent CRF, `ind`/`mask`/`fact` heads, partial-label loss, role head; CPU unit tests; F3 review; light smoke or skip |
| 11:00-12:45 | N5 renderer v6 | consumers in oracle-gain order behind `RIME_ATTRS`, golden tests, identity check |
| 11:45-12:45 | N6a ablations at S | the 9 S arms trained, rendered (e2e, validation), table |
| 12:45-13:45 | N6b scale-up at M | best 1-2 configs + seed 5 + flat-v16 reference at 100k |
| 13:45-14:30 | N7 analysis + pre-registration | F4 error analysis; Tamil-1000 and hand-written aggregates for the M winner; judge v2 on it if the queue allows; report draft; final config written to `attr_v6/FINAL.md` and the L chain (label shards → build → train → render → score → judge) submitted |
| 14:30 | **no new experiments** | |
| after 14:30 | N8 finish | when L lands: collect, compare with M and B0/V2, report §final, LOGBOOK, AGENTS.md, `docs/tagger.md`, `docs/tags_v6.md`, wrong_cases; commit; state "done". No push unless asked |

Fallbacks: if labelling is behind, S shrinks (no smaller than 15k) and the report says so. If v6 does not beat B0 at M, renderer consumers stay
behind `RIME_ATTRS=1`, the default stays v5, and the report shows the remaining oracle gap. If L fails, M is the result.

## 8. Rules for the run (unchanged from goal 1)

- NEVER PUBLISH (AGENTS.md): no push, no new remotes, no hub uploads, no public anything. Push only when asked.
- Never commit to, push to or rebase onto `member_c-retrieval-research` or `research/part3-audio-prosody`; never touch Member C's cluster jobs or `member_a/member_c_part3_research/`.
- Training text and labels come from open models (Gemma 31B) only; Claude writes briefs, templates, rules and critics. No `claude_synth` rows.
- GPU: no cap, but do not abuse; light or skipped smokes when certain.
- Tune on validation only. The test split stays untouched this session. The hand-written set is for aggregates only.
- Experiments end at 14:30; after that only the pre-registered L chain runs and only analysis/documentation happens (§7).
- Seeds 4 (`shared.rng.rng_for`); JSONL `ensure_ascii=False, sort_keys=True`; paths from `shared/paths.py`; experiments get a README first and a LOGBOOK entry after each run.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never commit `.claude/`.

## Plan changes

- 2026-11-19 10:00 (user): keep the goal-1 range handling and the most promising goal-1 parts; build on them (§0b).
- 2026-11-19 09:55 (user): level 1 is not the 16 leaves: 5 parents, leaves + context become level-2 subclasses. Compare independent
  per-parent heads with one constrained head. Gemma runs may exceed 14:30; all research/ablations before it; small samples first, scale what
  works; after 14:30 only analysis and documentation.
