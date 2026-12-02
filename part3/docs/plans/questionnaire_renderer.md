# Plan: a renderer compiled from a language questionnaire

Status: proposed 2026-11-27, nothing built. Origin: a whiteboard sketch and the renderer pitch in `opinions-astra.md`
(a local note, not in this repo). This document fixes the architecture, the data formats and the build order.

## 0. In one paragraph

The renderer turns a tagged fact span (`₹2.5 cr`, `4.30 baje`) into spoken words. Today its rules are hand-written in
`frontend/regex_based/tags/*.py`. This plan builds them from a **questionnaire** instead. An agent answers the questions
from a text corpus and a native speaker confirms the answers. New questions are added where the corpus shows forms
that no answered question covers. A **deterministic compiler** turns the approved answers into small rules with a
**question-to-rule map**, so every spoken output can be traced back to the answers behind it. The same approved
answers serve as retrieval examples for the Gemma fallback. A correction is made by editing answers, never by editing
a regex, and the affected rules are rebuilt and replayed.

### What this is not

- **It is not the Part 3 learned contribution.** PS §4.6: *"Prompting, hand-written rules or lookup tables alone do not
  count as the contribution."* The trained tagger stays the contribution; this replaces how the renderer next to it is
  built and maintained.
- It does not cover names or plain words; they keep the existing transliteration path.
- On Hindi–English and Tamil–English the target is **parity** with the hand-written regex, not a gain. The gain to
  show is traceability, cheap corrections and the cost of adding a language.

### Whiteboard to components

| Whiteboard | Here |
|---|---|
| Text corpus ↔ Agent | Evidence store + the answering agents of Harness 1 (§6) |
| Native | Native review queue (§6.3) |
| Questionnaire (flexible) | Core questions + local follow-up questions (§3, §5) |
| Q : Rule map | Dependency map (§7.4) |
| Editor agent | Correction loop (§9). One change from the sketch: it edits **answers**; rules change only through the compiler |
| Regex Rules, "make super modular" | Rule pack: recognisers, verbaliser templates, tables, one file per family (§4) |
| Reader + writer, "only derive from Q" | Recognisers (written → fact) and verbalisers (fact → spoken), compiled only from approved answers |
| TODO 1 formalise regex structure | §4 |
| TODO 2 create initial Q structure | §3, §5 |
| TODO 3 harnesses | §6 (answering), §7 (compiling) |

## 1. What earlier runs tell us

| Earlier result | Source | Consequence for this design |
|---|---|---|
| Agents writing Python readers straight from the corpus (blind Tamil): MONEY readings 68.5% same spoken words, 29.0% word for word with the hand rules | the agent-harness study (not part of this submission) | Put a checked, human-readable specification between the corpus and the code |
| Open model writing literal templates (one `{n}`, before/after words) for MEASURE/ORDINAL: standalone coverage **0/156, then 1/156**; the union of individually valid rules covered 23/156, all identical to regex | `docs/LOGBOOK.md`, 2026-11-18 | Agents must not emit rules as free text. Admit each item separately (13 → 42 of 240 training probes when rules were admitted one by one). The template language was too weak: no conditions, no tables, one slot |
| Per-shape programs built from generic atoms (cardinal, digits, ordinal, year, decimal, table look-up, copy) agree with regex on 97.4% (hi) / 97.7% (ta) of the spans they answer | induced-grammar run record*, exp2 | The atom set is expressive enough for verbaliser templates. (Capacity only: the teacher there was the regex itself) |
| 2,240 (hi-en) / 2,810 (ta-en) non-ID written shapes cover 99.2% / 98.1% of held-out facts | run record*, exp1 | A finite core plus follow-ups can reach high coverage; the shape function can drive discovery |
| Readings inferred from unpaired text alone agree with regex on 49.1% (hi) / 62.4% (ta) of single-number spans | run record*, exp3 | A corpus answer about **how something is said** is only a proposal until spoken evidence or a native confirms it |
| Cleaning the retrieval bank: 88.5% → 92.6% accepted; on families missing from the bank 86.5% → 86.7% | run record*, exp14 and exp15/rp17 (as summarised in `opinions-astra.md`) | Editing examples changes the fallback without retraining, but missing families need discovery, not cleaning |
| Real written formats have a heavy tail (top-100 shapes cover 69% of MEASURE) | `docs/plans/grammar_build_plan.md` | Coverage will not reach 100%; the fallback is required, and a false match is worse than a miss |

\* The induced-grammar run record is `induced_grammar/README.md` on the team server (`rime:/home/ubuntu/member_b/interiit/`,
see `frontend/experiments/retrieval_research/README.md`). The local copy sits in the ignored
`outputs/retrieval_research/source/`, so it isn't on GitHub.

## 2. Where it sits

```mermaid
flowchart LR
    subgraph offline["Offline (authoring)"]
        C["Corpus + evidence store"] --> H1["Harness 1: answer, review, discover"]
        N["Native speaker"] --> H1
        H1 --> AB["Approved answers (append-only)"]
        AB --> H2["Harness 2: deterministic compiler + gates"]
        H2 --> P["Rule pack: recognisers, verbalisers, tables"]
        H2 --> D["Dependency map"]
        AB --> X["Retrieval bank export"]
    end
    subgraph runtime["Runtime"]
        T["Trained tagger: span, tag, language"] --> R["route.to_reader_labels: reader kind"]
        R --> M["Pack: match + read"]
        M -->|one fact| O["Spoken span + trace"]
        M -->|miss / ambiguous / reader gap| E["Escalator: frozen Gemma E4B + retrieved answers"]
        E --> O
    end
    P --> M
    X --> E
```

The integration point is one line in `frontend/regex_based/render.py` (currently `spec = P.parse_fact(kind, core)`
then `canonical(spec, lang)`). The pack exposes the same contract:

```python
pack.match(kind, text, context) -> Match | Escalate     # Match.spec uses the spec types of readings.py
pack.read(spec, lang) -> Reading                         # Reading.text, Reading.trace
```

Specs keep the existing types and fields (`amount v scale cur ...`, `time h m ap ...`, see the docstring of
`readings.py`), so outputs from the pack and the hand regex can be compared fairly and either can fall back on the other in
ablations.

## 3. Data model

Three record types, all JSONL (`ensure_ascii=False`, `sort_keys=True`), all versioned.

### 3.1 Question

```yaml
id: core.time.hm                      # stable. core.* is frozen across languages; <lang>.* is local
family: time                          # maps to a spec type
parent: null                          # follow-ups point to the question they refine
origin: seed | residual | conflict | variance | challenge     # why it exists (§5.2)
prompt: >
  How do people write a clock time with hours and minutes in agent replies, and how do they say it?
answer_shape: pattern+reading         # lexical | pattern+reading | choice | yes_no
fields: {h: hour, m: minute}          # what the answer must preserve
probes: ["4:30", "4:00", "4:15", "4:45", "12:30", "1:30", "2:30", "0:27", "16:30"]
contexts: []                          # filled by discovery: corpus snippets showing the form
```

`probes` are values chosen to hit known edge cases (0, 1, 2, 11–19, 30/15/45 minutes, 12 am/pm, leading zeros, Indian
digit grouping). Every answer must say what happens on each probe, so gaps show up as questions rather than as
runtime surprises.

### 3.2 Answer (one revision of one bank entry)

```yaml
id: hi.time.17
rev: 2                                # supersedes rev 1; old revisions are never deleted
question: core.time.hm
status: proposed | challenged | approved | unknown | not_applicable | rejected
source: corpus | native | agent       # who supplied the reading
evidence: [{corpus: gemma_v1/train, row: 18342, start: 11, end: 20}]
written: "4.30 baje"
context: "call 4.30 baje hai"
fact: {type: time, h: 4, m: 30}
spoken: ["साढ़े चार बजे"]               # accepted variants; first is canonical
generalises: "{h:hour12}.{m:min2} @clock_cue"   # optional, the answerer's pattern proposal (§4.1)
counterexamples: ["version 4.30"]     # nearby forms that must NOT be read this way
note: "dot between hour and minutes is common before baje"
review: {reviewer: <model id>, native: <speaker id>, minutes: 0.8}
```

Only `approved` answers reach the compiler or the retrieval bank. `unknown` and `not_applicable` are valid
final states and are reported as coverage gaps.

### 3.3 Answer kinds

| Kind | Example question | Compiles to |
|---|---|---|
| **Lexical** | "Say the numbers 0–99", "Which words mark a clock time?", "Name the scale words" | A table (TSV, same format as `frontend/data/*.tsv`) |
| **Pattern + reading** | "How is `4:30` written and said?" | A recogniser and one case of a verbaliser |
| **Choice** | "Before `baje`, is `4.30` a time or a decimal?" | A guard or a priority between recognisers |
| **Yes/no** | "Do replies use 24-hour times?" | Enables or disables a rule family |

## 4. Rule structure (TODO 1)

A rule pack has four parts. **Only the slot library and the atoms are code.** Everything else is data the compiler
generates from answers.

### 4.1 Recogniser: written span → fact

Recognisers are written in a small **pattern language**, not raw regex. The compiler translates them to regex with named
groups. A restricted language means the answerer can only produce rules the compiler can check, which is the failure
the 18 Nov pilot ran into.

```
pattern   := item (sep item)*
item      := slot | table | literal | group
slot      := "{" name ":" slot_type "}"        {h:hour12}  {n:num}  {d:digits}
table     := "@" table_name                    @clock_cue  @scale  @currency  (alternation of the table's surfaces)
literal   := quoted text or punctuation        "baje"  ":"  "."
group     := "(" pattern ("|" pattern)* ")" "?"?
sep       := " " (whitespace required) | "~" (whitespace optional) | "" (glued)
```

The **slot library** is fixed code, shared by every language. Each slot type has one regex, one parser and one validity check:

| Slot type | Matches | Value |
|---|---|---|
| `num` | `1,20,000` · `120,000` · `2.5` | exact decimal (Indian and international grouping) |
| `int`, `hour`, `hour12`, `min2`, `day`, `month_num`, `year4` | bounded integers | int, range-checked |
| `digits` | `0091`, `4521` | string, leading zeros kept |
| `letters` | `MH`, `SBIN` | string |

Native digits and odd dashes are already normalised by `tokens.pre_clean` before matching.

A full recogniser:

```yaml
id: rec.hi.time.dot_cue
pair: hi-en
kind: TIME                          # reader kind from route.py
pattern: "{h:hour12}.{m:min2}~@clock_cue"
guard:                              # context outside the span, k tokens each side
  forbid_left: "@version_words"     # "version 4.30"
extract: {type: time, h: $h, m: $m}
priority: 40
supports: [hi.time.17@2, hi.time.4@1]
declines: [hi.time.18@1]
```

Table references can carry values: `@period` maps `subah → am`, `raat → pm`; `@scale` maps `cr | crore | करोड़ → crore`.
That is how one recogniser handles native and romanised words at once.

### 4.2 Verbaliser: fact → spoken words, per spec type and language

Verbalisers are separate from recognisers, as `parse.py` and `readings.py` are today. Many recognisers produce `time`; one
Hindi time verbaliser speaks all of them. A verbaliser is an **ordered list of cases**; the first case whose condition
holds is used.

```yaml
id: verb.hi.time.base
for: {type: time, lang: hi}
cases:
  - when: "m == 30 and h in [1, 2]"
    say: [table(half_hour_special, h), "बजे"]              # डेढ़ बजे, ढाई बजे
    from: [hi.time.21@1]
  - when: "m == 30"
    say: ["साढ़े", cardinal(h), "बजे"]
    from: [hi.time.17@2]
  - when: "m == 15"
    say: ["सवा", cardinal(h), "बजे"]
  - when: "m == 45"
    say: ["पौने", cardinal(next_hour(h)), "बजे"]
  - when: "m == 0"
    say: [cardinal(h), "बजे"]
  - say: [cardinal(h), "बजकर", cardinal(m), "मिनट"]
variants:                                                   # also accepted when scoring
  - when: "m == 30"
    say: [cardinal(h), "बजकर", "तीस", "मिनट"]
```

**Atoms** (fixed code): `cardinal`, `ordinal`, `digits` (digit by digit), `decimal`, `year`, `table(T, x)`, `spell`
(letter names), `copy`, `inflect(word, case)`, and a few value helpers (`next_hour`, `h12`). This is the exp2 atom set
plus inflection. **Conditions** use a small expression language over spec fields: `==`, `in`, `<`, `and`, `or`. There are
no loops and no free code.

Tamil endings glued to a fact (`9:40-க்கு`) are recognised as an extra slot `{case:@case_suffix_ta}` and passed to
`inflect`. That is the local question `ta.time.case` in §5.

### 4.3 Number core

The number core (any cardinal: lakh/crore grouping, Tamil joining forms and sandhi) is the one part that can't be
expressed as templates without becoming code.

- **Hindi and Tamil:** reuse `verbalisers/hindi.py` and `verbalisers/tamil.py` as **declared primitives**, as the 18 Nov
  pilot did. The parity claim is then about recognition and phrasing, not about number words; say so in the report.
- **A new language:** a "number core" section of the questionnaire elicits the tables (0–99 or 0–19 plus tens, scale
  words, joining forms). The tables then fill one of a few parameterised schemes: Hindi-like (an irregular 0–99 table
  with sau, hazaar, lakh, crore) or Tamil-like (tens and units with joining forms and sandhi). Assumption to check:
  Bhojpuri fits the Hindi-like scheme with a few table overrides.

### 4.4 Tables

Lexical answers compile to TSVs in the existing format (`#` comments, header row, `|`-separated surfaces), one table per
list: `clock_cue`, `period`, `scale`, `currency`, `half_hour_special`, `case_suffix_ta`, … Each row records the answer
ID it came from.

### 4.5 Pack layout

```
packs/hi-en@<n>/
  recognisers/<family>.yaml      one file per family: time, amount, date, num, pct, id, upi
  verbalisers/<lang>/<family>.yaml
  tables/*.tsv
  depmap.json                    §7.4
  gates.json                     results of every gate, §7.3
  MANIFEST.json                  answer-bank revision, compiler version, hashes
```

## 5. The questionnaire (TODO 2)

### 5.1 Core questions

The core is language-neutral, written once and frozen. It's seeded from three sources in this repo:

1. The spec types and their fields (`readings.py`): each field gets at least one question that makes it observable.
2. The 14 tagger classes (`docs/components/tags.md`): each class that routes to a reader kind gets a section.
3. The most frequent written shapes in English-script agent text (exp1 shape function on `gemma_v1` train): each
   shape above a frequency cut should fall under some core question. A shape that doesn't is a missing question.

Sections, in build order:

| Section | Examples of core questions | Answer kinds |
|---|---|---|
| Number core | numbers 0–99; scale words; decimals; Indian grouping | lexical |
| Time | `4:30`; `4 PM`; 24-hour; part-of-day words; quarter/half words; clock cue words; ranges | pattern+reading, lexical, choice |
| Amount | symbol before / word after; scale abbreviations (`cr`, `L`, `k`); paise; `/-`; per-unit | pattern+reading, lexical |
| Date | day-month; numeric dates and their order; years; financial years; weekdays | all |
| Percent, measure | `%`; units; per-unit (`1.5GB/day`) | pattern+reading, lexical |
| Ordinal, fraction | suffixes (`3rd`, `10वां`, `3வது`); `½`, `2 1/2`; idiomatic halves | pattern+reading |
| Range | joiners (`-`, `to`, `se … tak`); which end carries the unit | pattern+reading |
| ID, phone, UPI | grouping when reading digits; letter names; `@` and `.` words | lexical, choice |

Expected size: 60–80 core questions (an estimate). The section order follows each class's share of facts: MONEY,
DATE and TIME were 59% of facts in the older eval counted in `grammar_build_plan.md` §1.

### 5.2 Follow-up questions (the dynamic part)

Follow-ups are generated by **triggers**, not open-ended by an agent, so each has a reason and can be audited:

| Trigger | Fires when | Generated question |
|---|---|---|
| `residual` | Tagged fact spans in the dev corpus that no approved recogniser matches, grouped by written shape, above a count | "How is `D.D baje` said?" with three real contexts |
| `conflict` | Two recognisers match the same corpus span with **different** facts | A choice question: "In `version 4.30`, is it a time or a decimal?" |
| `variance` | Corpus or speakers give two spoken forms for one fact | "Are both acceptable? Which is the default?" |
| `challenge` | The reviewer finds a counterexample to an answer | The counterexample becomes a new answer to approve or reject |
| `probe_gap` | An approved answer has no reading for one of its probes | "What is said for `1:30`?" |

**Stopping rule:** stop when approved recognisers cover a target share of tagged fact spans in the dev corpus (start
at 95% by occurrence), or when every remaining cluster has fewer than *k* occurrences, or when the speaker-minute
budget runs out. Report what was left.

**Append-only:** discovery can add questions and answer revisions. It can't delete or rewrite a core question.

## 6. Harness 1: answering

### 6.1 Evidence store

| Source | Gives | Use |
|---|---|---|
| Agent-style text: `gemma_v1` train/dev splits; the tagger gives spans and tags | written forms and their frequency | shapes, contexts, residuals, conflicts |
| Text that writes numbers out in native script (exp3 found ~9.5k hi and ~2.8k ta rows in `gemma_v1`) | weak evidence of how things are said | candidate readings |
| Native speaker | how things are said | approval |

Eval sets (`eval/data/clean/`, both splits) and the mid-term handwritten slice never enter the evidence store.

### 6.2 State machine per question

```mermaid
stateDiagram-v2
    [*] --> open
    open --> proposed: answerer drafts answer + evidence + pattern proposal
    proposed --> challenged: reviewer finds counterexample or probe gap
    challenged --> proposed: revision (max 2 rounds)
    proposed --> native_queue: schema-valid, gates G1/G2 pass on its own examples
    challenged --> native_queue: evidence conflicts after 2 rounds
    native_queue --> approved
    native_queue --> unknown
    native_queue --> not_applicable
    native_queue --> rejected
```

Rules:

- The **answerer** and **reviewer** are different open models from different families. PS §4.6 requires open models for
  any model-generated Part 3 data, and the answers become retrieval examples.
- Output is **schema-constrained** (JSON schema per answer kind; the fallback already uses constrained decoding in
  `frontend/fallback/grammar.py`). Each answer is admitted on its own. One bad item never rejects its neighbours.
- An answer about **how something is said** can't reach `approved` from text evidence alone. It needs spoken
  evidence or a native decision (exp3: 49% / 62%).
- **Leakage rule for Hindi and Tamil:** the answerer and reviewer never see `frontend/regex_based/`, its tables or its
  outputs. The hand regex is the ruler only; otherwise the parity result is circular.

### 6.3 Native review

Each review item is a sheet row: question, three contexts, proposed answer, its spoken form, and buttons for
approve, edit, unknown and not applicable. Record minutes per item. Batch by family so the speaker stays in one topic.
Minutes per approved answer is a headline cost number for the transfer claim.

## 7. Harness 2: compiling

### 7.1 Principle

**No language model is used in compiling, apart from one bounded step.** Everything from approved answers to the
pack is deterministic and reproducible from `MANIFEST.json`. The one model step is pattern **generalisation**:
given several approved answers (`4.30 baje`, `5.15 baje`, `11.05 baje`), propose one pattern-language recogniser. The
compiler accepts the proposal only if it passes the gates. If it fails, the compiler falls back to one literal
recogniser per answer. Coverage drops; correctness does not.

### 7.2 Steps

1. Load the latest approved revision of every answer; check the schema.
2. Lexical answers → tables.
3. Pattern answers → recognisers (generalised or literal).
4. Reading answers → verbaliser cases, ordered most specific first.
5. **Overlap scan:** run every recogniser over the dev corpus spans. When two recognisers match one span with different
   facts and no guard or priority separates them, emit a `conflict` question (§5.2) and leave both out until answered.
6. Run the gates; write the pack, depmap, gates report and manifest.

### 7.3 Gates

| Gate | Check | On failure |
|---|---|---|
| G1 positives | Every approved answer's written form, in context, gives a reading in its accepted variants | Reject the rule (or the generalisation) |
| G2 counterexamples | Every recogniser declines the counterexamples its answers cite | Reject the rule |
| G3 value sweep | Mutate the values in each positive (`4:30` → `7:45`, `11:05`); the reading must change accordingly and keep the fact (checked by the numeric checks in `frontend/retrieval/constraints.py` where they apply) | Reject the rule |
| G4 replay diff | Run the new pack and the previous one on all dev corpus spans; list every changed output | Changes go to review; nothing changes silently |
| G5 reproducibility | Rebuilding from the manifest gives a byte-identical pack | Block the release |

The compiler may not edit an answer to pass a gate, and may not call Gemma to fill a gap at build time.

### 7.4 Dependency map (the Q : rule map)

A directed graph stored as edges:

```json
{"pack": "hi-en@7", "edges": [
  {"from": "answer:hi.time.17@2", "to": "rec:rec.hi.time.dot_cue",   "role": "supports"},
  {"from": "answer:hi.time.18@1", "to": "rec:rec.hi.time.dot_cue",   "role": "declines"},
  {"from": "answer:hi.time.17@2", "to": "verb:verb.hi.time.base#1",  "role": "defines"},
  {"from": "answer:hi.num.core@1", "to": "table:hi_num_0_99",        "role": "defines"},
  {"from": "table:hi_num_0_99",    "to": "verb:verb.hi.time.base",   "role": "used_by"}
]}
```

- **Backward (trace):** output → verbaliser case + recogniser → answers → evidence rows and who approved them.
- **Forward (impact):** an edited answer → every recogniser, case and table that depends on it → the dev spans whose
  output may change. Only those are rebuilt and replayed in G4.

## 8. Runtime

### 8.1 Commit rule

A false match is worse than a miss, because it skips the fallback. For a span of reader kind `K`:

1. Collect recognisers of the pair and kind whose pattern matches the **whole** span.
2. Drop those whose guard fails on the context.
3. None left → escalate, reason `miss`.
4. Some left and they all extract the **same fact** → read it with the highest-priority verbaliser.
   Different facts → escalate, reason `ambiguous`, passing the candidate facts as constraints for the fallback.
5. The verbaliser has no case or table entry for the value → escalate, reason `reader_gap`.

Escalation goes through the existing `Escalator.decide(..., parse_fail=[(s, e, TYPE)])`, with the reason added.

### 8.2 Fallback

Approved answers are exported as rows in the format `frontend/retrieval/bank.py` expects (`id`, `orig`, `tag`, `lang`,
`reading`, `provenance`, `review_status`). Two changes are needed:

- `bank.provenance_ok` today admits only open-model teacher and judge readings on public-corpus text. Native-approved
  answers need a new provenance kind, reviewed as a separate change.
- Retrieval should prefer examples from the same recogniser family, then the same written shape.

The model stays Gemma 4 E4B with frozen weights. Its outputs go through the existing fact checks.

### 8.3 Trace record (every fact span)

```json
{"reply": "r123", "span": [5, 14], "text": "4.30 baje", "tag": "DATETIME", "lang": "hi",
 "pack": "hi-en@7", "path": "rule", "rec": "rec.hi.time.dot_cue", "verb": "verb.hi.time.base#1",
 "answers": ["hi.time.17@2"], "fact": {"type": "time", "h": 4, "m": 30}, "out": "साढ़े चार बजे"}
```

For the fallback path: `reason`, retrieved answer IDs, model and prompt version, and the check outcome.

## 9. Correction loop (the editor agent)

1. **Report:** a wrong reading from native listening, `docs/wrong_cases.md`, or an eval miss.
2. **Trace back** with the dependency map. If the tag or span boundary is wrong, it goes to the tagger owner; this loop
   doesn't handle tagging errors.
3. **Draft:** the editor agent turns the report into answer changes only: a new positive, a counterexample, a revised
   reading or a choice. Example: *before `baje`, `4.30` is साढ़े चार* (`hi.time.17`) and *leave `version 4.30` alone*
   (`hi.time.18`).
4. **Confirm:** a native approves the draft.
5. **Rebuild forward:** recompile only what the dependency map marks as affected; run G1–G5.
6. **Show the diff:** before and after on sibling forms (`5.30 baje`, `version 5.30`) and on every changed dev span.
7. **Refresh the fallback:** rebuild the retrieval index and replay fallback cases near the edit. In the bank audit
   reported in `opinions-astra.md`, 21 of 27 regressions were lira prices: corrected comma-decimal examples taught
   Gemma to misread a thousands dot. Both paths must be tested after every edit.
8. **Release** the pack and the index together under one version.

## 10. Evaluation

All runs use gold spans first (`eval/runner` oracle mode), so renderer errors are separate from tagger errors. Tuning
uses validation (614 hi-en / 573 ta-en rows); test (269 / 250) is opened once.

| ID | Question | Systems compared | Metrics |
|---|---|---|---|
| E1 | Does the compiled pack match the hand regex on a family? | hand regex · pack alone (misses → `baseline_reading`) · pack + Gemma fallback · pack + hand-regex fallback | share committed, fact accuracy of committed spans, overall fact accuracy, fallback calls per reply, p50/p95 latency |
| E2 | Does the **dynamic** part help? | core questions only · core + follow-ups | the same, plus questions added and speaker minutes. This tests the claim that follow-ups give better results |
| E3 | Does native review matter? | corpus-only answers (approved by the reviewer model) · native-approved | the same |
| E4 | Is a correction cheaper and safer? | edit answers + rebuild · edit `tags/*.py` directly | minutes per fix, regressions caught, regressions shipped |
| E5 | Does it transfer? | new pair (Bhojpuri–English time + amount), questions and compiler frozen | core reuse %, local questions added, speaker minutes, accuracy on unseen replies judged by a second speaker |

Fact accuracy is judged separately from exact string match, against accepted variants; audio claims need blinded
native listening. End-to-end runs with the tagger come only after E1.

## 11. Code layout

A new opt-in component under `frontend/`, following the AGENTS.md layout rules:

```
frontend/questionnaire/
  README.md
  schema.py            Question, Answer, Recogniser, Verbaliser records + JSON schemas
  patterns.py          pattern language → regex; the slot library
  atoms.py             verbaliser atoms and the condition language (number core = existing verbalisers)
  compile.py           answers → pack, overlap scan, depmap
  gates.py             G1–G5
  runtime.py           match / read with the commit rule, trace records
  discover.py          triggers → follow-up questions
  edit.py              trace back, impact forward, replay diff
  export_bank.py       approved answers → retrieval bank rows
  harness/             answerer / reviewer / generaliser drivers (reuse retrieval_research/llm.py)
  data/
    questions/core/*.yaml
    answers/<pair>.jsonl
  tests/
  experiments/<run>/   one folder per harness run, README first; LOGBOOK entry after each run
```

Paths go through `shared/paths.py`, randomness through `shared.rng.rng_for` with seed 4. The default renderer is
unchanged; the pack is enabled by a flag on `render`.

## 12. Build order

The end-term is **4 Dec 2026**. This won't be ready for the internal freeze, so treat it as a separate study for
the report: one family done properly beats eight half-built.

| Phase | Work | Exit check |
|---|---|---|
| 0 (½ day) | `schema.py`, `patterns.py`, `atoms.py`, `compile.py` with G1/G2; **hand-write** ~15 TIME answers for hi-en and compile them | The pack reads every probe of the hand-written answers; unit tests pass. No model involved yet |
| 1 (1 day) | Harness 1 on TIME hi-en: answerer + reviewer from the corpus; one native session; `runtime.py`; E1 on TIME validation spans | **Decision point.** Near parity: continue. Far off: stop and write up what failed |
| 2 (1 day) | `discover.py` (residual + conflict triggers); E2 on TIME; start AMOUNT with the declared number core | E2 measured |
| 3 (1 day) | `edit.py`, trace records, bank export; the `4.30 baje` correction demo; E4 on a handful of real misses | Demo recorded with diffs |
| 4 (1 day, if time) | E5: Bhojpuri–English TIME with gold spans, or Tamil–English TIME | Speaker minutes and accuracy reported |

## 13. Risks

| Risk | Mitigation |
|---|---|
| Open models produce invalid or poorly cited answers (18 Nov) | Schema-constrained decoding, admission per item, literal fallback in compiling |
| Patterns over-generalise and match wrongly, skipping the fallback | Whole-span match, guards, unique-fact commit rule, G3 value sweep, G4 diff |
| Native time is the bottleneck | Batch by family; agents pre-fill; measure minutes and report them |
| Parity on hi/ta leans on the reused number core | Declare it; the language-agnostic claim covers recognition and phrasing |
| Leakage from the hand regex into answers | Answerer and reviewer never see `regex_based/`; record what each prompt contained |
| It is read as the learned contribution | Frame it as the renderer next to the trained tagger (§0) |

## 14. Decisions needed

1. **Native speakers:** who is available for Hindi, Tamil and Bhojpuri, and for how many minutes.
2. **Models:** which open models answer, review and generalise. The 18 Nov pilot used Sarvam-M as the writer; the original
   harness used DeepSeek, GLM and Kimi.
3. **First family:** TIME is recommended. It's small and bounded, has clear idioms (साढ़े, सवा, पौने, डेढ़, ढाई), and
   includes the `4.30 baje` example.
4. **Hand-regex fallback:** whether the shipped system may fall back to the hand regex. Allowing it helps accuracy but
   weakens the claim that the renderer is built only from the questionnaire.
