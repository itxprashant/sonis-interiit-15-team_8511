# Sprint plan: a two-level tagger, its data and its renderer (2026-11-18 night -> 2026-11-19 14:30 IST)

Autonomous run. The state file `docs/plans/sprint_state.md` (now archived as `sprint_state_v5.md`) held live status; this file holds the plan and changes only
through dated "Plan change" lines at the bottom.

## 0. What we already know (do not redo)

| Fact | Source |
|---|---|
| Most "tagger errors" on the eval are definition mismatches: word-joined ranges (3 of 57 tagged RANGE; symbol ranges 32 of 34), short forms (0 of 129), names inside addresses, fraction + unit, scores, web addresses, PAN/SIM | `docs/reports/tagger_error_analysis.md` §1.1 |
| Without the mismatches the tagger is at 98.4 % on facts, 97.4 % on names. Real losses: 17 of 865 test facts, 24 of 292 hand-written | same, §3 |
| Real misses: joiner `to` read as Hindi/Tamil, reading language of ORDINAL/FRACTION/MEASURE (69-92 %), bare numbers that need context, out-of-domain codes, ID extent, capitalised/comma names | same, §2 |
| `tag_ok` is too lenient: 18 of 24 hand-written facts lost by tags are marked ok | same, §1.2 |
| Confidence does not catch the systematic errors (70 % of wrong RANGE tokens >= 0.95) | same, §2.7 |
| In gemma_v1, 94.8 % of the 2,434 word-joined ranges follow v3e ("two facts + PLAIN joiner"). The labels are consistent, but they use a different definition from the eval | LOGBOOK 2026-11-15 |
| Prompt v4a exists (eval-aligned ranges, named hard cases) but has never been run; class questions still open | `dataset_generation/data/tagging_v2/README.md` |
| First vs mean subword pooling: 90.3 vs 89.5 fact F1 (one seed each). Pooling is not the bottleneck | The cluster `member_a/tagger_pooling/out/*/SUMMARY.md` |
| A re-typing classifier on hidden states did not help (95.97 -> 95.85) | `docs/part3_overview.md` §5 |
| FRACTION has 113 spans in all of gemma_v1; RANGE 6.7k; ORDINAL 6.3k | `tagging_pool/stats.md` |
| gemma_v1 train contains 30,409 `claude_synth_*` rows. PS: model-generated Part 3 training data must come from open models | `docs/reference/ps.md` l.280 |
| LLM judge (Gemma 31B, xgrammar) is a better audit than the strict list; known flaws: span verdict over-credits out-of-pair script, reply gate over-penalises non-item reading choices | LOGBOOK 2026-11-15 (judge) |

## 1. Goals (what "done" means at 14:30)

| # | Goal | Evidence at the end |
|---|---|---|
| G1 | **Failure dossier**: every way the tagger fails, split into (a) definition mismatch, (b) data scarcity, (c) model error, (d) gold noise, (e) renderer loss; plus a full rule-by-rule diff of the four definitions (eval generator NORMALISE/CHECK prompts + `eval/data/README`, labelling prompt v3e, v4a, what `route.py`/readers assume) | `docs/archive/reports/tagger_failure_dossier.md`, built on validation only, with a table of every disagreement and its decision |
| G2 | **Two-level tag schema v5**: a small root set (span extent + family + reading language) and sub-tags/attributes per family, each one justified by a downstream failure it fixes. Range as composition (endpoints + connector + shared unit). | `docs/tags_v5.md`, `shared/semiotic.py` additions (new names, old set untouched), mapping old -> new, an **oracle** number: gold v5 tags through the renderer vs gold 14-class tags |
| G3 | **Dataset gemma_v5**: audited and relabelled real rows (no Claude-written text), fresh Gemma-written agent replies for the data mix, explicit confusers ("feels like C, is not C") for every class | The cluster `member_a/tagger_v5/data/`, manifest (teacher checkpoint, prompt sha1, decode settings, sizes), stats per class x pair x source |
| G4 | **Trained two-level tagger** with a controlled comparison against a flat tagger (same encoder, data, seed) | `tagger/experiments/two_level/` results table: root span F1, sub-tag accuracy, reading-language accuracy, e2e facts/names in text on validation, hand-written set, speed |
| G5 | **Data-mix ablations and a scaling curve** | same folder: per-class F1 vs training size (log-spaced), mix arms table |
| G6 | **Renderer fitted to v5**: `route.py` v5 adapter and the readers that use the new information (range composition, code read style, short-form expansion, unit kinds) | `regex@decode` and `@e2e` on validation, before/after; `docs/maintaining.md` invariant checked (old path unchanged) |
| G7 | **LLM judge kept and improved**: judge in every e2e comparison; fix the two known flaws; calibrate against a hand-read sample | judge v2 numbers next to strict for every arm; LOGBOOK entry with agreement on the hand-read sample |
| G8 | **One final test-split run** of the winning configuration vs the mid-term system, then report + docs | `docs/reports/tagger_v5_sprint.md`, LOGBOOK entries, docs updated |

Stretch: sub-tagger as a separate small model; streaming (few-word lookahead) variant of the root tagger; rule-computed vs learned reading language.

## 2. Guidelines for the run

**PS bounds**
- Every training token and every training label comes from **Gemma 4 31B (open) or from deterministic code**. Claude (me or a
  subagent) writes code, prompts, briefs, checks and audits; it never writes a training sentence or edits a training label by hand.
  An audit finding becomes a prompt change or a code rule, then the data is regenerated. `claude_synth_*` rows are dropped.
- The contribution stays learned: every rule placed next to the tagger gets an ablation row (with / without).
- Freeze and record for every generator/labeller: checkpoint path + hash, prompt sha1, decode settings, seed, size.

**Data hygiene**
- Tune and read examples on `validation` only. `test` is touched once (G8). The hand-written set is read only for aggregate numbers
  (it is our contributed test set); its misses become generic data briefs, not copied text.
- Synthetic generation reuses `eval/generator` machinery (briefs, samplers, traps) with a **different RNG namespace**, disjoint value
  pools and disjoint name lists, then a decontamination check (8-gram and fact-value overlap against `eval/data/clean` and the
  hand-written set).
- `eval/data/raw*` frozen; any eval gold change goes through `patches.jsonl` and `python -m eval.curation.clean`. The v5 eval gold is a
  **derived** layer (mapping + Gemma v5 labels + reviewed disagreements), stored as its own file, never written into `clean/`.

**Engineering**
- Branch `tagger-v5-sprint` (user's instruction for this sprint overrides the usual "commit on main"). Commit at each milestone M1-M8;
  never push. Seed 4 through `shared.rng.rng_for`. JSONL `ensure_ascii=False, sort_keys=True`. Paths in `shared/paths.py`.
- New code lives in `tagger/experiments/two_level/`, `dataset_generation/data/tagging_v5/`, `frontend/regex_based/` (new adapter
  beside `route.py`, old path untouched until the ablation says otherwise), `eval/experiments/...`.
- The cluster: `docs/cluster.md` rules. Debug-queue smoke, then `standard`. Sandbox `member_a/` only. Batch many short training arms into one
  GPU job. Every job gets a LOGBOOK entry (id, queue, walltime, sha).
- Never publish anything (AGENTS.md). No HF uploads, no public anything, no outside posts.

**Subagents**
- Sonnet for sweeps, audits, sample reading, doc drafting, test writing; Haiku for counting/grep/format jobs. I keep design decisions,
  experiment design, and reading results. Each brief names files, the question, and the output file to write; agents write results
  to files, not into my context.
- No multi-agent Workflow unless the user approves it (memory rule).

**Context management**
- `docs/plans/sprint_state.md` is the single source of live truth: current phase, decisions (with why), running jobs (id, what,
  expected end), results so far (numbers + file paths), next 3 actions, open questions. Updated at every milestone, every job
  submit/finish, and before any large read. After a compaction, read it first, then the last LOGBOOK entries.
- Findings go straight into their durable doc (dossier, `tags_v5.md`, experiment READMEs, LOGBOOK) the moment they exist, not
  at the end.
- Large outputs never enter context: scripts write tables to `outputs/<exp>/`, I read the summary lines. Subagents return <= 300 words.
- Budget: aim to compact at about 250k tokens (setting in the start instructions). Before a compaction point I update the state file.

**Decision rule when stuck**: prefer the cheaper experiment that answers the question; if a job fails twice, log it, park it,
move to the next item; never block the critical path (Gemma generation and labelling) on analysis.

## 3. The schema redesign: working hypothesis (to be tested, not assumed)

Root level (one tagger, BIO spans + per-token `lang`): candidates
`PLAIN · NAME · NUM (anything read as a quantity) · CODE (read character by character / spelled) · ABBR (title, short form)`
possibly keeping `MONEY`/`DATETIME` separate if the data says the root needs them for extent.

Sub-level, per family (heads on the span representation, or a second model):

| Family | Sub-tags / attributes (candidates) | Downstream failure it targets |
|---|---|---|
| NUM | kind: money, measure, date, time, year, duration, cardinal, ordinal, fraction, percent, score/ratio, model number, dose; **structure**: single, range (symbol / word-joined / juxtaposed), list, approx; endpoint roles (from, connector, to, shared unit) | word-joined ranges, joiner language, lost shared unit, `Metformin 500`, `178/6`, `2½ din`, durations vs clock |
| CODE | kind: phone, OTP/PIN, account/PNR, vehicle, IFSC/PAN, email/UPI, URL, technical string, acronym; **read style**: digits singly, pairs, groups, words inside | `localhost:8080`, `DL 3C AB 4567` extent, `KA 05 MJ 2026` split, `UHID`, helplines `1930` |
| NAME | person, place, org/brand, product; title attached | places on hand-written set (PS counts them), transliteration route |
| ABBR | title, short form (expand), acronym spelled, acronym as word | `Opp.`, `A/c`, `PAN`/`SIM`, `Lt. Col.` |
| all | reading language (learned vs computed by the v3e rule from plain-word langs) | ORDINAL/FRACTION/MEASURE reading language |

The meta-pattern sweep (P1) can add or remove rows here. Every row must name the failure it fixes and the reader that consumes it.
Rows nothing downstream uses are dropped.

## 4. Experiments

**E0 oracle (cheap, first):** map the eval gold to v5 (rule + review) and run gold v5 tags through a v5-aware renderer vs gold
14-class tags. This is the ceiling of the redesign before any training. If the ceiling gain is small, the sprint shifts weight to
data and to the renderer.

**E1 controlled comparison** (same MuRIL, same sentences, seed 4, add one thing at a time; the user's ladder):
1. flat 14-class on gemma_v1-minus-claude (current recipe, reference)
2. flat v5-fine (all leaf tags as one flat set) on gemma_v5
3. + targeted data (weak classes, confusers): the scarcity control
4. + class-balanced sampling or focal loss
5. two-level: root head + sub-heads on the same MuRIL (multi-task)
6. two-level: root MuRIL + separate sub-classifier (small encoder on span + context)
7. range as composition vs range as one class

**E2 data mix** (short proxy runs, then confirm the top 2 on the full set):
- scaling: 5k, 10k, 25k, 50k, 100k, 200k, all; per-class F1 curves, log-fit
- real only / synth only / real + synth at 10, 25, 50 %
- confuser share 0 / 5 / 15 %
- class-temperature sampling alpha in {1, 0.5, 0.3}
- leave-one-source-out for the big sources (tanglish, cucom, comi, sangraha)
- label source: v3e-relabelled-by-rule vs full v5 Gemma retag (is the expensive retag needed?)

**E3 judge** (G7): judge v2 prompt fixes (out-of-pair language as an explicit per-span verdict; "non-item misread" vs "rewritten"
in the reply verdict), controls (oracle, raw, cut) rerun, agreement with a hand-read sample of strict/judge disagreements on
validation; then judge columns for every e2e arm.

Metrics everywhere: per class x pair; root span F1 (exact extent), sub-tag accuracy on gold spans, reading-language accuracy per
class, e2e facts/names/others in text (strict + judge), a stricter `tag_ok` (one run, gold extent, gold class), ms/reply.
Paired bootstrap over replies for every A/B (Appendix A style CI).

## 5. Timeline (IST; T0 = start)

| Window | Phase | Main outputs | Milestone |
|---|---|---|---|
| T0 - T0+0:30 | setup | branch, state file, the cluster dirs, a validation tagger run submitted (current V2 on `validation` + hand-written labels pulled back) | M0 |
| T0 - T0+3:00 | P1 forensics | definition diff (4 sources), failure dossier on validation, meta-pattern sweep over gemma_v1 + eval + hand-written + harvest pool (Sonnet agents) | M1 dossier committed |
| T0+1:30 - T0+3:30 | P2 schema | `tags_v5.md`, mapping, E0 oracle | M2 schema + oracle |
| T0+2:30 - T0+6:00 | P3 data (critical path) | v5 labelling prompt; acceptance on validation vs derived gold; Gemma generation briefs (weak classes + confusers); Gemma jobs launched **by T0+4:00**; deterministic relabel of gemma_v1 as a fallback dataset ready by T0+4:00 | M3 data v5 |
| T0+4:00 - T0+10:00 | P4 training | E1 ladder, E2 mix + scaling (batched jobs) | M4, M5 tables |
| T0+3:00 - T0+11:00 (background) | P6 judge | judge v2, calibration sample | M6 |
| T0+8:00 - T0+12:30 | P5 renderer | v5 adapter + reader changes, e2e on validation, ablations | M7 |
| T0+12:30 - 14:30 | P7 close | single test run of winner vs mid-term, report, docs, LOGBOOK, cleanup | M8 final commit |

Hard stop rule: at 13:15 IST no new experiments start; whatever is not finished is written up as "not done" with the next step.

## 5b. What we take from Member C's branches (audited 2026-11-18, read-only)

Sources: `origin/member_c-retrieval-research` (103 commits, 18 Nov; a parallel agent is still working there: **never commit, push or
rebase onto it**, copy files into our branch instead) and `origin/main` (Member C's "plain fixes", `spelling_ranker/`). Audit notes:
scratchpad `audit_editor.md`, `audit_retrieval.md`; the summary below is the durable copy.

| Item | Verdict | How it enters the sprint |
|---|---|---|
| origin/main "plain fixes": short forms expanded only when tagged ABBREVIATION, units only inside MEASURE/FRACTION | **keep, measure** | It moves short-form/unit decisions from rules to the tagger, which is what schema v5 is for. With today's tagger (0 of 129 short forms tagged ABBREVIATION) it probably **stops** expanding `A/c`, `Opp.`, `Govt.`. E2e ablation on validation: {old route, plain fixes} x {V2 tagger, v5 tagger} |
| Operation inventory of the editor (`frontend/editor/facts.py`): COPY / QUANTITY / DIGITS / MONEY / ORDINAL with exact facts (rationals, digit strings with leading zeros, currency + scale) | **adapt** | NUM sub-tags: DIGITS vs QUANTITY is a context decision (`0804` as code vs 804); COPY = do not read. Feeds `tags_v5.md` |
| Same-word role interventions (`dataset_generation/data/pronunciation_editor/{context_scope,role_constructions,role_frames}.py`): one digit string in both roles, swapped cue phrases, both orders, zero insertion; first/last/nearest/bag-of-words shortcut controls; family-level splits | **adapt the method** | Recipe for confusers in the Gemma generation briefs + a diagnostic eval with the shortcut baselines. Their templates were agent-written (no native review), so they are not used as training text |
| Execution equivalence (several spoken forms are all correct) | **adapt** | scoring of sub-tags end-to-end |
| `frontend/retrieval/source_reader.py` (literal MONEY reader that keeps native words, decimals, foreign currency; abstains to regex): 542 -> 562 / 600 on corpus spans, judge proxy | **adapt, measure** | E2e on `eval/data/clean` validation (strict + judge) as its own ablation row, opt-in; it is a rule, so it sits beside the tagger |
| Judge ideas: decode facts before the verdict; deterministic literal guard (changed digits, lost leading zero, lost decimal) reported raw vs guarded; mutation controls (phone, zero, decimal, scale, currency) in both answer orders with per-suite pass gates; hash-bound requests | **adapt into G7** | Our judge (`eval/runner/judge.py`, `eval/scoring/llm_judge.py`). Their judge is a separate per-span MCQ system and fixes neither of our two known flaws |
| `frontend/retrieval/constraints.py` (literal guard) | **adapt** | the deterministic veto above |
| Learned editor on frozen Sarvam-M (24B baseline model, 20k-1.3M trained head; constructed cohorts only; numeric gain ~0 vs repaired index head; Tamil context worse) | **drop as a model** | cited in the report as a negative result |
| MuRIL LoRA retrieval scorer, agentic grammar, compiler probe | **drop** | no gain in their own numbers |
| campaign/cycle controllers, 2.4 MB `docs/wrong_cases.md`, AGENTS.md research bullets, `hello_world.txt` | **drop** | not merged |
| `spelling_ranker/` (origin/main, Member B) | **keep** (merged with origin/main) | not tagger work; untouched |

Their 30,409-row `claude_synth` warning agrees with §0: gemma_v5 drops those rows.

## 6. Risks

| Risk | Plan B |
|---|---|
| Gemma generation/labelling throughput too low | label only rows that contain a digit, capitals, `@`, a title or a NAME (fact-free rows map deterministically); measure rows/s in the smoke and size the job from it |
| Gemma does not follow the v5 prompt (acceptance fails) | deterministic relabel of v3e labels + Gemma only for sub-tags on spans (short prompts) |
| The cluster queue wait | submit Gemma jobs early; batch training arms; keep CPU work (analysis, renderer) running meanwhile |
| Two-level does not beat flat | still a result: report it with the oracle and the per-class table; keep whichever wins |
| Derived v5 eval gold is noisy | report on the subset where the mapping is deterministic, plus the reviewed rest separately |

## Plan changes

(dated one-liners)
