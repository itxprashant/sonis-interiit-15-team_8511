# Final tagger run: relabel, clean, augment, train two variants (plan, 28 Nov)

Self-contained plan for a fresh session. Repo `~/projects/rime-v5r`, branch `merge/v5-prosody-questionnaire`
(do not touch `~/projects/rime`: it is the prosody checkout with uncommitted work). Read with it:
`docs/plans/final_tagger_conventions.md` (the labelling rules, from the gold audit), `AGENTS.md`, `docs/cluster/cluster.md`,
`docs/components/tagger.md` ("Final tagger: m_ind"), `tagger/experiments/attr_v6/train.py`, `shared/tags_v6.py`,
`dataset_generation/data/tagging_v5/prompt.py`, `dataset_generation/data/tagging_v6/README.md`, `frontend/renderer/README.md`.

## 0. Decisions already taken (Member A, 28 Nov)

| # | decision |
|---|---|
| D1 | Final system = m_ind architecture (MuRIL + level-1 CRF + per-family level-2 heads) + the span renderer (`frontend/renderer/`). One final training run. |
| D2 | Train **two variants in parallel** and keep the better one: **A** language inside the level-1 CRF labels; **B** a separate language head. Make every change B needs. |
| D3 | Language labels are **relative: `native` / `en`**. The PS pools and samples Part 3 replies per language pair (`ps.md` §4.6, Appendix A `part3_replies_hi-en`, `part3_replies_ta-en`), and the runtime already gets `pair` (`render(raw, labels, pair, ...)`), so `native` = hi in hi-en, ta in ta-en. A new pair (bn-en) needs no new class. |
| D4 | Keep the good rows of the current training data and **augment**; do not rebuild from scratch. |
| D5 | Relabel **all eval sets** (validation, test, dev-R, handwritten 100) to the current tag system. Gold tags are written `PARENT.CHILD` (below). |
| D6 | Context subheads: `ORDINAL.form`, `SCORE.relation`, `ID.form`, `EMAIL.owner`, `MEASURE.glued` (the 6-value one; not `MEASURE.dimension`). `SHORT.sense` is **out** (short-form senses stay in the renderer). |
| D7 | CuCom rows are kept. |
| D8 | 30k steps, checkpoint every 2k, loss curves plotted, 3 seeds, checkpoint picked on v5_dev. |
| D9 | The gold audit reads all validation and dev-R rows (done: 8 Sonnet readers, `outputs/gold_audit/`). |
| D10 | Synthetic data: quality gates + "crazy diversity"; situations inspired by the handwritten 100 (situations only, never their sentences or values). |

Hard rules that still hold: never publish anything; Claude never writes training text (Gemma / Qwen / Sarvam write it, Claude
writes briefs, code, audits); drop `claude_synth*`; V2_s1234 and `out4_1b_r4` never ship; tune on v5_dev / dev-R, never on
validation; test is read once, at the end, for the chosen system; subagents are sonnet or haiku; commit only when asked, no
co-author line, never `git add -A`; the cluster: `docs/cluster/cluster.md`, sandbox `.../workdir/member_a/`, debug smoke then `standard -P PROJECT`.

## 1. Label format: `PARENT.CHILD[.VALUE]`

Every gold and training token label is one string, BIO-prefixed so that two adjacent facts stay two spans (audit B26):

```
O                      plain word
B-NUM.MONEY            first token of a MONEY span;  I-NUM.MONEY  the rest
B-NUM.ORDINAL.fem      a context value is the third part (absent = default)
B-CODE.ID.as_number    B-NUM.SCORE.by    B-CODE.EMAIL.person    B-NUM.MEASURE.metre
B-ABBR.SHORT           B-ABBR.TITLE      B-NAME                 (NAME has no child)
```
plus `lang` per token: `native` or `en` (stored on disk as `hi`/`ta`/`en`, the relative form is computed with the row's `pair`).

| PARENT | CHILD (leaf) | context subhead | values |
|---|---|---|---|
| NUM | MONEY, MEASURE, DATETIME, RANGE, SCORE, CARDINAL, ORDINAL, FRACTION (8) | ORDINAL.form | default, fem, obl, date |
| | | SCORE.relation | default, for, out_of, by, ratio, versus |
| | | MEASURE.glued (N + one letter, glued or spaced) | default, metre, minute, km, karat, litre |
| CODE | PHONE, EMAIL, ID, LETTERS (4) | ID.form | default, as_number, address |
| | | EMAIL.owner | default, person |
| ABBR | TITLE, SHORT (2) | | |
| NAME | (1) | | |

Shape gates (code, in the schema module): `ORDINAL.form` by language (hi: all four; ta: default/date; en: default);
`SCORE.relation` by separator (`/`, `:`, `-`, `x`, `vs`); `ID.form` by shape (as_number: short all-digit; address: `x/y`, `12-3-456`);
`EMAIL.owner` needs an alphabetic local part; `MEASURE.glued` needs number + a single unit letter. The gate defines which values are
legal; the prompt states the same gates (fixes the v6 `as_number` mismatch: 11,911 Gemma labels, 1,142 legal).

Code: new `shared/tags_v7.py` (do not edit `tags_v6.py` in place): `PARENTS`, `LEAVES`, `SUBHEADS` {name: values}, `gate(subhead, span_text,
lang) -> allowed values`, `to_label(leaf, value, bio)`, `parse_label(str)`, `to_v16(label)`, `to_v14(label)`, `relative(lang, pair)`,
`absolute(rel, pair)`. Tests in `shared/tests/test_tags_v7.py` (round trip v16 <-> v7 on 20k gemma_v1 rows, gates, BIO split).
Keep `shared/semiotic.py` untouched; the renderer bridge reads v7 labels (`frontend/renderer/spans.py`).

## 2. The two variants

Shared by both: MuRIL-base (`google/muril-base-cased`), span vector `[first, last, mean, mean of +-3 context words]` (4H = 3072),
level 2a leaf head per family (NUM 8, CODE 4, ABBR 2), level 2b five independent subheads (3072 -> 256 -> n each), subhead runs only on spans
of its leaf (gold leaf in training, predicted leaf at decode), masked by the gate.

| | Variant A: language in the CRF | Variant B: separate language head |
|---|---|---|
| level-1 CRF labels | `O-native`, `O-en`, `{B,I}-{NUM,CODE,ABBR,NAME}-{native,en}` = 18 | `O`, `{B,I}-{NUM,CODE,ABBR,NAME}` = 9 |
| language | part of the CRF tag | **language head**: plain token -> token vector -> 2-way; fact span -> span vector -> 2-way (one decision per span) |
| a span's tokens share one lang | by the CRF (B/I of one lang) | by construction (span-level decision) |
| new language pair | no new labels (relative) | no new labels (relative) |

Both are relative (`native`/`en`), so the comparison isolates "where language is predicted", not the label set. (Today's m_ind is A with
absolute hi/en/ta = 27 labels; it is the baseline row, not a variant.)

Trainer: extend `tagger/experiments/attr_v6/train.py` into a new experiment `tagger/experiments/final_v7/train.py` (copy, do not
change attr_v6's frozen behaviour) with `--variant A|B`. Changes:
1. Loader reads v7 rows (`labels` BIO `PARENT.CHILD[.VALUE]`, `langs`, `pair`); drops `source` starting `claude_synth`; applies gates
   (illegal value -> default, counted); computes relative lang from `pair`.
2. Variant B: CRF over 9 labels; `LangHead` (token: Linear(H, 2); span: Linear(4H, 2)); loss = CRF NLL + leaf CE + subhead CEs + lang CE.
   Variant A: CRF over 18 labels; no lang head.
3. Losses: each subhead's CE averaged over its own spans, then summed (`--lambda-sub`); sqrt inverse-frequency class weights per head;
   label smoothing 0.05; partial labels (a set of allowed values when Gemma and Qwen disagree): `-logsumexp(allowed) + logsumexp(all)`;
   ambiguous-surface spans weighted 3x in their subhead (MEASURE.glued only).
4. Sampling: row weight `w = (1/freq(rarest leaf in row))^0.5`, capped at 5x; source temperature so real rows are >= 40% of a batch.
5. Checkpoints every 2k steps (`ckpt_<step>.pt`, keep all), loss log every 50 steps (`loss.jsonl`: CRF, leaf, each subhead, lang, total),
   dev score at each checkpoint on v5_dev (span F1 per leaf, macro-F1 over leaves, subhead accuracy + macro-F1, lang accuracy for plain
   words and for facts) -> `dev.jsonl`; `plot.py` draws smoothed loss curves and dev curves (PNG) per run and an A-vs-B overlay.
6. `--load ckpt --items X --out Y`: decode to v7 labels + per-span probabilities (`attr_p`, `lang_p`).
7. Fix the end-of-run loss spike seen in m_ind (0.31 at 9,800 -> 1.62 at 10,000): log per-batch loss, clip grad norm 1.0, linear decay to 0
   ends at the last step; the pick is by dev, never "the last step".

Runs: 2 variants x 3 seeds (4, 5, 6) x 30k steps, bs 32 (~0.13 s/step -> ~65 min each, ~6.5 GPU-h). One batch array or six jobs on
`standard`, after a debug smoke of both variants (200 steps, checkpoint + dev + plot work).

## 3. Eval relabelling (all eval sets)

Order: conventions approved -> validation + dev-R from the audit findings -> test and handwritten by script + blind LLM read -> rescore.

**3.1 Conventions: settled 28 Nov** (`final_tagger_conventions.md` §D): vehicle numbers digit by digit, `x/y` house number "122 by 79", `'26` "twenty six", A1 + A2 + B4 approved.
A1 yes (one RANGE incl. the joiner), A2 yes (short forms SHORT), B4 `Dr.` without a name = SHORT ("doctor"), vehicle numbers read
in digit pairs after the state letters (`MH 12 AB 1234`: em ech twelve ay bee twelve thirty four) is the most common accepted reading
but **ask Member A** (it changes facts, not tags), `x/y` house number "122 by 79" (ask), `'26` "twenty twenty six" in the reply's language.

**3.2 Validation (1,187) and dev-R (1,312)**:
1. `eval/curation/clean.py apply_patch`: allow `tags` / `langs` / `labels` (v7) fields in a patch (today only text/facts/others/names/normalised);
   add a `labels_v7` field to every clean row (derived by `to_v7` from the 14-tag gold + facts when not patched).
2. Script `eval/curation/relabel_v7.py`: reads `outputs/gold_audit/*.jsonl`, keeps `confidence: high` findings of kinds tag/edge/missed/spurious/lang
   that agree with the conventions sheet, and writes v7 label patches (validation -> `patches.jsonl`; dev-R -> `eval/data/devr/patches.jsonl`,
   new, applied by `eval/data/devr` build). Convention rules (B1-B27, C1-C6) are applied by pattern to every row, not only flagged ones.
3. Low-confidence findings + every row the script touched by a convention rule: Gemma (prompt v7) and Qwen re-read blind; agree -> apply;
   disagree -> one Sonnet reader decides with the conventions sheet (as in the audit; may read validation and dev-R rows).
4. FACT reading fixes (~60, `kind: fact`): patch `facts` (`preferred`, `readings`) by hand-checked script; Sonnet proposes, Member A skims the list.
5. `python -m eval.curation.clean` rebuild; diff counts per class; regex and span renderer text unchanged (only gold moved).

**3.3 Test (519) and handwritten (100)**: ~~no human or Claude reads test rows.~~ **Amended 28 Nov (Member A): the test gold is the final (holy) eval and must have no wrong gold or junk rows, so 6 Sonnet readers audit every test row (brief = the validation relabel brief + Gemma/Qwen blind reads as hints + an ambiguous list and a row-flag list for Member A). Readers see gold and blind reads only, never a system's output; no tuning decision uses test.** Original text: Apply the convention rules by script, then Gemma + Qwen blind
read with the v7 prompt; agreement -> label, disagreement -> keep the rule-derived label and flag (count only). The handwritten 100 may be
read (they are ours, written for the mid-term) and get the same Sonnet pass.

**3.4 Rescore**: rerun tagger + `spans@e2e` on validation and dev-R with the new gold for the current m_ind and L_final (text only), so the
before/after of "lost at tagger" is known before the new model exists. Log in LOGBOOK.

## 4. Training data: keep the good rows

Current m_ind data: `attrs_v5train_*` (115,634) + `attrs_synth6_*` (29,997) on the cluster `workdir/member_a/tagger_v6/data/`.
`attrs_rule16` (296k) is not used. v5_dev (`attrs_v5dev`) is the tuning set; relabel it like the training rows.

1. **Convert** every row to v7 (`to_v7`): leaf from v16, context values from the v6 attribute pass where legal under the new gates, `MEASURE.glued`
   from the unit by code where unambiguous (`25 kg` is not glued; `25m` + `walk` needs a label, see 5.3).
2. **Lint by convention** (`dataset_generation/data/final_v7/lint.py`): every rule of the conventions sheet as a shape-group check
   (e.g. `\d+(st|nd|rd|th)` + noun not ORDINAL; `Dr` before a non-name TITLE; word-joined range split; `Nk` + race word MONEY). Output: per rule
   the rows it hits and the count by source. Expect thousands; the counts go in the LOGBOOK before anything is changed.
3. **Second read**: Qwen (blind, prompt v7) re-labels (a) every linted row, (b) a 20% random sample of the rest. A row is **good** if Qwen agrees
   with the stored label on every span (leaf, edges, lang). Linted rows where Qwen agrees with the convention fix: relabel. Rows where neither
   agrees: Gemma re-reads; two of three agree -> keep that label; else drop the row.
4. **Measure** the disagreement rate per source on the 20% sample. A source above 15% span disagreement gets fully re-read.
5. Sonnet audit of 1,000 kept rows (the audit brief + conventions sheet): error rate <= 5% to pass (dev-R's G7 bar). Fail -> fix the rule that
   produced the errors and repeat.
6. Rebalance: cap synthetic ID at ~15k spans (keep every real ID row); keep CuCom.

## 5. Augmentation

Target after augmentation: every leaf >= 5k spans with >= 30% real text; every context value >= 800 spans; ~25-35k new rows total.
Current leaf spans (real incl. CuCom / Gemma): FRACTION 34 / 2,654; SCORE 522 / 9,501; EMAIL 938 / 2,916; TITLE 1,099 / 4,660;
PHONE 1,577 / 10,399; ORDINAL 2,005 / 9,906; ID 7,426 / 42,152.

**5.1 Mine real text first** (`dataset_generation/data/final_v7/mine.py`): shape filters over the harvest corpora we already have
(`dataset_generation/data/harvest/`: Sangraha hi/ta, CuCom, CoMI, Naamapadam, PHINC, Tanglish ...): fractions and mixed numbers, scores and
ratios, `x/y` dates, ordinals before nouns, emails/UPI handles with names, glued unit letters, weekday ranges, short forms, dialled
short numbers. Gemma (v7 prompt) + Qwen label blind; keep agreement. Deduplicate against every eval set (8-token overlap, shared codes/values).

**5.2 Generate the rest** (Gemma 4 31B writes, `dataset_generation/data/final_v7/write.py`, job modelled on `tagging_v5/jobs/gemma.sh`):
- **Grid** (code, RNG `shared.rng.rng_for("final_v7_synth")`): domain x agent role x register x pair x target leaf/value x trap.
  Domains from the handwritten 100 (situations only): bank/loan/EMI/forex/ITR, hospital/lab/BP/dose/drug recall, govt and scam alerts,
  SMS-style bank alerts, trains/platform changes/PNR, flights, bus, FASTag/challan, dev-agent (paths, commits, ports, PRs), smart home,
  cricket and chess, weather/AQI, fitness pace, recipes, SIP/NAV, EV/petrol rates, PTM/exams, ticket SLA, society notices, elections,
  court cases, radio requests, space launches, job offers (LPA/Cr), food orders, corrections ("X nahi, Y").
- **Values by code**: amounts, dates, times, codes, phones, units and scale words sampled from a format catalogue and passed as slots, so
  values are not Gemma's favourites; the plan check requires each slot verbatim in the reply.
- **Style axes per row**: ALL CAPS, lowercase SMS, number words (saade/dedh/paune/sawa, Tamil number words), Tamil script vs Tanglish,
  Devanagari vs roman Hindi (hi-en eval is Latin script, so mostly roman), currency glyphs (₹ ₨ Rs. ரூ. ௹ $ AED ฿), 1-4 sentences, 1-6 facts.
- **Minimal pairs** for every audit/dev-R cluster: same written form, different cue (`2.5 L loan` / `2.5 L oil`, `5k run` / `₹5k`,
  `25m walk` / `25m mein`, `22k gold`, `20th ko` / `20th floor`, `1/3 tak` / `1/3 hissa`, `8/10 marks`, `140/90`, `265/8`, `Dr 5,000` /
  `Dr. Mehta`, `min 5 ka order` / `5 min`, `Mon-Fri`, `do din`, `4:30 ghante`, names in UPI handles).
- **Script vs spoken language** pairs for the language head: `5 PM` in a Tamil sentence (en), `4 baje` (native), `20 minute mein` (native),
  `₹500` in a Tamil reply (native), short forms (language of the full form), names (native).
- Temperatures 0.7-1.0, 3 prompt phrasings, persona seed per row.

**5.3 Label** every generated and mined row: Gemma v7 (leaf, edges, lang) blind to the plan; Qwen v7 blind; then the attribute pass
(`tagging_v6/attr.py` extended to the five subheads, gate definitions in the prompt). Keep a row if plan, Gemma and Qwen agree on every span;
a context value where they disagree becomes a partial label (both values allowed); span disagreement drops the row.

**5.4 Quality gates** (each logged with counts): plan check; Gemma naturalness judge ("would an agent send this", keep >= 4/5);
LID check (the reply has native words); renderer parses every fact under its gold tag; contamination filter vs validation, test, dev-R,
handwritten (8-token overlap, shared distinctive values); near-duplicate filter (MinHash on token 3-grams), max 20 rows per skeleton;
Sonnet audit of 1,000 rows <= 5% errors. Diversity report: distinct-1/2/3, coverage per grid cell, top 20 skeletons, per-leaf counts real vs
synthetic.

**5.5 Provenance** (PS §9): record checkpoint (Gemma snapshot `3548789868c5…`, the Qwen snapshot path from `eval/jobs/senses.sh`), prompt
sha, temperature, seed and row counts per step in `dataset_generation/data/final_v7/MANIFEST.md`.

## 6. Renderer

1. `frontend/renderer/spans.py`: read v7 labels (`PARENT.CHILD[.VALUE]`), `native` -> the pair's language.
2. Readers (Starlark, `frontend/renderer/rules/`): `SCORE.relation` (replaces the `values.score()` guesses: for / out_of / by / ratio / versus),
   `ORDINAL.obl` / `ORDINAL.date`, `ID.address` ("122 by 79" or as decided), `ID.as_number`, `EMAIL.person` (local-part alphabetic pieces through
   the name transliterator; check the EMAIL facts on dev-R still pass), `MEASURE.glued` (unit word from the value).
3. `example(...)` tests for every new value; `pytest frontend/renderer/tests`; regex renderer output unchanged.

## 7. Evaluation and the A-vs-B decision (pre-registered)

1. Checkpoint per run: best v5_dev macro-F1 over leaves (tie-break subhead macro-F1). Report every checkpoint's curve.
2. Variant per seed triple: mean over seeds on **v5_dev** and **dev-R e2e** (renderer spans, text): primary = dev-R e2e fact accuracy;
   secondary = v5_dev span macro-F1, language accuracy (plain words and facts). **B is kept if its primary is >= A's - 0.3 points** (it scales to
   new pairs with less coupling); otherwise A. Validation is reported, never used to choose.
3. The chosen variant's best seed: validation text e2e + holy audio bench (`eval/jobs/holy.sh`, moved off V2), dev-R, then **test once**.
4. Wire it in as the runtime default (`build_frontend`, bench `tag` stage), update `docs/components/tagger.md`, `docs/components/frontend.md`, `AGENTS.md`, LOGBOOK.

## 8. Work order and owners

| step | what | where | gate |
|---|---|---|---|
| 1 | conventions sign-off (§3.1 open items) | Member A | — |
| 2 | `shared/tags_v7.py` + tests | laptop | round trip 0 loss on 20k rows |
| 3 | eval relabel (validation, dev-R, test, handwritten) + rescore | laptop + the cluster (Gemma/Qwen) | counts logged; renderer text unchanged |
| 4 | training-data convert + lint + Qwen second read + Sonnet audit | The cluster | audit <= 5% |
| 5 | mine + generate + label + gates | The cluster (Gemma, Qwen) | quotas met; audit <= 5% |
| 6 | trainer `final_v7` (A, B), plots, smoke both | laptop + debug queue | smoke curves + dev rows |
| 7 | 6 runs x 30k | standard queue (~6.5 GPU-h) | — |
| 8 | renderer readers for new values | laptop | renderer tests pass |
| 9 | pick, evaluate, test once, wire in, docs | laptop + the cluster | §7 rule |

Steps 2, 6 and 8 can run while 3-5 wait on the cluster. Every experiment gets a README first (question, inputs, criterion) and a LOGBOOK entry
after each run.

## 9. Risks

- Relabelling the eval changes every historical number: keep the old gold (`tags`) beside `labels_v7` and report both for one round.
- Qwen and Gemma share blind spots (they agreed on the as_number mismatch): the Sonnet 1k audits are the check on that.
- Variant B's span-level language for a fact depends on the CRF span; a wrong span edge gives a wrong lang for both variants alike.
- Mined real text in Devanagari Hindi is unlike the Latin-script hi-en eval: weight roman Hindi in sampling.
- `MEASURE.glued` labels by code are unit-only; the 3x weight on ambiguous surfaces is what makes the head read the sentence.
