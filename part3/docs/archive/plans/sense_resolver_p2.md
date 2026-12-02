# Frontend v7 P2: a learned sense resolver on a comprehensive generated corpus (plan, 2026-11-20)

Goal (user, 20 Nov): build phase 2 (`frontend_v7_planner.md` §3), with a training set that is truly comprehensive. Do the steps in
logical order: a fresh test set first, the P1 rules measured on it, then the corpus, the resolver and its gate.

Why: P1's deciders are hand-picked cue words tuned on dev-R tune. On eval validation they changed 17 replies, and 4 of those changes
were wrong (`2/3` taken as marks because of `attempt`, `DD Dt.`, `11:45 hrs-க்கு`). dev-R hold came from the same generator and
catalogue as tune, so its 96.2 does not show that the rules work on new text.

## 1. Order and what each step gates

| step | product | gate before the next step |
|---|---|---|
| S1 | **sense inventory** `frontend/planner/senses.py`: every surface family whose reading depends on its meaning, each sense's written rewrite, detectors | probes: every rewrite is read correctly by the renderer (golden tests) |
| S2 | **probe set** `eval/data/senses_probe/` (dev-S): a fresh test set from other open models, frozen before any resolver exists | audit of 100 rows: at most 5% defective, 0 wrong labels |
| S3 | P1 rules measured on dev-S (sense accuracy, harmful-rewrite rate) | report only |
| S4 | **training corpus** `dataset_generation/data/senses/` (Gemma 4 31B), comprehensive by construction (§3) | audit of 150 rows; coverage table: every cell of §3 filled |
| S5 | **resolver**: LoRA plus a sense head on the tagger's MuRIL, `frontend/planner/resolver.py`; the planner uses it in place of the cue scores where it covers the form | pre-registered criteria §5 |
| S6 | side check: hi-en spans that judge v2 flips from correct (regex) to wrong (plan) on dev-R hold | listed in the LOGBOOK |

## 2. Sense inventory (S1)

A *family* is one surface shape. Its *senses* are the meanings that need different spoken words. `default` is what the renderer reads
today without the planner. Families were chosen by probing the renderer on candidate forms (20 Nov): each is listed only if some
sense is read wrongly today, or if the renderer is right only by luck of case.

| family | surface | senses (`*` = renderer default) | today wrong on |
|---|---|---|---|
| F_dr | `Dr` `Dr.` `DR` `dr` | doctor*, debit, drive, dear | debit, drive, dear (`Dr customer` -> Doctor) |
| F_st | `St` `St.` | saint*, street | street |
| F_dt | `Dt` `Dt.` `dt.` | dated*, district | district |
| F_cr | `Cr` `Cr.` `cr` (not inside an amount) | crore*, credit | credit (left as `Cr`) |
| F_sec | `Sec` `Sec.` `sec` | second*, section, sector | section, sector (left as `Sec`) |
| F_pt | `Pt` `Pt.` | pandit, patient, point | all three (left as `Pt`) |
| F_col | `Col` `Col.` | colonel*, column | column |
| F_sr | `Sr` `Sr.` | senior*, serial | serial (`Sr No` -> Senior Number) |
| F_min | `min` `mins` `Min.` | minutes, minimum | minimum, minutes after a number word |
| F_k | `Nk` `N k` `NK` | thousand*, kilometre | km |
| F_m | `Nm` | metre*, minutes, million | minutes, million |
| F_L | `NL` | lakh, litre | (today right by context; kept as a control) |
| F_x | `NxM` `N x M` `24x7` | times, by (dimensions), round-the-clock | `24x7` (two four X seven) |
| F_slash | `a/b` digits | BP, address number, date, fraction, cricket score, marks, per unit, round-the-clock `24/7` | marks, cricket, BP at e2e |
| F_colon | `h:mm` `h.mm` | clock*, duration, decimal amount, ratio, match score | duration, ratio, score |
| F_dash | `N-N` | range*, match score, dose pattern, fiscal year | score (`2-1` -> a time range), dose |
| F_ord_hi | `Nth` / `N-वां` in hi-en | masculine*, feminine, date | feminine (needs the v6 `fem` attribute) |
| F_ord_ta | `Nth` / `N-வது` / `N-ஆம்` in ta-en | ordinal*, date | |
| F_4d | bare 4 digits | year*, count or amount, code read digit by digit | code, count |

Families F_ord_hi, F_ord_ta and F_4d are acted on through the existing v6 attributes (`fem`, `as_number`). The others are acted on by
rewriting the source (P1's mechanism). Abbreviations that have one meaning but are not expanded today (`Rd`, `nr`, `opp`) are a lookup
gap, not a sense decision. They go to `docs/wrong_cases.md`, not to this resolver.

## 3. Training corpus (S4): comprehensive by construction

Every brief is one cell of a crossed design. Code chooses the cell and samples the surface. Gemma writes 4 replies per call, one per
listed cell, each about a different situation. The axes are:

1. **family x sense x pair**: every sense of every family, in both pairs where it is real (hi-en Latin; ta-en Tamil script with English
   words in Latin, the PS rules).
2. **surface variant**: case (`Dr` `DR` `dr`), with or without a dot, spacing (`5k` / `5 k`), a glued Tamil case ending (`Dr-க்கு`,
   `25m-ல`, `Sec-ல`), at the start or end of a sentence, before punctuation.
3. **cue mode**:
   - `near`: the deciding word is next to the form.
   - `far`: it is in another clause.
   - `domain`: only the situation decides; no single word does.
   - `decoy`: a word typical of a *different* sense is present, but the context still decides the brief's sense. This mode is what
     P1 got wrong (`attempt` near a fraction).
   - `pair2`: two forms of the same family with different senses in one reply (`Cr 5,000` and `Dr 2,000`; `Dr. Rao, St. Mark's St.`).
4. **domain x register**: the dev-R domain list (banking, health, travel, government, telecom, e-commerce, legal, education, sports,
   real estate, logistics, ...) only where the sense is real there, crossed with the dev-R registers (formal, chatty WhatsApp, terse
   SMS shorthand, lowercase no punctuation, all caps notice, IVR prompt, government notice).
5. **value**: numbers, names and codes come from code streams `rng_for("senses_train", ...)`. These are separate from dev-R's and dev-S's
   streams.

Target: **at least 250 kept replies per (sense, pair)** and at least 30 per (sense, pair, cue mode). That is about 140 sense-pair cells,
or about 35-40k kept replies. 1.7x that is generated, to cover the filters.

Quality gates (code first, Gemma second; nothing selected by our system's output):

- **C1 code checks**: the planted surface appears exactly once, verbatim (twice for `pair2`); at most 40 words; script rules; the
  rest of the reply has no second instance of the family.
- **C2 blind check**: a fresh Gemma call sees only the reply with the span marked and chooses one of the family's senses or `unclear`.
  A reply is kept only if the answer is the brief's sense. This is the label check, and it makes sure the context decides the sense.
- **C3 dedupe**: Jaccard below 0.5 on word trigrams against eval clean, handwritten, dev-R, dev-S and within the corpus.
- **C4 audit**: Claude reads 150 rows stratified by family x cue mode (text believable, label right). Gate: at most 5% defective. Fixes
  go into prompts or the catalogue, then the corpus is regenerated. No hand edits of rows (open-models rule).

Splits: `train` / `dev` 90/10 by brief group (a 4-reply call never straddles splits).

## 4. Fresh test set dev-S (S2)

- **Writers other than Gemma**: Qwen3.8-27B (two thirds) and sarvam-m (one third, Indic-tuned), both open and both on the cluster. The WRITE
  prompt is new and does not copy the dev-R or corpus prompts, and its value streams are `rng_for("senses_probe", ...)`.
- **Size**: 4 replies per (sense, pair) per writer cell, about 700 rows. Cue modes are weighted toward `domain` and `decoy`.
- **Labels**: the brief's sense, kept only if **both** a Gemma blind check and a Qwen blind check return it. Disagreements are dropped
  and counted.
- **Audit**: Claude reads 100 rows. A slot for 50 rows hand-written by the team (`handwritten.jsonl`, empty until they add them) is
  scored separately when it exists.
- **Frozen** before the resolver is trained. It is read for P1 (S3), then once at the S5 gate.

## 5. Resolver (S5) and its pre-registered gate

- **Model**: the B0 tagger's MuRIL, frozen, plus a LoRA adapter (rank 16, query/value, the spelling-ranker recipe) and a head on [CLS ;
  mean of the span pieces ; a family embedding]. It outputs a softmax over the family's senses. The adapter is on only while
  resolving, so the tagger's labels do not change. Seed 4.
- **Use**: the planner finds a family instance by surface. The resolver gives sense probabilities. The planner rewrites only if the
  top sense is not the default and its probability is at least tau (one per family, set on corpus `dev` for at most 2% wrong rewrites).
  Families the resolver does not cover keep P1's rules. Runner frontend `plan2`.
- **Gate** (all must hold; written before any resolver number exists):
  1. dev-S: sense accuracy over the P1 families above P1's rules, and the harmful-rewrite rate (rewrites that turn the default's
     correct reading wrong) at most half of P1's.
  2. dev-S: macro sense accuracy over all families at least 85% (the rules have no answer for the new families).
  3. dev-R hold meaning verdict at least P1's (96.2 decode, 94.1 e2e) minus 1.0.
  4. eval validation (once): no more spans lost against `regex` than P1 lost (4), and every lost span listed.
  If (1) fails, P2 is not promoted and P1 stays.
- **Outcome (22 Nov):** gate 2 passed, gates 1, 3, 4 failed; P2 not promoted, P1 stays (`frontend/experiments/sense_p2/README.md`,
  Result). Inputs were the v2 data: two-reader corpus, dev-S v2 (Qwen, no sarvam); the gate-4 bar used was the README's (<= 1 lost, net >= +1).

## 6. Out of scope

The actor-critic loop (backlog, `frontend_v7_planner.md` §5) and the eval test split.

## 7. Changes after the design review (Fable, 20 Nov, before any generation)

The review's main finding is that **domain becomes the label**. In eval validation, `Dr` occurs 118 times, always a title before a
name, and mostly in bank, loan or train replies next to `account` and `balance`. A corpus where each sense appears only in its own
domains teaches "banking means debit" and over-fires there. P1's 4 losses had this shape. Changes:

1. **Default sense in every domain.** Each family's default sense is briefed across all domains (doctor as the addressee in a bank
   reply, a clock time in a cricket reply). The other senses get 60% of their briefs in their real domains and 40% in off-domain
   situations where they still occur.
2. **Situations from a list, not from the writer's habits.** A SITUATIONS stage has Gemma list 48 situations per sense across
   domains. Code assigns situations to briefs, and sampling uses temperature 0.9 (not greedy). No cue lemma may exceed 15% of a sense's
   rows (coverage table).
3. **Minimal pairs.** For number families, one sampled surface and value is briefed under 2-3 senses, so the value is not the label.
   Surface variants (case, dot, glued ending) and positions are sampled independently of the sense, and this is checked per sense.
4. **Natural-prior stream.** Family instances are mined from real open-licence text (`gemma_v1` sources) and labelled by two
   open-model blind checks (Gemma and Qwen). Both must agree; when both say `unclear`, the label is `keep` (no rewrite). The train split
   feeds the resolver (default-heavy). Held-out splits (`test_b`, `test_c`) feed a natural slice of dev-S.
5. **Abstention.** Rows the blind check calls `unclear` are kept as `keep` targets (the resolver may say "do not rewrite").
6. **dev-S labels come from the non-Gemma models.** Qwen and sarvam cross-check each other, not Gemma. Drop rates are reported by cue
   mode x writer, and disagreements are kept as an audited `contested` slice. 300+ default-sense rows are added. Gates are reported
   with 95% intervals.
7. **Calibration.** tau is fitted on a small Qwen-written calibration set (`calib`, separate from dev-S), not on the Gemma corpus dev
   split. ECE and a precision / coverage curve are reported.
8. **Shortcut probes (S4 gate).** A span-only model must score near the prior, and a unigram logistic regression must clearly trail
   the resolver on dev-S.
9. **Families added** after renderer probes: karat (`22K` is read "बाईस हज़ार" today), progress `Step 2/3`, colony `Col.`, secretary
   `Sec.`, station `St.`, date `12.03`. Kept despite few validation hits, for comprehensiveness: street, column, pandit, dear. These
   are weighted lower and acted on only above tau. PM/MP/CM, Roman numerals and month or day short forms are read acceptably today and
   are not in the inventory.

**Gate §5 replaced** (pre-registered, before any data exists):

1. dev-S, the P1 families: sense accuracy above P1's rules, with a 95% interval that excludes P1's point. Harmful rewrites (any
   rewrite of a span the renderer already read right) at most half of P1's.
2. dev-S, all families: macro sense accuracy at least 85%, and rewrite precision at least 95% at the chosen tau.
3. dev-R hold meaning verdict at least P1's (96.2 decode, 94.1 e2e) minus 1.0.
4. eval validation (once): at most 1 span lost against `regex`, net at least +1, rewrite precision over all firings at least 90%
   (P1: 13/17), firing rate per 1,000 replies reported, and the ~130 natural (non-Gemma) rows reported apart.
5. Seed 4 only (AGENTS.md). Run-to-run variance is covered by bootstrap intervals over rows, not by extra seeds.
