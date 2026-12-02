# dev-R: a hard development set for the renderer (plan, 2026-11-19)

Why: eval `validation` is close to saturated for tagger work: the tagger costs 13 fact spans, arms differ by about 5 spans, and seed
noise is about 29. It has 4-5 examples of most context-decided readings, and the renderer rounds were fitted to it. Renderer v6
(`docs/archive/plans/renderer_v6_plan.md`) needs a set where context decides the reading often enough to measure each decision. dev-R is
that set. It is written and annotated by Gemma 31B, built by `eval/generator/run.py --set devr`, and has the same row format as
eval `clean`, so `eval/runner` scores it unchanged (`SET=devr`).

It stands in for what decides our points: the organisers pick 25 replies per pair from **other teams'** mid-term sets (PS §4.6).
Those sets are written by people trying to break TTS systems, under the same rules as ours: realistic agent replies, at most 40
words, banking / health / travel / government and more, hi-en in Latin script, ta-en in Tamil script with English words in Latin.

## 1. Principles (the generator's, kept, plus three)

1. **Independent of our system.** No stage sees our tagger or renderer output. Nothing is selected by where our model fails. The
   gold readings are written by Gemma and checked by code against the code-sampled value; our renderer never proposes a reading.
   (This replaces "renderer enumerates, Gemma chooses" in the renderer plan: that would copy our blind spots into the gold.) The
   only link to our system is the *list of decisions* to cover (renderer plan §2), which says what kinds of choices a reader makes,
   not which ones we get wrong.
2. **Code decides values, Gemma writes words.** Every amount, date, ID, code and contrast surface is sampled or catalogued by code
   and inserted through placeholders.
3. **Hard because context decides, not because the text is broken.** Difficulty comes from: the same surface needing different
   readings in different replies (contrast pairs), long-tail but real formats, several decisions interacting in one span (a time
   range with a Tamil case ending), and terse real-agent register. Never from garbled text, impossible formats, or a fact whose
   reading a fluent listener could not decide.
4. **Believable first.** Gold standard of the register: `eval/data/handwritten/` (style references only; dev-R rows are deduped
   against it). A realism critic (§4, G2) rejects anything an agent would not send.
5. **Fair.** Every planted contrast must be recoverable by a reader who never saw the brief (§4, G3).
6. **New surfaces.** No trap or abbreviation surface used in eval `clean` is reused verbatim; samplers get dev-R-only value streams
   (`rng_for("devr", ...)`), and every row is deduped against eval clean, handwritten, the training templates and v5 training rows.

## 2. Slices (per pair; target after filtering: 600 hi-en + 600 ta-en)

| slice | rows / pair | what |
|---|---|---|
| `contrast` | 240 (120 pairs; 200 pairs generated) | Two replies share one surface whose correct reading differs by context (`130/85` BP vs `130/85` an address; `5th` kist vs `5th` floor; `4.30` a time vs a per-unit price; `2/3` a fraction vs a platform). Families in `contrasts.py` (§3). Both replies of a pair go to the same split. |
| `dense` | 180 (400 generated) | 4-7 spans that need reading, 2+ decisions interacting: time ranges with endings, amounts with scale and per-unit, self-corrections, codes next to counts, a date and a time and an ID in one sentence. Long-tail domain formats (lab reports, mandi prices, GST invoices, court listings, fiscal quarters, shipment tracking). 28-40 words. |
| `core` | 180 (320 generated) | Breadth over all 14 classes and all 14 decisions of the renderer plan, in harder registers: terse SMS (`h`, `pls`, `a/c`), lowercase, abbreviations, emojis-free WhatsApp style, IVR prompts, formal government notices. |

Script: the PS rules only (hi-en Latin; ta-en Tamil script with English words in Latin). Names from the held-out name pool in about half the rows (not scored: no
recordings; they keep the text realistic and test the NAME boundary).

## 3. Contrast catalogue (`contrasts.py`)

A family = one surface shape + 2-4 *meanings*, each with its reading family under Appendix B, a cue the writer must place in
context (not necessarily adjacent), and the domains where it is real. Code samples a fresh surface for the shape, the writer gets one
meaning per reply. Families (each with at least 6 pairs per pair-language where it applies):

| id | shape | meanings (each its own reading) | decision |
|---|---|---|---|
| K01 | `a/b` digits | BP / dimension ("by"), cricket runs-wickets, marks out of, address `21/3`, date (Indian d/m), fraction | D9, D1 |
| K02 | `h.mm` / `h:mm` | clock time, price per unit (₹4.30), version, cricket overs (18.4), a ratio `16:9` | D1, D7 |
| K03 | ordinal `Nth` / `N-वां` / `N-வது` | Hindi feminine noun (kist, baar, class), masculine (floor, din), date day, rank; Tamil -ஆம் date vs -வது | D4, D1 |
| K04 | bare 4-digit | year, amount without currency, count, PIN part, helpline (`1930`, digit by digit), train number | D1, D3 |
| K05 | `N-N` | range, dose `1-0-1`, score `3-1`, house number `1-2-345`, fiscal year `2024-25`, negative, `COVID-19` | D1, D8 |
| K06 | letter+digit code | read as one number (Section 498A, coach B2, seat 23A, gate 12B), digit by digit (PNR, OTP, flight 6E 2134, plate), version (S24) | D3 |
| K07 | `Nk` / `NL` / `Nm` / `N cr` | thousand rupees, steps, kilo/litre/lakh, metres / minutes / million, crore people vs crore rupees | D1, D10, D12 |
| K08 | `N%` and `N x M` | percent vs percentile, `2 x ₹500` notes, `3x4 ft`, `24x7`, `10x` returns | D9, D12 |
| K09 | short word / letters | PAN card vs pan, `MP` (MP / megapixel / Madhya Pradesh), `CM`, `min` (minutes / minimum), `pm` (p.m. / PM), `Dr.` / `St.` | D13 |
| K10 | Tamil glued endings | the same amount / time / ID / year with -க்கு / -ல / -ஆம் / -இல் / -ஓட, and a phone with -ல | D5 |
| K11 | currency position / foreign | `$1,200`, `AED 300`, `€45.50`, `Rs 0.50`, `₹1,23,456.78` paise, European `1.250,00` in an export invoice | D11, D10 |
| K12 | dates by format | `12.11.26`, `2026-11-12`, `12/11`, `11 Dec`, `Dec 11th`, weekday ranges `Mon-Fri`, `2nd & 4th Sat` | D6, D8 |
| K13 | times by convention | 24h `1900 hrs`, duration `1:30 hrs`, `raat 12 baje`, quarter / half / three-quarter hours (sava, saade, paune; கால், அரை, முக்கால்), `12.05 h` | D7 |
| K14 | symbols between words | `/` (or, per, by), `+` (plus, and more), `~` (about), `>` `<` `±`, `@` (at, rate), `#` (number, hashtag) | D14 |

Every family's meanings and reading families are written from Appendix B and domain practice. A family is cut if two meanings
cannot both be made natural in agent text.

## 4. Pipeline and quality gates

Stages: `prepare` (briefs, `devr.py`) -> `write` -> **`vet`** (G2 + G3) -> `assemble` (+ G6) -> `tag` (prompt v5a, 16 tags) ->
`normalise` (+ G1b) -> `check` -> `export`. New stages are bold. Built: `contrasts.py` (8 paired families, 28 pairings, 13
single families), `devr.py`, `run.py --set devr`, job `eval/jobs/build.sh` with `SET=devr`. All Gemma calls: `google/gemma-4-31B-it` snapshot `3548789…`, greedy,
seed 4, thinking off, cached.

- **G1, hard checks** (existing): surfaces exact, every digit or symbol token covered, readings words only, preferred in readings and
  in `normalised`, script rules, at most 40 words, every planted surface annotated.
- **G1b, planted checks** (code, `devr.gold_problems`): each planted item is one span; a planted fact carries the sampled value
  fields (date day/month, clock hour/minute, year, ID chars, decimal amount, range ends); the preferred reading matches the
  meaning's `expect` pattern and no reading matches its `avoid` pattern (BP needs "by"/"over", `2L` water never says lakh,
  feminine ordinals never take the masculine form). Failures go back in the NORMALISE FIX turns; what is left is a soft
  `planted:` flag for the audit (the patterns check the gold, they do not define it).
- **G2, realism critic** (new prompt CRITIC, with 4 handwritten rows as references): scores 1-5 on four axes (would a deployed agent
  send this; natural code-mixing for the pair; real formats and conventions for the domain; facts not stuffed) and names the
  problem. Below 4 on any axis -> one REWRITE turn with the critique -> re-score -> drop if still below 4.
- **G3, blind meaning check** (new prompt BLIND): a fresh call sees only the reply and the marked span, and states what the span
  is (enum of the family's meanings + "unclear"). If it is not the brief's meaning, the context does not decide it: one REWRITE
  turn that strengthens the cue, then drop. This makes "hard" never mean "ambiguous".
- **G4, value check** (existing CHECK / RECHECK): each reading transcribed back to a value; code compares it with the sampled value.
- **G4b, code reading check** (`readings.py`, `settle_row`; added after the full run, applied by `check` and again at freeze):
  code parses en / hi / ta number words and holds money, ID digits, clocks (incl. sava / paune / கால் / முக்கால்), dates, years
  ("nineteen oh six" accepted, digit-by-digit dropped), fractions, counts and durations to the value; restores readings a wrong
  Gemma transcription dropped; `N*` is never "star"; a clock window is never "hours"; planted counts tagged ID become CARDINAL;
  a planted ordinal must precede a noun of its gender (`devr.text_problems`); a misspelling list from the rare-word review;
  slash abbreviations must expand right; digitless spans that read as themselves are removed. A fact with no reading left drops
  the row.
- **G5, decision labels**: every planted item carries the decision values of its meaning (catalogue, `planted[].decisions`),
  so per-decision accuracy is measured on planted spans. A Gemma decision pass over the other spans is deferred until the
  planted-span metric is in use.
- **G6, dedupe** against eval clean, handwritten, training templates and v5 training rows (Jaccard >= 0.5 on word trigrams), and
  within dev-R.
- **G7, audit before freeze**: Claude reads 150 rows stratified by slice x pair x family and marks each: implausible text,
  unfair or ambiguous span, wrong or missing reading, wrong value. Gate: at most 5% of rows with any defect, and 0 wrong values.
  If it fails, fix the prompts or the catalogue, regenerate, and audit a fresh sample (at most two rounds). The audit sheet is
  committed. A human spot check of 50 rows is welcome but not required.
  **Result:** round 1 12 / 150 (8.0%, fail; every defect class got a G4b gate), round 2 on a disjoint sample 6 / 150 (4.0%,
  pass; its one wrong value, `w/o`, and the other defects repaired in code). Rows whose text the audit rejects are dropped at
  freeze (`devr_freeze.audit_rejects`). Sheets: `eval/data/devr/audit_r1.jsonl`, `audit_r2.jsonl`; summary in its README.

### Smoke findings (19 Nov, 3 debug runs of 64-80 briefs, all read by Claude)

- Smoke 1: 14 / 64 passed vet. The critic asked to spell out the planted notation ("5m" -> "5 metres"), defeating the set. Fix: the
  critic judges whether each item is *used* believably, never how it is written; formal registers do not open with "Haan ji".
- Smoke 2: 47 / 80. Remaining rejects were fair: dense rows mixed items from unrelated domains (a marathon entry next to a UHID), and
  values did not fit their role (2014 forms pending, a policy from 1912). Fix: domain first, then only items real in that domain;
  domain-aware unit / code / finance samplers; per-domain cues for counts; old years only for old things; concrete St. / Dr. cues.
- Smoke 3: 53 / 80 (contrast 32 / 40, core 12 / 20, dense 9 / 20). Rejects are genuine oddities. Gold read right on lakh decimals,
  BP "by", paise, ordinal dates, Tamil lakh amounts; two Tamil spelling slips in readings (பதினானாம், இருபத்தேது): the G7 audit adds a
  rare-token scan over Tamil readings. Generation counts were raised to cover the pass rates.

## 5. Splits and use

- `tune` 70% / `hold` 30%, stratified by slice x pair x class, contrast pairs kept together, pinned in `splits.json`.
- Renderer v6 decisions are made on `tune`. `hold` is read only at the phase gates of the renderer plan (pre-registered arm, once
  per phase). Eval validation is read once per phase after that, and test once at the end.
- Metrics: the runner's facts / names / others / reply on dev-R, plus per-decision span accuracy (from G5 labels) and contrast-pair
  accuracy (both replies of a pair right).
- After the freeze (report only, never used to select rows): B0 + today's renderer on dev-R vs eval validation, to show the set is
  harder.

## 6. Output

`eval/data/devr/` (frozen 19 Nov: 1,312 rows; `final.jsonl`, `stats.md`, `splits.json`, `catalogue.json`, `audit_r<n>.jsonl`,
`rare_tokens.md`, README). Run
directory with intermediates and the model-call cache on the cluster `workdir/member_a/devr_out/`.
