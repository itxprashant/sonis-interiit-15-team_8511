# short_sense_pair: does MuRIL's embedding of the written form pick its meaning better than the log-probability?

Follow-up to `frontend/experiments/short_sense_rerank/` (Member A, 1 Dec). There MuRIL scored each meaning of a tagged short
form by the log-probability of its spelling put in the reply (l2r sum). Here the question is whether the contextual
embedding of the form itself, after MuRIL's bidirectional attention, says which meaning it has: put each candidate in the
reply, embed it, and pick the candidate closest to the form. Zero-shot first, then trained. Written 1 Dec, before any run.

**Status (1 Dec 07:20).** Phase 1's MuRIL pair model did not reproduce its pass. Phase 3's pick
`ctxEMArHG/proto+pairM/cls+llmftTHG/llm` (MuRIL + Gemma 4 E4B LoRA, both trained on Gemma 4 31B's labels), alone, in place
of the rules:

| read | pick | rules / reference |
|---|---|---|
| dev-R tune | 294 of 294 | rules 289 |
| dev-S | 98.8 | rules first + l2r 79.6 |
| dev-R hold | 113 of 113 | rules 107 |

It reproduced with its weights saved (293 / 98.7 / 113): "Result, phase 3" and "Reproduction and the saved weights" below.
The pick needs Gemma 4 E4B and is not wired in. **B, its six MuRIL parts without E4B and without the prior, is wired in as the
default (1 Dec ~14:25, Member A: `frontend/planner/sense_pair.py`, `RIME_SENSE=pair`; "Wired in" below).**

## Systems

The reply is cut to 40 words each side of the form (as in short_sense_rerank). A candidate reply is the reply with the form
replaced by one spelling of a meaning (`frontend/data/short_senses.tsv`). A word's vector is the mean of its subwords' hidden
states (the last layer, or the mean of the last 4: chosen on the contraction val split). A meaning's score is the best over
its spellings.

| system | what | trained |
|---|---|---|
| `l2r` | MuRIL log-probability of the candidate's subwords (l2r sum): the shipped scorer, the reference | no |
| `sim_single` | cosine of the form's vector (reply encoded alone) and the candidate's vector (candidate reply encoded alone) | no |
| `sim_pair` | the same two vectors from one input, `[CLS] reply [SEP] candidate reply [SEP]` (segment ids 0 / 1), so each side attends to the other | no |
| `probe` | logistic regression on frozen `sim_pair` features: [CLS], form x candidate, abs(form - candidate), cosine; scores each candidate, argmax | yes, head only |
| `pair_ft` | MuRIL fine-tuned on the pair input: score = cosine(form, candidate) / T, cross-entropy over the form's candidates (the trained form of `sim_pair`); a linear head on [CLS] trained with it is reported as `pair_ft_cls` | yes |

Each is read standalone (argmax), rules first (the system reads only the forms the rules leave as written, as shipped), and
system first above a margin, else the rules. That margin is chosen on dev-R tune: the smallest at which the system first
is not worse than the rules there.

## Training data: contraction of real text (no writer model)

Sentences that hold a meaning's full word, with that word replaced by the family's short form. The label is the word
replaced. Source: the tagging pool's candidates (`candidates.jsonl`, real human text: CuCom, CoMI, MUCS, Tanglish,
Naamapadam, MASSIVE, Setu, CivicDex; licence per row). gemma_v1 val and test rows are dropped (dev-S's natural slice came
from gemma_v1 test). `claude*` sources are dropped. Rows sharing an 8-word window with dev-S, eval (`raw`, `raw_balance`,
`clean`, `handwritten`) or dev-R are dropped. The full word is matched as a whole token: the English spelling (any case)
or a native spelling listed in `data.py` (loanword or translation: डॉक्टर, டாக்டர், सचिव, கோடி ...). The written short form is drawn from the
same list for every meaning of a family (`Dr.`, `Dr`, `DR`, `dr.`; `min`, `mins`, `Min.` ...), so its shape carries no
label. Plural meanings take the plural forms (`mins`, `secs`). At most 1,500 examples per meaning; 10% of rows (by id
hash) are the val split. Seed 4 (`rng_for("short_sense_pair", ...)`). Nothing here is written by Claude or any LLM: the
text is human-written and the contraction is code.

## Evaluation

- **dev-S** (`eval/data/senses_probe`, the 9 families, gold rows; contested apart): read once per system. Nothing is tuned on
  it. Rules and `l2r` come from short_sense_rerank's stored rows.
- **dev-R forms**: the 321 planted `K09_abbreviation` forms (meaning known; tune / hold), plus the family forms not planted whose
  meaning `normalised` states unambiguously (the `Dr. <name>` replies where MuRIL first said "Dear" are here). Tune is
  read during the study; hold is read once, at the end, for the chosen system.
- **Contraction val**: the layer choice, the probe's C, `pair_ft`'s early stop.
- Cost: ms per form on CPU (this laptop, 18 threads).

## Criterion (declared before the run)

A trained system (`probe`, `pair_ft`, `pair_ft_cls`) replaces `l2r` in `sense_mlm` only if, on dev-S, its rules-first macro
beats rules-first `l2r` (79.6) by 2 points or more and the paired bootstrap's 95% lower bound is above 0. It must also be no
worse than `l2r` on dev-R tune forms. A system-first combination is proposed only if, on dev-S, it beats rules-first `l2r`
by 2 points (bootstrap lower bound > 0), and on dev-R hold it gets no more forms wrong than the rules. The zero-shot systems
are reported; they are adopted only under the same bars. Cost is reported, not gated (the shipped `l2r` costs about 0.5 s
per form on CPU).

**Amendment (1 Dec 00:50, before any eval score was read).** Encoding every set on the laptop CPU would take about 3 h,
so `encode.py` and `finetune.py` run on the cluster's GPU (`job.sh`, fp32 encoding, bf16 fine-tuning). CPU cost is measured
on the dev-R forms only (laptop, 14 threads, with a second MuRIL process running): `outputs/short_sense_pair/cpu_devr/`.
dev-R tune note, from the rules' readings alone (no system scores yet): the rules read 289 of 294 tune forms right and
leave none as written, so on dev-R "rules first" equals the rules for every system; dev-R separates systems only
standalone and system first.

## Result (1 Dec)

Full tables: `outputs/short_sense_pair/results.md` (`report.json`); the rerun's in `outputs/short_sense_pair_rerun/`
(`report.py --out`). dev-S macro over the 9 families; rules alone 73.4. `pair_ft` / `pair_ft_cls` rows below are run 1.

| system | val | dev-S alone | dev-S rules first (vs l2r 79.6) | dev-S system first (margin from dev-R tune) | dev-R tune alone (294 forms) |
|---|---|---|---|---|---|
| `l2r` (shipped scorer) | 86.8 | 86.4 | 79.6 | 79.8 (7.87 nats) | 63.6 |
| `pair_ft` | 97.2 | **90.7** | 78.9 (-0.7 [-1.3, -0.1]) | **85.8** (+6.2 [+4.7, +7.8]) | **89.8** |
| `pair_ft_cls` | 97.8 | 87.6 | 78.8 (-0.8 [-1.4, -0.2]) | 84.0 (+4.4 [+2.9, +5.8]) | 86.4 |
| `probe` (l4, C=1) | 84.5 | 81.3 | 78.7 (-0.9 [-1.5, -0.4]) | 74.6 (-5.0) | 74.8 |
| `sim_single` (l4) | 41.3 | 57.8 | 77.6 | 73.9 | 76.2 |
| `sim_pair` (last) | 42.0 | 47.6 | 77.4 | 73.4 | 36.1 |

- **Zero-shot: the hypothesis fails.** The cosine between the form's vector and a candidate's vector is near chance (val
  41-42) and picks one meaning per family whatever the context (dev-R: `dated` 28/28 and `district` 0/26 to 4/26). Putting
  the reply and the candidate reply in one `[SEP]` input does not help (`sim_pair` 42.0 vs `sim_single` 41.3).
- **Trained on the pair input, it works.** `pair_ft` is the best standalone reader on every set, and it fixes the case
  that kept l2r behind the rules: `Dr. <name>` reads as doctor 96/102 on dev-R tune (l2r 49/102, the "Dear" error), ledger
  `Dr` as debit 20/21 (l2r 2/21).
- **Rules first: no system passes.** The rules leave 126 of 1,928 dev-S forms as written; on those, l2r is slightly better
  than every trained system (pt, min, cr). The replacement bar (+2 over 79.6) is not met.
- **System first (`pair_ft` above a margin of 10, else the rules): run 1 passes both declared bars (the rerun does not,
  below).** dev-S 85.8, +6.2 [+4.7,
  +7.8] over rules-first l2r. dev-R hold, read once (113 forms): 110 right vs the rules' 107 (5 changed: 4 fixed, St. -> saint
  twice, Dr -> doctor, min -> minimum; 1 broken, Dt. -> district for "dated"). `pair_ft_cls` also passes (84.0; hold 108).
  On dev-S `pair_ft` decides 1,239 of 1,928 forms and overrides the rules' reading on 218. Post hoc, not declared: below the
  margin, falling back to rules first (not the rules alone) gives 87.6.
- **Cost.** `pair_ft` scores every candidate with one MuRIL pass over a doubled input: about 0.64 s per form on CPU (the
  `sim_pair` encode; l2r 0.71 s), 2.2 ms on the GPU. System first runs it on every tagged form of the 9 families, not just
  the 6.5% the rules leave, and it is its own fine-tuned MuRIL checkpoint (about 0.9 GB; it would replace `sense_mlm`'s
  masked-LM copy only if it also took the forms the rules leave).
- **The system-first pass does not reproduce.** The first run (226195) saved scores, not weights. The rerun with
  `--save` (226229: same code, data, seed 4; only GPU nondeterminism differs) has its best val step at 1050 (97.1), not
  1800 (97.2), and:

  | `pair_ft` | run 1 (226195) | rerun (226229, weights on the cluster) |
  |---|---|---|
  | dev-S alone | 90.7 | 86.5 |
  | dev-S rules first | 78.9 | 78.7 |
  | margin chosen on dev-R tune | 10 | 14.1 |
  | dev-S system first | 85.8 (+6.2 [+4.7, +7.8]) | 75.9 (-3.8 [-4.9, -2.7]) |
  | dev-S forms the system decides | 1,239 | 281 |
  | dev-R tune alone (`Dr. <name>` as doctor) | 89.8 (96/102) | 88.4 (100/102) |
  | dev-R hold system first (rules 107 of 113) | 110 | 106 |

  The margin rule is the fragile part: the rules read 289 of 294 dev-R tune forms right, so the margin rises until the
  system overturns none of them, and where it lands decides how much of dev-S the system reads. dev-R hold was read a
  second time for the rerun, as a reproduction check; nothing was chosen on it.
- **What holds across both runs:** standalone, `pair_ft` reads `Dr. <name>` as doctor (96 and 100 of 102; l2r 49) and ledger
  `Dr` as debit (20 of 21 in both; l2r 2), and it is the best standalone reader on dev-R. Rules first it is no better
  than l2r (78.9 and 78.7 vs 79.6).

**Decision: nothing is wired in.** The declared system-first bar was met by one run of two, so the combination is not
proposed. What would make it a candidate: several runs (data-order seeds via `rng_for`) to measure the spread, and a
margin that does not hinge on the rules' handful of dev-R tune errors (e.g. one set on contraction val). That is new
work and Member A's call.

## Phase 2: can `pair_ft` replace the rules for the 9 families? (declared 1 Dec ~01:40, before any phase-2 run)

Member A (1 Dec): pair first should be the way, and it should probably replace the rule-based choice of meaning entirely. In
scope: the 9 families of `short_senses.tsv` (the rules' D13 / `short_sense` / TITLE choice of their meaning). Not in scope:
short forms with one meaning and every other reading.

Phase 1 left two problems: the spread between runs (dev-S alone 90.7 vs 86.5 at the same seed) and thin data for some
meanings (contraction found 17 sentences with "dated", 63 "dear", 67 "drive", 68 "saint", 73 "colony"; `pair_ft` alone
reads dev-R tune "dated" 12/28).

**Arms** (each trained as runs 1, 2, 3: data order and init from `rng_for(..., f"run{k}")`; the recipe is phase 1's):
- `H`: the contraction set (human text). Phase 1's runs 226195 / 226229 are reported as its run 0 beside them.
- `G`: Gemma-written agent replies that use a meaning's full word, contracted by the same code (`gen.py`, below).
- `HG`: both.
- `HG_ema`: `HG` with the weights' moving average (decay 0.999) evaluated and saved.

**Gemma data (`gen.py`, `gen.sh`).** Gemma 4 31B (`GEMMA_SNAP`, vLLM) writes short customer-service replies in hi-en or
ta-en (Roman or native script) that use one meaning's full word once, the way an agent's text would carry its short
form (a date after "dated", a name after "Doctor", a number before "crore"). Every brief (domain, pair, script, use) is
written by code from lists in `gen.py`; Claude writes the code and the lists, never a reply. Sampling: temperature 1.0 (0.8 in the smoke gave the same names in every request),
top_p 0.95, a seed per request; checkpoint, prompt, settings and counts go to `gen_meta.json`. A reply is kept if the full
word occurs exactly once as a whole token, no other meaning of the same family occurs (by `data.py`'s lexicon), no short
form of the family is already written, its text is new, and it shares no 8-word window with dev-S, eval or dev-R. The
contraction then replaces that word by a short form drawn from the family's list (as for `H`). 10% of replies (by id hash)
are val. 25 meanings x 4 (pair, script) x 30 requests x 5 replies = 15,000 replies asked for.

**Disclosure (dev-S read before the phase-2 run).** While writing the briefs I read 3 dev-S rows for each of 10 meanings
(dear, dated, drive, saint, point, station, debit, colony, second, pandit) to see how agent text carries them. The uses
listed in `gen.py` are generic agent-domain uses (a greeting, an address, a date after "dated"), not copied from those
rows, and the 8-gram filter drops any reply that shares a window with dev-S; still, dev-S is not fully unseen for the
phase-2 data, and dev-R (not read for the briefs) is the cleaner check of the two.

**Added 1 Dec ~03:55 (after the 3 `H` runs' dev-R tune numbers, before any `G` run or phase-2 dev-S read):** each arm
also as `<arm>_ens`, the mean of its 3 runs' cos scores per candidate (3 MuRIL passes per candidate; the cost is reported).
The `H` runs disagree on many forms (dev-R tune alone 270 / 253 / 264 of 294, the errors mostly in different forms), so the
average may hold what single runs do not. `<arm>_ens` enters the arm choice like an arm (its single count, not a mean); its
bars apply to the ensemble itself.

**Choice of arm (before dev-S is read in phase 2):** the arm with the highest mean dev-R tune count right for `pair_ft`
alone over its 3 runs; a tie goes to the mean val macro. dev-S is read for every arm after that choice is written to the
LOGBOOK.

**Combinations, per run:** `alone` (pair_ft decides every form: the rules no longer choose), `first` (pair_ft above the
margin chosen on dev-R tune by phase 1's rule, else the rules), `first_rf` (as `first`, but below the margin the rules
first, pair_ft where the rules leave the form), `rules_first` (the shipped shape, pair_ft in l2r's place).

**Bars, for the chosen arm; every one of its 3 runs must meet them:**
- `alone` replaces the rules for the 9 families if: dev-S macro >= 79.6 + 2 with the paired bootstrap's lower bound > 0
  (vs rules-first l2r); on dev-R tune at most 3 forms (1%) more wrong than the rules (289 of 294 right); on dev-R hold
  (read once at the end, for the chosen arm only) at most 1 form more wrong than the rules (107 of 113).
- `first` / `first_rf` replace rules first if: dev-S as above; on dev-R hold no more forms wrong than the rules.
- If a combination passes, a decode-level bench run on the eval validation split (aggregate facts only, no rows read)
  compares it with the shipped frontend before anything is wired, and the wiring is Member A's call.

## Phase 3: which architecture? (declared 1 Dec ~04:00, before any phase-3 run; the 3 `H` runs' dev-R tune numbers were known)

Member A (1 Dec): try every architecture, then take the best one and tune it. The task is abbreviation sense
disambiguation, a word-sense problem with a closed list of 2-4 meanings per form. The work closest to ours:
- clinical abbreviation disambiguation trains on "reverse substitution", which is our contraction (Finley et al. 2016;
  Skreta et al. 2019/2021: the data fixes mattered more than the encoder);
- the SDU@AAAI-21 acronym task was won by a BERT cross-encoder over (marked sentence, expansion) (arXiv 2103.00488);
- GlossBERT (Huang et al. 2019): marking the target helps; sentence-gloss pairs;
- BEM (Blevins & Zettlemoyer 2020): a context vector against a learned or encoded vector per meaning;
- TTS text normalization (Sproat et al. 2001): context features choose "Dr." doctor vs drive, the output constrained to
  the closed list.

**Configs** (the contraction set `H`, phase 1's recipe unless named; runs 1-3 as in phase 2; `finetune.py --arch`):

| config | architecture | heads |
|---|---|---|
| `p2:H` | phase 2's `H` (pair: reply + candidate reply) | cos, cls |
| `pairM` | pair, the form in double quotes (target marking) | cos, cls |
| `gloss` | GlossBERT-like: reply (form marked) + the meaning word | cos, cls |
| `span` | one pass over the marked reply, the form's vector | lin (25 meanings, masked to the form's), proto (BEM-like, prototypes from the meaning words) |
| `spanC` | as `span`, form vector + [CLS] | lin, proto |
| `spanX` | as `span`, [CLS] only | lin, proto |
| `spanH` | as `span`, the heads' learning rate 1e-3 | lin, proto |
| `ctx` | as `span`, the form written as [MASK] (context only: an ablation of the form itself) | lin, proto |
| `pairT` | pair, encoder from the final_v7 tagger (B_s4) | cos, cls |
| `spanT` | span (marked), encoder from the tagger | lin, proto |

Not available: a larger multilingual encoder (none on the cluster; no internet there). An LLM chooser (Gemma 4 E4B, the
fallback's model, prompted with the marked reply and the form's meanings, each meaning scored by its log-probability)
is added as a reference if time allows.

**Choice:** each `config/head` is a candidate, scored by its mean dev-R tune count right alone over runs 1-3
(`config/head/ens`, the mean log-probability of runs 1-3, as one candidate with its single count). Candidates within 2
forms of the best are ranked by mean val macro. Then the best is tuned, chosen the same way: data (`H` or `HG`, the
phase-2 arms decide whether the Gemma data helps), learning rate, epochs, EMA, the 3-run ensemble, an ensemble of two
configs. About 20-40 candidates are compared on 294 dev-R tune forms, so the winner's tune count is optimistic: dev-R hold
and dev-S are the check. They are read once, for the final pick (`report3 final`), after the pick is written to
`choice3.json` and the LOGBOOK; phase 2's bars apply to it unchanged. Phase 2's arms are still reported as declared.

**Added 1 Dec ~04:20 (after reading phase 2's `H` errors on dev-R tune, before any phase-3 number):** contraction
learns P(meaning | context) under the full words' frequencies, not under how often each meaning is written short ("Dear
Asha" contracts to "Dr. Asha", so a greeting pulls `Dr.` to dear; dev-R reads "Dr. Asha" as doctor in every row). The
classic label-shift fix is a prior correction: one bias per meaning added to the scores, fit on dev-R tune (mean NLL +
0.01 x the squared biases). Each candidate also enters as `<candidate>+prior`, its tune count from 5-fold
cross-fitting on dev-R tune (folds by id hash: each fifth read with biases fit on the other four); the final pick's
biases are fit on all of dev-R tune and then applied to dev-S and dev-R hold.

**Added 1 Dec ~04:15 (after the first sweep's dev-R tune and val numbers; dev-S and hold unread):** the two leaders are
`ctx/proto` (the form masked) and `pairM` (cos, cls), each better with the prior. Tuning configs, each 3 runs:
`ctxM` (masked and quoted), `ctxL3` / `ctxL1` (lr 3e-5 / 1e-5), `ctxE6` (6 epochs), `ctxEMA` (EMA 0.999), `pairML3`,
`pairME6`, `pairMEMA`. Mixed ensembles of two or three configs (`a/h+b/h`, every run of each, mean log-probability)
enter as candidates under the same choice rule; the number tried is listed in the result, since every extra candidate
makes the winner's tune count more optimistic.

**Added 1 Dec ~04:25 (after the zero-shot LLM chooser's dev-R tune count, 261 alone, and its mixes, up to 288; before
any number of the two below):** two more architectures.
- `llmft`: Gemma 4 E4B with LoRA (rank 16 on the text tower's attention and MLP projections, lr 1e-4, 1 epoch, 8 forms
  per step), trained to answer the gold meaning's letter under llm_choose's prompt, the options shuffled per example;
  scored as llm_choose (listed and reversed order). `llmftHG` is the same on `H` + the Gemma set. 3 runs each.
- `ngram`: a feature-based logistic regression per family (Sproat et al. 2001's shape: the form's spelling, the words at
  offsets -3..+3 and their shapes, a 10-word bag, sentence start; C from a grid by val). `ngramHG` on `H` + Gemma.
  Deterministic, laptop CPU. The val of a `...HG` config holds Gemma val rows too, so val is not compared across data sets.
- The Gemma set (`gen.py`, phase 2's `G`): 14,001 replies kept of 15,000 asked (514 dropped for an 8-word overlap with an
  eval set, 482 without the meaning's word), about 560 per meaning; `outputs/short_sense_pair/gen/gemma_stats.json`.

**Added 1 Dec ~04:45 (before any number of it):** `llm31B`, Gemma 4 31B (the Gemma set's writer, `GEMMA_SNAP`) prompted
as `llm_choose` through a local vLLM server (`llm_vllm.py`, `llm.sh VLLM=1`; letters from the top-20 log-probabilities).
A reference for how far a large prompted model gets; not a candidate for the pick (a 31B call per form does not fit the
voice path), alone or in a mix.

**Added 1 Dec ~04:50 (a fix to the tie-break, after the first `ctxHG` numbers):** a `...HG` run's own val macro holds the
Gemma val rows, where every model scores near 99, so it ranked `ctxHG` first on val by construction. The choice rule's
val is now the macro on the contraction val rows only (ids not `gen:`), from each candidate's val score files (a mix:
its parts' log-probabilities averaged, as on dev-R), without the prior. The sweep table's `val` column is this number.

**Added 1 Dec ~05:00 (after `llm31B`'s dev-R tune count, 291 alone, above every trained candidate; before any number of
the configs below):** distillation (knowledge distillation from an LLM teacher, the usual way to put a large model's
choices into a small one). `llm31B` scores the train rows of `H` and of the Gemma set (`llm_vllm.py --splits train,val`,
`llm.sh VLLM=1 SPLITS=train,val GEMMA=1`, out `$W/short_sense_pair/teacher31B`); its scores, renormalised over the
form's meanings, are the soft label. The student's loss per form is (1 - KD) x the cross-entropy to the gold meaning +
KD x the cross-entropy to the teacher's distribution (`finetune.py --teacher --kd`; a meaning's probability is the
log-sum-exp of its spellings' scores). Labels from an open model, so PS §9 holds; the teacher's model, prompt and
decoding are in its `meta.json`. Configs, 3 runs each, under the same choice rule: `ctxEMAT` (`ctxEMA` on `H`, KD 0.5),
`ctxEMATHG` (KD 0.5) and `ctxEMAT1HG` (KD 1, gold unused) on `H` + Gemma, `ctxTHG` (no EMA, KD 0.5, `HG`), `pairMT`
(KD 0.5, `H`), `pairMTHG` (KD 0.5), `pairMT1HG` (KD 1). The question it answers: does the Gemma set hurt (phase 2)
because of its labels (the meaning Gemma was asked to write, not the one a reader hears), which the teacher replaces?

**Added 1 Dec ~05:30 (after the teacher's agreement with the train labels, and `ctxEMAT`'s and two `pairMT` runs'
counts; before any number of the config below):** the teacher disagrees with the written meaning on 2.2% of `H`'s train
rows and 7.5% of the Gemma set's, 476 of the 949 being Gemma's "dear" read as doctor (a greeting "Dear Asha" contracted
to "Dr. Asha" is heard as doctor). `llmftTHG`: `llmft` (Gemma 4 E4B LoRA) trained on `H` + the Gemma set with every
train row's meaning replaced by the teacher's top meaning (hard distillation: `relabel.py`, files `contraction_t.jsonl`
/ `gemma_t.jsonl`, `GEMMA=T`; val rows keep their written meaning). 3 runs, the same choice rule.

**Added 1 Dec ~05:45 (after the first distillation round's dev-R tune and val numbers; dev-S and hold unread):** the
teacher's labels fix the Gemma set: `ctxEMAHG` 263.3 with the prior, 240.7 without; `ctxEMATHG` 285.7 / 258.0;
`ctxEMAT1HG` (KD 1) 286.3 / 281.7, the best single config and the first whose count without the prior is close to its
count with it. EMA matters under distillation too (`ctxTHG` 282.0). Second round, 3 runs each, around `ctxEMAT1HG`:
`ctxEMArHG` (hard labels: `GEMMA=T`, no KD), `ctxL1T1HG` (lr 1e-5, no EMA), `ctxEMA5T1HG` (EMA 0.9995: twice the steps
on `HG`), `spanEMAT1HG` (the form visible and quoted: does masking still help when the labels come from a reader of the
form?), `pairMEMAT1HG` (pair, EMA). Candidates so far: about 320 (the sweep table lists them).
A fix to the ranking (~06:00, before any dev-S or hold read): a candidate and its `~prior` twin share one val (val is
read without the prior), so a tie on val was broken by list order; it now goes to the higher dev-R tune count, then the
name.

**Added 1 Dec ~06:15 (after the second round's dev-R tune and val numbers; `llmftTHG` running, its numbers unseen; dev-S
and hold unread):** hard labels beat soft ones for the MuRIL `ctx` model (`ctxEMArHG` 287.7 with the prior, 283.7
without, the best single config; `ctxEMA5T1HG` 285.3, `ctxL1T1HG` 283.7, `pairMEMAT1HG` cls 283.0, `spanEMAT1HG` 274.7:
the form masked still helps). The best mixes reach 293 of 294 (MuRIL `ctx` + the fine-tuned E4B, with the prior). Third
and last tuning round, 3 runs each, around `ctxEMArHG`: `ctxEMA5rHG` (EMA 0.9995 on the teacher's hard labels) and
`ctxEMArT5HG` (hard labels + KD 0.5 to the teacher's distribution). After it: the pick by the choice rule, then `report3
final`. Candidates by then: about 350.

**Added 1 Dec ~06:20 (after `llmftTHG`'s first two runs, 292 and 293 alone, and its mixes up to 294; dev-S and hold
unread):** dev-R tune is saturated (the top candidates are 1 or 0 forms from 294), so no further tuning round: the rest
would fit the 294 forms' noise. The final sweep adds the third round's configs and the mixes of `ctxEMA5rHG` /
`ctxEMArT5HG` with `llmftTHG`; then the pick by the choice rule as declared (the tie band of 2 forms ranked by contraction
val), `report3 final`.

**Added 1 Dec ~06:35 (after `report3 final`: the pick passed every bar, below):** no phase-3 run kept its weights (the
sweep wrote score files only), and phase 1's weights rerun did not reproduce its pass. The pick's 9 runs (`ctxEMArHG`,
`pairM`, `llmftTHG`, runs 1-3, same recipe and seeds) are trained again with their weights written (`TAG=_w
EXTRA=SAVE=1 sweep3.sh`; run dirs `p3_<config>_w_r<k>`). This is a reproduction check, not a new choice: the rerun mix
`ctxEMArHG_w/proto+pairM_w/cls+llmftTHG_w/llm` is read on dev-R tune, val, dev-S and dev-R hold and reported beside
the pick (dev-S and hold read a second time as a check only, as in phase 1). It passes if it still meets every bar the
pick met. The weights are what any wiring would load; the wiring is Member A's call.

**Added 1 Dec ~11:05 (after the final and the reproduction reads; Member A asks what the MuRIL parts score without the
E4B LoRA):** an exploratory read, not a choice: the pick stays, and dev-S and dev-R hold are read again (hold a third
time), so these numbers are not a held-out estimate. Read with `report3 explore` (`results3_explore.md`), four MuRIL-only
mixes, their dev-R tune and val known before the read (tune alone of 294, rules 289; contraction val macro):
- `ctxEMArHG_w/proto+pairM_w/cls~prior`: the pick's saved MuRIL weights without E4B, with the prior (285, val 96.1);
- `ctxEMArHG_w/proto+pairM_w/cls`: the same without the prior (280);
- `ctxEMArHG/proto+pairM/cls~prior`: the first training's runs (288, val 97.2; no weights kept);
- `ctxEMA/proto+ctxHG/lin+pairM/cls~prior`: the choice rule over MuRIL-only candidates only (best mean 289, its tie band
  ranked by val: 287, val 98.3); no part trained on the 31B teacher's labels (no weights kept).

Any MuRIL-only wiring would need a read on data none of this has touched (the eval validation split, decode level).

**Added 1 Dec ~11:45 (Member A: test it on the eval validation split; before any score on it):** items
`evalsets.evalv()`: the eval set's validation split, the family forms whose meaning the gold spoken text (`normalised`)
states, by dev-R's rule (the clean rows plant nothing). 99 forms: 84 Dr doctor, 4 Dt dated, 3 min minimum, 3 Sr senior,
3 Pt patient, 2 Col colonel. The test split is not read. The rules' reading comes from `rules_reading` as on dev-R; the
margins and the prior are dev-R tune's, as above (nothing is fit on these forms). Scored on the cluster by `chooser.py score`
with the saved weights; read with `report3 evalv` (`results3_evalv.md`):
- references: the rules; the shipped default, rules first + `l2r` (MuRIL's word where the rules left the form as
  written and its margin is >= 2 nats, `frontend/planner/sense_mlm.py`);
- A: `ctxEMArHG_w/proto+pairM_w/cls~prior`, the MuRIL-only option proposed to Member A (`first_rf`; alone and `first`
  reported);
- B: `ctxEMArHG_w/proto+pairM_w/cls`, the same without the prior;
- C: `ctxEMArHG_w/proto+pairM_w/cls+llmftTHG_w/llm`, the pick's saved weights (with E4B).

Criterion for A `first_rf` (the proposal): on these 99 forms, no more forms wrong than the shipped default. Everything
else is reported. 99 forms, 84 of one meaning: this checks that a chooser does not break the readings agent replies
need (the `Dr. <name>` -> "Dear" failure of `l2r` first on dev-R); it cannot separate the options on the other families.

## Result, phase 2 (1 Dec)

Arm chosen on dev-R tune as declared: **`H_ens`** (266 of 294 alone; `H` 262.3 mean, `G` 226.7, `HG` 226.3, `HG_ema`
224.3). Its bars: `alone` **fails** (dev-S 91.2, +11.5 [+9.7, +13.4], passes; dev-R tune 266 < 286 and hold 100 < 106
fail); `first` passes dev-S (88.0, +8.4 [+6.8, +10.1]) and hold (108 vs the rules' 107); `first_rf` passes dev-S (89.3,
+9.7 [+8.2, +11.3]) and hold (108). So phase 2 alone would have kept the rules in charge, with `pair_ft` above a margin.

Reported, not chosen: on dev-S the Gemma arms read better alone than `H` (`G` 93.9-95.2, `HG` 95.5-96.2, `H` 90.2-91.7),
while on dev-R tune they read worse (226 vs 262). The two dev sets disagree about the Gemma data's labels: dev-R reads
"Dr. Asha" as doctor in every row, and the Gemma set wrote such replies as "Dear Asha" (phase 3's teacher reads 476 of
them as doctor). Outputs: `outputs/short_sense_pair_p2/`.

## Result, phase 3 (1 Dec)

**Pick (choice rule, `choice3.json`, LOGBOOK 1 Dec 06:25): `ctxEMArHG/proto+pairM/cls+llmftTHG/llm`**, the mean
log-probability of 9 scorers: MuRIL `ctx` (form masked, EMA, the teacher's hard labels on `H` + Gemma) runs 1-3, MuRIL
`pairM` cls (`H`, form quoted) runs 1-3, Gemma 4 E4B LoRA (`llmftTHG`, the teacher's hard labels) runs 1-3; no prior.
424 candidates were ranked (single configs, their 3-run ensembles, `~prior` twins and mixes); the pick and its `~prior`
twin tie at 294 of 294 and on val (97.6); the declared name tie-break took the one without the prior.

Final read (`report3 final`, dev-S and dev-R hold read once; `results3_final.md`). dev-S: macro over the 9 families,
1,928 gold forms, bootstrap vs rules first + l2r (79.6). `bars`: the combinations whose bars every run of the row meets (alone, first, first_rf).

| candidate | dev-R tune alone (of 294; rules 289) | dev-S alone | dev-S first_rf | dev-R hold alone (of 113; rules 107) | bars |
|---|---|---|---|---|---|
| **pick** | **294** | **98.8** (+19.2 [+17.5, +20.9]) | 98.8 | **113** | all |
| pick `~prior` | 294 | 98.4 | 98.4 | 113 | all |
| `llmftTHG/llm` runs 1/2/3 | 292 / 293 / 293 | 96.3 / 98.1 / 98.5 | same | 113 / 112 / 112 | all |
| `llmftTHG/llm/ens` | 293 | 98.7 | 98.7 | 113 | all |
| `ctxEMArHG/proto+llmftTHG/llm` | 293 | 98.8 | 98.8 | 113 | all |
| `ctxEMArHG/proto~prior` runs 1/2/3 | 288 / 287 / 288 | 93.6 / 93.7 / 93.2 | 93.2 / 93.2 / 92.9 | 111 / 113 / 112 | all |
| `ctxEMArHG/proto` runs 1/2/3 | 281 / 286 / 284 | 94.5 / 94.4 / 93.0 | 93.8 / 93.7 / 93.4 | 109 / 112 / 110 | first, first_rf |
| `ctxEMArT5HG/proto~prior` runs 1/2/3 | 289 / 288 / 288 | 93.3 / 93.5 / 93.6 | 93.3 / 93.2 / 93.2 | 112 / 113 / 110 | all |
| `ctxEMA/proto~prior` (no teacher) | 286 / 283 / 282 | 89.8 / 92.2 / 90.2 | 90.5 / 90.5 / 89.7 | 110 / 109 / 108 | first, first_rf |
| `llmft/llm~prior` (no teacher) | 280 / 283 / 280 | 93.7 / 94.7 / 96.2 | 93.7 / 95.3 / 95.6 | 108 / 106 / 106 | first, first_rf |
| `pairM/cls~prior` | 272 / 268 / 273 | 85.0 / 86.4 / 86.2 | 85.8 / 85.2 / 85.4 | 101 / 98 / 102 | first, first_rf |
| `p2:H/cos` (phase 2's recipe) | 270 / 253 / 264 | 91.1 / 90.2 / 91.7 | 88.7 / 86.7 / 89.8 | 99 / 95 / 102 | first, first_rf |
| `llmE4B/llm` (zero-shot E4B) | 261 | 83.2 | 82.1 | 100 | first_rf |
| `ngramHG/ngram` (Sproat-style features) | 224 | 84.6 | 80.3 | 84 | none |
| `llm31B/llm` (the teacher; reference, not a candidate) | 291 | 98.0 | 98.0 | 111 | (all) |

`rules_first` (the shipped shape, the model in l2r's place) reaches only 80.7 with the pick: the rules decide most forms
and are wrong on them. The gain is in letting the model choose. The pick fixes 6 hold forms the rules miss (3 saint
read as street, dated, doctor, minimum) and breaks none.

**dev-S per meaning, pick vs rules first + l2r:** colonel 100 / 100, colony 98.5 / 0, column 100 / 100; credit 100 / 98.8,
crore 95.5 / 100; dear 95.9 / 0, debit 100 / 90.5, doctor 100 / 94.5, drive 100 / 84.8; dated 100 / 100, district 100 /
100; minimum 100 / 85, minutes 100 / 98.5; pandit 96.8 / 96.8, patient 91.9 / 33.9, point 100 / 100; second 100 / 100,
secretary 100 / 83.8, section 100 / 98.8, sector 96.2 / 45; senior 98.8 / 100, serial 100 / 0; saint 100 / 80.8, station
97.7 / 0, street 94.5 / 98.6. Its misses: patient read as point 5, crore as credit 4, dear as doctor 3, sector as section 3,
street as station 3, pandit as point 2, single others. It loses to the rules on crore (-4.5), senior (-1.2) and street
(-4.1).

**What the ablations say** (dev-R tune alone, mean of runs 1-3; the sweep table `results3_sweep.md` lists all 424):
- Distilling Gemma 4 31B is the lever: `llmft` 266.0 -> `llmftTHG` 292.7; MuRIL `ctxEMA` 264.0 -> `ctxEMArHG` 283.7.
  The teacher's hard labels beat its soft ones (`ctxEMAT1HG` KD 1: 281.7; `ctxEMATHG` KD 0.5: 258.0) and adding KD 0.5 on top
  of hard labels changes nothing (`ctxEMArT5HG` 284.0).
- The Gemma set helps only under the teacher's labels: with its written labels `ctxEMAHG` 240.7, `pairMHG` 221.3.
- Masking the form beats marking it (`ctx/proto` 256.3 > `span/proto` 253.0 with no teacher; `ctxEMAT1HG` 281.7 >
  `spanEMAT1HG` 268.7 with one): the context carries the meaning, and the written form (Dr / Dr. / DR) misleads.
- EMA helps MuRIL (`ctxEMA` 264.0 vs `ctx` 256.3), so does lr 1e-5 (`ctxL1` 265.0), not both (`ctxL1EMA` 244.7);
  6 epochs, the tagger's encoder, gloss pairs, [CLS] pooling and the linear head do not help.
- The prior correction (cross-fit) helps 75 of 90 single config/heads, median +12 forms:
  - the most under the Gemma set's written labels (up to +57);
  - +15 for the undistilled E4B;
  - +1 to +5 for the distilled MuRIL `proto` models;
  - 0 for `llmftTHG` (292.7 either way).

  It hurts 14, all but one with the 25-way linear head (`lin`), by up to -30.
- The pair cross-encoder (`pairM`) is weaker alone than `ctx`; in the pick it adds 1 tune form over
  `ctxEMArHG/proto+llmftTHG/llm` (293) and nothing on dev-S (98.8 both) or hold (113 both).

**Caveats.**
- dev-R was written by Gemma 4 31B, the teacher, and much of its gold meaning comes from Gemma's own readings, so dev-R
  tune and hold partly measure agreement with the teacher. The teacher itself scores 291 / 111 there.
- dev-S was written by Qwen, and its gold is the meaning Qwen agreed on, with contested rows dropped. On it the pick
  (98.8) also beats the teacher (98.0), so the gain is not only imitation of dev-R's writer. dev-S was partly read for
  phase 2's briefs (disclosure above).
- Both sets are written by LLMs. No human-written agent text with these 9 families was read. The eval set stays unread
  until a bench run.
- 424 candidates were ranked on 294 tune forms, so the pick's 294 is optimistic. dev-S and hold are the check, read
  once.
- The sweep's runs kept no weights; the pick's 9 runs were trained again with them (reproduction, below).

**Cost** (A100, from the runs' logs):
- `ctx`: ~0.8 ms per form per run.
- `pairM`: ~1.8 ms per form per run (one pass per candidate meaning).
- `llmft`: ~30 ms per form per adapter, both option orders, batches of 16.
- The pick ≈ 3 x 30 + 3 x 0.8 + 3 x 1.8 ≈ 98 ms per form, batched. E4B is already loaded as the fallback's model, and the
  3 LoRA adapters would sit on it.

Cheaper variants that also pass every bar:
- `llmftTHG/llm/ens`: 3 adapters, 98.7 / 113.
- `llmftTHG/llm` run 3 alone: 1 adapter, ~30 ms, 98.5 / 112.
- `ctxEMArHG/proto~prior` (MuRIL only, ~1 ms): 93.2-93.7 / 111-113.

GPU: about 16 standard-queue GPU-hours for phases 2 and 3 before the reruns (LLM and generation ~5.5, MuRIL ~10.7).

### Reproduction and the saved weights (1 Dec ~07:15)

The pick's 9 runs were trained again, same recipe and seeds, with their weights written (`p3_<config>_w_r<k>`, cluster
228313-228317, 228319-228321, 228323; 228318 was held by the scheduler and sent again as 228323). Read as declared at
~06:35 (`report3 repro`, `results3_repro.md`; dev-S and dev-R hold read a second time, as a check):

| mix | dev-R tune alone | dev-S alone | dev-R hold alone | bars |
|---|---|---|---|---|
| pick (first training) | 294 | 98.8 (+19.2 [+17.5, +20.9]) | 113 | all |
| rerun `ctxEMArHG_w/proto+pairM_w/cls+llmftTHG_w/llm` | 293 | 98.7 (+19.1 [+17.5, +20.9]) | 113 | all |
| rerun `llmftTHG_w/llm` runs 1/2/3 | 293 / 291 / 292 | 97.4 / 98.3 / 97.9 | 113 / 113 / 112 | all |

**The pick reproduces: the rerun mix meets every bar.** Its one dev-R tune miss is "stock update-க்கு min time" read
as minutes (gold minimum, 0.5). The pick's row in `results3_repro.md` equals `results3_final.md` (the `report3`
refactor changed nothing).

Training is not bit-reproducible on the GPU. The `ctx` reruns match their first runs exactly (tune and val). The
`pairM` reruns drift after about step 450: run 1 matches; runs 2 and 3 get 238 and 261 where the first runs got 264
and 266. The E4B LoRA reruns differ from step 250 on: 293 / 291 / 292, where the first runs got 292 / 293 / 293. The mix
absorbs this; `pairM` alone does not. Its run 2 rerun fails the `first` bar on dev-S (75.5, -4.1).

**The saved weights reproduce their scores** (`chooser.py parity`, cluster 228447, debug queue, A100;
`outputs/short_sense_pair_p3/chooser/parity_pick_w.json`; dev-R tune only). Each part was loaded from `best_<head>` and
scored the 294 forms again:
- no part's top meaning changed;
- largest score difference: `ctx` 0.03, `pairM` 0, E4B 0.19 nats (bf16, batches padded differently);
- the 9-part mix picks the same meaning on every form (293 = 293).

With an E4B adapter merged into the base weights, the scores move up to 0.31 nats and no top meaning changes.

Time per form (HF transformers, no compilation):

| part | one form per call (the voice path) | batches of 16 |
|---|---|---|
| `ctx` | 12 ms | 1-2 ms |
| `pairM` | 12 ms | 2-3 ms |
| E4B + LoRA adapter | 227 ms (139 ms merged) | 34 ms (23 ms merged) |

The pick at one form per call:
- ≈ 3 x 227 + 6 x 12 ≈ 0.75 s per form, on top of the reply. Merged adapters would need a copy of E4B each.
- One merged adapter (`llmftTHG/llm` run 3 alone: 98.5 / 112): ≈ 0.14 s.
- MuRIL `ctxEMArHG/proto~prior` alone: ≈ 12 ms per run.

The weights stay on the cluster: `$W/short_sense_pair/runs/p3_{ctxEMArHG,pairM,llmftTHG}_w_r{1,2,3}/best_{proto,cls,llm}`.

GPU, the whole study (phases 1-3, the reruns included): about 18.7 standard-queue GPU-hours over 155 jobs. The parity
checks ran on the debug queue.

### Exploratory: the MuRIL parts without E4B (1 Dec ~11:10, not a choice)

Read as declared at ~11:05 (`report3 explore`, `results3_explore.md`). dev-S and dev-R hold had been read before, so
these numbers are not held out. Alone, in place of the rules:

| mix | parts | dev-R tune | dev-S | dev-R hold | bars |
|---|---|---|---|---|---|
| the pick (MuRIL + E4B) | 9 | 294 | 98.8 | 113 | all |
| saved MuRIL weights `ctxEMArHG_w/proto+pairM_w/cls~prior` | 6 | 285 | 93.9 (+14.3 [+12.5, +16.0]) | 111 | first, first_rf (alone: tune 285 < 286) |
| the same without the prior | 6 | 280 | 95.2 (+15.6 [+13.7, +17.4]) | 109 | - |
| first training's MuRIL runs, prior | 6 | 288 | 94.1 (+14.5 [+12.8, +16.1]) | 111 | - |
| no 31B-teacher labels `ctxEMA/proto+ctxHG/lin+pairM/cls~prior` | 9 | 287 | 92.5 (+12.9 [+11.2, +14.7]) | 111 | - |

Bars were checked for the first row only. dev-R tune: rules 289. dev-S: rules first + l2r 79.6. dev-R hold: rules 107.

Without E4B:
- dev-S drops about 5 points and dev-R hold 2 forms. Every MuRIL-only mix is still 13 to 16 points over the reference.
- On hold, the MuRIL-only mixes read "dated" as "district" on 2 to 4 forms. With `first` (MuRIL decides above a margin set
  on tune, else the rules) the saved weights get hold 113 and dev-S 92.2.
- The prior, fit on dev-R tune, helps there and costs 1.3 on dev-S: the two sets do not share a meaning distribution.
- At one form per call, the 6 MuRIL parts take about 70 ms in a row (12 ms each), against about 0.75 s for the pick.

### Eval validation (1 Dec ~14:00, as declared at ~11:45)

Scored on the cluster by `chooser.py score` (job 229384, debug queue, the 9 saved parts and the shipped `l2r` reader), read
with `report3 evalv` (`results3_evalv.md`, `evalv3.json`). 99 forms; margins and the prior are dev-R tune's.

| system | wrong of 99 | Dr doctor (84) | Dt dated (4) | Pt patient (3) | Sr senior (3) | min (3), Col (2) |
|---|---|---|---|---|---|---|
| rules | 7 | 81 | 3 | 0 | 3 | all |
| shipped: rules first + `l2r` (τ 2) | 5 | 81 | 3 | 2 | 3 | all |
| `l2r` alone | 61 | 29 | 2 | 2 | 0 | all |
| **A** `ctxEMArHG_w/proto+pairM_w/cls~prior` `first_rf` (m 0.717) | **0** | 84 | 4 | 3 | 3 | all |
| A `alone` / `first` | 3 / 2 | 83 / 84 | 4 / 4 | 3 / 1 | 1 / 3 | all |
| B (A without the prior) `first_rf` (m 0.634) | 1 | 84 | 3 | 3 | 3 | all |
| C, the pick with E4B, `first_rf` (m 0) | 1 | 84 | 3 | 3 | 3 | all |

**Criterion: A `first_rf` passes** (0 wrong, the shipped default 5).

- The shipped default's misses:
  - "Sir **Dr.** <Tamil-script name>" read as Drive, 3 forms. `rules/lib/readers.star` reads Dr after a capitalised word
    as Drive when the next word is not capitalised, and a Tamil-script name has no capital.
  - "**Dt.** application-ல" read as District: "application" is not a `document_word`.
  - "**Pt.** மருந்துகளை" left as written: no cue, and `l2r`'s margin is below 2.
  - The renderer cases are in `docs/wrong_cases.md` (WC-64 to WC-66); they are not fixed from eval rows.
- Every chooser `first_rf` reads the 3 Drive forms as doctor and the 3 Pt forms as patient. Only the prior moves "Dt.
  application" to dated.
- `alone` misreads "Sr. Cit." (senior citizen) as serial (2 forms): `first_rf` keeps the rules there.
- `l2r` alone reads 55 "Dr. <name>" as Dear. That is why the shipped default runs it only where the rules leave the form.
- 99 forms, 84 of one meaning: this shows that the chooser does not break agent-reply readings. It does not separate A, B
  and C (one form apart).

**Added 1 Dec ~14:15 (Member A): the prior is withdrawn.** It is one bias per meaning fit on dev-R tune: 294 forms, 8 of
the 25 meanings, no dear and no station. So it encodes dev-R's meaning mix, not the mix of agent replies, and the 9
families are a small subset of the short forms a reply can hold. It was also kept on the same dev-R tune count it was
fit on. Its dev-S cost (the Dr family 92 → 77 alone, the dear rows) showed this. No `~prior` candidate is proposed or
wired. The MuRIL-only proposal is **B, `ctxEMArHG_w/proto+pairM_w/cls` `first_rf`** (m 0.634):

| B `first_rf` | dev-R tune | dev-S | dev-R hold | eval validation |
|---|---|---|---|---|
| B | 290 (rules 289) | 95.0 (+15.4 [+13.6, +17.0]) | 110 (rules 107) | 1 wrong (shipped default 5) |

- B passes the `first_rf` bars on these numbers (read in the exploratory read and here).
- The declared eval criterion was A's, so B's pass on it is reported, not a held-out test.
- B's eval miss is "Dt. application" (district, as the shipped default reads it).
- Its margin m is still set on dev-R tune: one confidence threshold for deferring to the rules, not a per-meaning weight.

**Added 1 Dec ~14:25 (Member A: "wire B into the main pipeline"):** B `first_rf` (m 0.634) is the frontend's default,
`frontend/planner/sense_pair.py`, read from `$SENSE_PAIR` (manifest.json + the six parts' saved weights). The study code is
unchanged; the runtime is a port of `finetune.py`'s views and heads, `chooser.py`'s mix and `report2`'s `first_rf`, so it
must give the study's numbers. The check, declared before it runs: `chooser.py runtime` (cluster, debug queue) loads the
module from the staged weights and reads every dev-R tune and eval validation form as the study tagged it; `wire_check.py`
(laptop, no model) compares its mix with the mean of the six runs' stored scores and its rules' meaning (off the pipeline's
trace) with the study's `rules_reading` cache. Pass: no top meaning differs, mixed log-probabilities within 0.05, B
`first_rf` right counts equal (dev-R tune 290, eval validation 98 of 99). A failure is reported and the default goes back to
`l2r` until it is fixed.

## Wired in (1 Dec)

Read as declared at ~14:25. cluster jobs 229552 and 229592 (debug queue, A100; 229499 crashed in `SensePair.load`, which
compared part 0's embeddings after moving it to the GPU, fixed), `wire_check.py` on the laptop, outputs
`outputs/short_sense_pair_p3/chooser/runtime*.jsonl` and `wire_check.json`.

| | dev-R tune (294) | eval validation (99) |
|---|---|---|
| top meaning differs from the study's mix | 0 | 0 |
| rules' meaning off the trace differs from `rules_reading` | 0 | 0 |
| largest difference of a mixed log-probability | 0.050 | 0.068 |
| B `first_rf` right: study / runtime (rules alone) | 290 / **289** (289) | 98 / 98 (92) |

**Bar: FAIL** on two of its terms: the largest difference on eval validation is 0.068, over 0.05, and one dev-R tune form
flips. On `devr:ta-en:D361#5` the margin is 0.588 in the study's batch and 0.640 alone. That crosses m 0.634, so the
runtime overrides the rules' right "dated" with district.

- **Cause: the shape of a batch under bf16, not the port.** Scored in the study's batches of 16 (the eval validation forms
  in `evalsets` order, `runtime.parts.jsonl`), each of the six parts gives its run's stored scores exactly (largest
  difference 0.0, no top meaning differs). The runtime reads one reply per call, so its padding differs and bf16 moves a
  mixed log-probability by up to about 0.07. The 0.05 bound did not allow for that, and m sits on a dev-R tune form by
  construction (the smallest margin not below the rules), so a form near it can flip.
- **The declared revert to `l2r` is not applied.** Member A asked for B wired in, and what failed is the tolerance, not
  the port. One reply per call reads dev-R tune as the rules do (289) and eval validation as the study (98 of 99, still
  missing "Dt. application", WC-65). He decides whether to revert (`RIME_SENSE` default in `frontend/settings.py`).
- Load 37 to 47 s (six parts from disk, one shared embeddings module). GPU 2.5 to 2.7 GB. 51 ms per form, one form per
  call (p95 52 ms). On a CPU the encoder runs in fp32, so its scores differ from the GPU's by the same order. Not timed on
  a CPU.
- The planner's and settings' tests and `test_xlit_modes` pass with torch (laptop CPU env). The cluster eval env has no
  pytest.
- Validation rows WC-64 (3 forms, "Sir Dr. <Tamil-script name>" read as Drive) and WC-66 ("Pt." left as written) read
  right under the default and are closed in `docs/wrong_cases.md`. The real tagger was not run on them: the forms were
  tagged SHORT, as in the study.

## Phase 4: the real tagger, and fewer scorers (declared 1 Dec ~15:15, before any phase-4 number)

Member A (1 Dec ~15:10): "why 6? can you try and train fewer that somehow retain this performance?", then "prioritise
[the real-tagger bench] and [one span and one pair scorer]". Why six: the phase-3 pick had 9 parts (3 span, 3 pair,
3 E4B). B is that pick with E4B dropped (README "Added 1 Dec ~14:15"). Nobody chose six as the smallest count that
works. dev-S and dev-R hold have already been read several times (phase-3 final, repro, explore), and eval validation
twice (~14:00, the wiring check). So every number below compares a system with B on the same forms. None is a held-out
estimate.

**4-0, the real tagger (the bench).** The bench (`eval/jobs/holy.sh`) on the eval validation split, text stages only:
items, tag (final_v7 `B_s4`), xlit decode/e2e, `run spans` at decode and e2e, score. It runs once per setting,
`RIME_SENSE` = `pair` / `l2r` / `0`, each in its own folder under `$W/short_sense_pair/bench/`. The settings share the
tagger's and transliteration's files (copied from the `pair` folder), so only `run` and `score` differ. Read by
`bench_read.py`:
- (i) Per eval validation form (the 99 of `evalsets.evalv`): does the tagger's label let the ranker read the form
  (`sense_mlm._target`)? Which meaning does each setting say? The meaning is found by `evalsets._spoken_senses` on the
  output, the same detector that read the gold, and is scored right or wrong against the gold.
- (ii) Over the whole split: the replies whose text differs between settings, and the strict score per setting.

This measures; it does not choose. Every reply where `pair` loses a fact verdict that `l2r` has is listed with its text.

**4a, subsets of B's parts (no training; the stored scores).** Candidates:
- `S1P1`: one span run with one pair run, all 9 pairings.
- `S1`: one span run alone (3 runs).
- `S3`: the three span runs.
- `P3`: the three pair runs.

Each is read under `first_rf`, its margin set on dev-R tune by B's rule (the smallest margin at which the count right
is not below the rules'). B is read beside them in the same pass. The bars come from B's numbers:
1. dev-S macro ≥ B's − 0.5;
2. dev-R hold right ≥ B's;
3. eval validation wrong ≤ B's;
4. dev-R tune right ≥ B's − 1.

A recipe with several runs or pairings (`S1P1`, `S1`) passes only when every one of them passes; `S3` and `P3` are
judged on their own numbers. If `S1P1` passes, the pairing that would ship is span r1 + pair r1, fixed now, not the
best of the 9. If several recipes pass, the one with the fewest encoder passes per form is proposed. Changing the
default is Member A's decision.

**4b, one trained model (one encoder pass per form), after 4-0 and 4a.** Candidates, each 3 runs, on `ctxEMArHG`'s
recipe and data unless named:
- `soup`: the uniform average of the weights of `ctxEMArHG_w` r1-3 (encoder, prototypes, scale). No training.
- `kd`: trained with B's mixed distribution over the form's meanings as a soft target, beside the gold
  (`finetune.py --teacher --kd`).
- `kdX`: as `kd`, plus a transfer set the teacher has not seen. New Gemma 4 31B replies come from `gen.py`, with new
  request indices and the same prompt and settings. Each is labelled with B's distribution only. Its checkpoint,
  prompt, settings and size are recorded for the manifest (PS §9: the sentences come from an open model, the labels
  from code over open models).

4a's bars apply to every run. The literature (seed ensembles distilled into one student; Hinton et al. 2015 and later)
expects most of the gain from data the teacher did not train on. B was trained on the `kd` rows, so on those rows its
distribution is close to the hard label.

**4c, speed.** These are changes to how the same weights run, never to what they compute. Measured: fp32 against
bf16, and CUDA-graph capture per (batch, length) bucket, on an A100 (debug queue) and on a laptop CPU. A change passes
when its top meanings on dev-R tune and eval validation equal the eager run's and its largest mixed difference is
stated. Reported as ms per form, one form per call.

**4a result (1 Dec ~15:30, `report4.py subsets`, `outputs/short_sense_pair_p3/results4_subsets.md`): no recipe passes.**

| run | parts | margin | dev-R tune | dev-S | dev-R hold | evalv wrong | bars |
|---|---|---|---|---|---|---|---|
| B | 6 | 0.634 | 290/294 | 94.97 | 110/113 | 1 | (the bars) |
| S1P1 (9 pairings) | 2 | 0.57-1.15 | 289-292 | 93.04-94.67 | 109-111 | 1-2 | 2 of 9 pass (s1p2, s2p2); the declared s1p1 fails dev-S and evalv |
| S1 (3 runs) | 1 | 0.70-1.26 | 290-292 | 93.42-93.81 | 112 | 1 | all fail dev-S |
| S3 | 3 | 1.0 | 291/294 | 94.14 | 112/113 | 1 | fails dev-S |
| P3 | 3 | 1.11 | 289/294 | 88.93 | 107/113 | 3 | fails dev-S, hold, evalv |

Seen, not chosen on: a span run alone without the rules (`alone`) reads dev-S at 92.95-94.49, close to B's
`first_rf`. Under `first_rf` the subsets lose dev-S mostly where the tune-set rule set a high margin (S1/s2: 1.26, `alone`
94.40, `first_rf` 93.75). The margin rule on 294 tune forms is noisy; idea 3 (a margin fixed in advance) is the test of
that, not a reason to pick here.

**Added 1 Dec ~15:40, 4b's settings, after the 4a read and before any 4b number.**
- `soup`: `ctxEMArHG_w` r1-3, `best_proto`: encoder, linear head, prototypes and log scale averaged uniformly
  (`chooser.py soup`, run dir `p4_soup`). One soup, as averaging has no seed; it passes on its own numbers. Its scores on
  dev-R, dev-S and eval validation come from `chooser.py score --set devr devs evalv`.
- Teacher: B's six parts and B's mix (mean log-probability over the form's meanings), on the train rows of
  `contraction_t.jsonl` + `gemma_t.jsonl` (the span parts' data), and for `kdX` also on every row of the transfer set
  (`chooser.py teacher`, `$W/short_sense_pair/teacherB/`).
- `kd`, `kdX`: `ctxEMArHG`'s recipe (span, form masked, EMA 0.999, `GEMMA=T`, its epochs and lr), `KD=0.7`, temperature 2
  (on the teacher and the student, the term times 4; Hinton et al. 2015), runs 1-3, weights saved (`p4_kd_r<k>`,
  `p4_kdX_r<k>`). A transfer row trains on the teacher's term alone.
- Transfer set: `gen.py` request numbers 30-59 for every (meaning, pair, script). That is 3,000 requests of 5 replies to
  Gemma 4 31B, with phase 2's prompt, sampling, schema and seed rule. The build keeps phase 2's filters (one hit, no other
  meaning of the family, no short form, no duplicate, no 8 words shared with an eval set) and adds one: a reply whose text
  is among phase 2's raw replies is dropped. Every row is a transfer row, whatever its split field says (`gemma_x.jsonl`).
- Read by `report4.py` (stage `4b`) like 4a: `first_rf`, the margin per run by B's rule on dev-R tune, 4a's bars, a recipe
  passes when every run passes. If several pass, the simplest is proposed: `soup` (no training), then `kd` (no new
  data), then `kdX`. The run that would ship is r1, fixed now. Changing the default is Member A's decision.

**Added 1 Dec ~15:45, 4c's engine, before any 4c number.** `fast.py`. The three span parts read the same tokens, and so
do the three pair parts. So each architecture's three encoders run as one stacked model: each projection's weights are
stacked on a part axis and applied with one batched matmul, and the shared embeddings (frozen in training) run once.
The forward is written out in full (no host sync, no branch on the data), so it can be captured as one CUDA graph per
(rows, tokens) bucket. Inputs are padded to the bucket; padded keys are masked and padded rows dropped. The precision is
the runtime's: matmuls and attention in bf16; residual stream, LayerNorm and embeddings in fp32. The mix and the pick
rule are `SensePair._mix` and `first_rf`, unchanged. Variants, each timed one form per call on dev-R tune + eval
validation: `eager` (the runtime as wired; the reference), `eager_fp32`, `stacked`, `graphs` (stacked + graphs). On the
CPU: `eager` and `stacked_fp32`. A variant passes when every form's top meaning and every `first_rf` decision equal
`eager`'s. Its largest mixed difference and its count right per set are stated. `fast.py check` compares the stacked
encoder with HF `BertModel` (fp32, padded batch, 3 random small BERTs) before the timing; a laptop run gave a largest
difference of 0.0 (5e-7 with a padded tail). If a variant passes, wiring it into `sense_pair.py` is Member A's decision.

**Added 1 Dec ~15:55, idea 3: a margin fixed in advance (exploratory, before its numbers).** 4a's read suggests that
the margin set on 294 tune forms is noisy (its grid is the quantiles of the run's own margins). The test: every 4a
candidate, and each 4b recipe once its scores exist, read under `first_rf` at one margin fixed without data: **ln 2 =
0.693 nats**. Above it, the mix gives the top meaning at least twice the probability of the runner-up. The bars are
still B's as shipped (0.634, the tuned margin). B is also read at ln 2. A margin curve (0, 0.25, 0.5, ln 2, 1, 1.5, 2;
dev-R tune, dev-S, hold, eval validation) is shown beside it and chooses nothing. Every set here has been read before,
so a candidate that passes at ln 2 is a lead for a fresh test, not a pick (`report4.py margin`).

**Added 1 Dec ~16:05, idea 5: a lighter weights folder (before its numbers).** `pack.py`. The shipped folder (5.4 GB)
is six full fp32 MuRIL saves, and each one repeats the same frozen embeddings (152M of a part's 237M parameters), the
same tokenizer and the same config. The packed folder keeps those once (embeddings fp32). Per part it keeps the 12
layers with linear weights and biases in bf16 and LayerNorms in fp32. On a GPU the runtime's autocast already rounds
those linear weights to bf16 before each matmul, so the GPU scores should be bit-identical. Pass on the A100: the
largest mixed difference between the two folders over dev-R tune + eval validation (one form per call) is exactly 0.
On a CPU the stored rounding is new; its largest difference is stated. A fake 3-part folder on the laptop gave tensors
exactly as declared (5e-5 on CPU). Switching the shipped folder is Member A's decision.

**Idea 3 result (1 Dec ~16:10, `report4.py margin`, `outputs/short_sense_pair_p3/results4_margin.md`): the margin is
not why the subsets fail.** At ln 2 the single span runs (`S1`: dev-S 93.25-93.96) and `S3` (94.20) still fall below
dev-S 94.47. On the curve, no span-only system reaches 94.47 at any margin from 0 to 2 (best: `S1/s1` 94.49 at 0,
which then has 5 eval validation wrong). `S1P1` passes for 3 of 9 pairings at ln 2 (4a: 2 of 9), so it still fails as
a recipe. B at ln 2 passes (dev-S 94.74, tune 290, hold 110, evalv 1), so the shipped 0.634 and ln 2 read the same
except on dev-S (94.97 vs 94.74). Reading: what the pair parts add is dev-S (about 1 point over the span parts alone),
and no margin buys it back. A one-model replacement has to learn it; 4b tests that.

**4-0 result (1 Dec ~16:15, `bench_read.py`, `outputs/short_sense_pair_p3/bench/results4_bench.md`): with the real
tagger, `pair` reads 98 / 97 of the 99 forms right (decode / e2e), against `l2r` 94 / 92 and the rules 91 / 90.**

| level | forms | ranker reads it | right: pair | l2r | rules | ms/reply: pair | l2r | rules |
|---|---|---|---|---|---|---|---|---|
| decode | 99 | 99 | 98 | 94 | 91 | 19.2 | 14.0 | 13.5 |
| e2e | 99 | 98 | 97 | 92 | 90 | 14.2 | 7.6 | 7.3 |

- Span verdicts over the whole split: `pair` against `l2r` gains 5 and loses 0; against the rules it gains 11 and loses
  0. The gains are `Dr.` read as doctor where the rules and `l2r` say "Drive" (`Sir Dr. <name>`, 3 replies), `Pt.` as
  patient (3), `Asst. Dr.`, `Dy. Dr.`, `Lt. Col.` and `c/o` (complaining of, after `Pt.`).
- The two misses: `Dt.` in `abbr:ta-en:050` (every setting says district; WC-65: `pair` ranks dated first by 0.17,
  under its margin) and, at e2e only, `Dt.` in `abbr:hi-en:017`, which the tagger labels `B-ID.en`, so no ranker reads it.
- The strict fact score is the same in every setting (decode 97.14 over 1,994 facts, hi-en 98.03, ta-en 96.12; e2e
  96.64): short forms are scored in the group `other`, not as facts, so that score cannot see this change.
- Cost: `pair` read 134 forms per level, ranked the rules' choice over in 3, and wrote a meaning where the rules left
  the form in 4-5 more; about 48 ms per form read on the bench's GPU, +5-7 ms per reply averaged over the split.

**4c result, first read (1 Dec ~16:20, job 230997, `$W/short_sense_pair/speed/gpu.json`): faster, but no bf16 variant
is identical to the runtime.** A100, 393 forms (dev-R tune + eval validation), one form per call, against `eager`:

| variant | ms/form mean (p50, p95) | GPU GB | top meanings changed | decisions changed | largest mixed diff | right: dev-R tune, evalv | passes |
|---|---|---|---|---|---|---|---|
| eager (the runtime) | 49.1 (49.4, 51.3) | 4.44 | - | - | - | 289, 98 | reference |
| eager_fp32 | 40.4 (40.7, 46.5) | 4.45 | 0 | 1 (`devr:ta-en:D361#5`) | 0.102 | 290, 98 | no |
| stacked | 10.2 (10.2, 11.1) | 4.47 | 1 (`devr:hi-en:C064#8`) | 1 (D361#5) | 0.081 | 290, 98 | no |
| graphs | 7.3 (6.5, 9.1) | 4.71 | 1 (C064#8) | 1 (D361#5) | 0.078 | 290, 98 | no |

Seen: the runtime's own bf16 rounding moves a mixed score by up to 0.1 nats; a different order of the same bf16 sums moves
the same two forms, and fp32 moves D361 too, so bit-identity with the bf16 runtime is out of reach for any other kernel
order. fp32 eager is faster than the bf16 autocast it replaces (autocast recasts every weight on every call). (The
"right" counts are `fast.py`'s top-or-rules read on these items, not report3's.)

**Added 1 Dec ~16:22, 4c second read (after the first read; before any fp32-engine number).** The same weights in fp32
throughout, as the reference: variants `eager_fp32` (reference), `stacked_fp32`, `graphs_fp32`, and `eager` (bf16, the
runtime as wired) read against it, A100, the same 393 forms. `stacked_fp32` / `graphs_fp32` pass when every top meaning and
every decision equal `eager_fp32`'s; the largest mixed difference is stated. Switching the runtime to fp32 changes one
decision against the shipped bf16 read (D361#5, above), so it, and wiring the engine, are Member A's decisions.

**Idea 5 result (1 Dec ~16:20, job 231107, `$W/short_sense_pair/speed/pack_check.json`): passes.** The packed folder
(`$W/short_sense_pair/weights_packed`) is 1.53 GB against 5.35 GB (embeddings 1x fp32, six encoders at 162 MB bf16 each). On
the A100 its mixed scores equal the shipped folder's on all 393 forms (largest difference 0.0, no top meaning or decision
changed); it loads in 10.9 s against 11.1 s. The CPU difference is not measured yet. Switching `$SENSE_PAIR` is Member A's
decision; `sense_pair.py` would need `pack.load` (it reads only the full folder today).

**4c result, second read (1 Dec ~16:27, job 231390, `$W/short_sense_pair/speed/gpu_fp32.json`): the fp32 engine passes,
but it is only 1.2x faster.** A100, the same 393 forms, against `eager_fp32`:

| variant | ms/form mean (p50, p95) | GPU GB | largest mixed diff | right: dev-R tune, evalv | passes |
|---|---|---|---|---|---|
| eager_fp32 | 41.0 (41.3, 47.0) | 6.40 | - | 290, 98 | reference |
| stacked_fp32 | 33.5 (33.4, 36.2) | 6.46 | 0.0 | 290, 98 | yes |
| graphs_fp32 | 34.8 (32.6, 40.0) | 6.69 | 0.0 | 290, 98 | yes |
| eager (bf16, the runtime) | 50.0 (50.4, 52.3) | 6.66 | 0.102 | 289, 98 | no (D361#5) |

Seen: in fp32 the six encoders' matmuls set the time (no TF32: the A100's fp32 rate is about 1/16 of its bf16 rate),
so stacking saves only the launches, and graph capture adds nothing over stacking. The 7x of the first read comes from
bf16, which cannot match the bf16 runtime bit for bit (first read). So the choices are: keep `eager` bf16 (50 ms, as
shipped); `eager_fp32` (41 ms, one tune decision changes, to the right meaning); `stacked_fp32` (34 ms, identical to
`eager_fp32`); or `graphs` bf16 (7 ms, one top meaning and one decision differ from the runtime by under 0.1 nats).

**4c result, CPU (1 Dec ~16:22, a cluster debug node with CUDA off, 8 threads, 60 forms, `$W/short_sense_pair/speed/cpu.json`): no gain.**
`eager` 422 ms/form (p95 582), `stacked_fp32` 549 ms (p95 801); identical scores (largest diff 0.0). On a CPU one big
batched matmul is slower than six ordinary ones; the runtime stays as it is there.

**4b result, soup (1 Dec ~16:25, `report4.py 4b`, `outputs/short_sense_pair_p3/results4_4b.md`): fails dev-S.** The
uniform soup of `ctxEMArHG_w` r1-3 reads dev-R tune 290/294, dev-S 94.11 (bar 94.47), hold 112/113, evalv 1 wrong, at its
rule's margin 1.08. Alone (no rules) it reads dev-S 94.50, at the top of its three runs alone (92.95-94.49) and below B
alone (95.20). It fails as declared.

**4b result, kd (1 Dec ~16:40, jobs 231384-6 + scores 231465, `results4_4b.md`): fails eval validation.** One span model
trained on B's distribution (KD 0.7, temperature 2):

| run | margin | dev-R tune | dev-S | dev-R hold | evalv wrong | alone: tune / dev-S / hold | bars |
|---|---|---|---|---|---|---|---|
| B | 0.634 | 290/294 | 94.97 | 110/113 | 1 | 280 / 95.20 / 109 | pass |
| kd/r1 | 0.836 | 293/294 | 95.03 | 111/113 | 3 | 281 / 95.41 / 111 | fail: evalv |
| kd/r2 | 0.281 | 289/294 | 94.83 | 112/113 | 4 | 286 / 95.22 / 110 | fail: evalv |
| kd/r3 | 1.05 | 292/294 | 94.59 | 112/113 | 2 | 286 / 95.57 / 109 | fail: evalv |

Seen: kd is the first one-model recipe to clear dev-S in every run (r1 reads it above B), and alone it reads dev-S
95.2-95.6, as high as B alone. It loses on eval validation's ta-en `Dr.` (`grid:ta-en:062` doctor said debit, r1 and r2;
`abbr:ta-en:072` doctor said drive, r1 and r3) and, in r2 (margin 0.28), two `Sr.` as serial for senior. Each run keeps
B's one miss (WC-65). The 99 eval forms carry the difference; it fails as declared. `kdX` (the transfer set) is next.

**4b result, kdX (1 Dec ~18:10, teacher 231490, smoke 231491, runs 231492-4 (~15 min each), scores 231526,
`results4_4b.md`): fails dev-S and eval validation.** kd plus the 13,914 transfer rows (Gemma 4 31B replies, LOGBOOK
16:45), which train on B's distribution alone; 36,272 train rows:

| run | margin | dev-R tune | dev-S | dev-R hold | evalv wrong | alone: tune / dev-S / hold | bars |
|---|---|---|---|---|---|---|---|
| B | 0.634 | 290/294 | 94.97 | 110/113 | 1 | 280 / 95.20 / 109 | pass |
| kdX/r1 | 0.773 | 290/294 | 94.37 | 112/113 | 4 | 279 / 95.15 / 110 | fail: devs, evalv |
| kdX/r2 | 0.662 | 291/294 | 93.71 | 112/113 | 2 | 284 / 94.40 / 110 | fail: devs, evalv |
| kdX/r3 | 0.767 | 289/294 | 93.94 | 113/113 | 2 | 282 / 95.62 / 111 | fail: devs, evalv |

Seen: the transfer set did not help; with the rules first, dev-S is lower than kd's in every run (93.7-94.4 vs 94.6-95.0),
alone it is about the same (94.4-95.6). Eval validation misses are the same ta-en `Dr.` forms as kd's (`grid:ta-en:062`
doctor said debit, r1 and r2; `abbr:ta-en:072` doctor said drive, r1 and r3; r1 also `balance:ta-en:0097` doctor said
drive) plus WC-65 in every run. **No 4b recipe passes; B stays the default.** Every one-model recipe tried (soup, kd, kdX)
and every subset of B (4a) loses on dev-S or on eval validation's ta-en `Dr.`.

## Phase 5: one MuRIL, five LoRA adapters on its top layers; mean, linear decider, vote (declared 1 Dec ~18:45, before any run)

Member A (1 Dec): "try one base BERT with 5 LoRA adapters for the final few layers to mimic the current ensemble. Also
compare linear decider layer and voting".

**System `L5`.** One frozen MuRIL base cased (the base the six were fine-tuned from), five LoRA adapters on its top 4 layers
(layers 8-11 of 12; in each: query, key, value, the attention output, intermediate and output dense layers), rank 16,
alpha 32, dropout 0.1, each adapter with its own head. Layers 0-7 are untouched MuRIL, shared by every adapter: the span
adapters can share one pass of layers 0-7 per form, the pair adapters one per candidate input. Five adapters, mimicking
B's 3 + 3:
- A1-A3: the span recipe (`ctxEMArHG`: form masked, `proto` head, EMA 0.999, H + G with the 31B teacher's labels), runs 1-3;
- A4-A5: the pair recipe (`pairM`: form quoted, `cls` head, H with its written labels), runs 1-2.

Everything else is each recipe's (3 epochs, batch 16, 10% warmup then linear decay, best step by val macro, seed 4 via
`rng_for(..., f"run{k}")`), except the learning rate (adapters and heads alike), set by a pilot.

**Pilot (val only).** Run 1 of each recipe at lr 1e-4, 2e-4, 5e-4; per recipe, the lr whose best val macro (the run's own
val; for the span recipe, the contraction val rows only, ids not `gen:`, as phase 3's choice rule) is highest is used for
the other runs, and that pilot run is the recipe's run 1. No dev-R, dev-S or eval number is read before the five are fixed.

**Deciders** (read from stored scores, no new model pass; under `first_rf`, each with its threshold set on dev-R tune by B's
rule: the smallest at which the count right is not below the rules'):
- `mean`: the five adapters' mean log-probability over the form's meanings (B's mix).
- `linear`: score(meaning) = sum over adapters of w_k x log-probability_k(meaning), w_k >= 0, one weight per adapter and
  no per-meaning term (a per-meaning bias is a prior: ruled out, LOGBOOK 1 Dec 14:15). The 5 weights are fit by
  cross-entropy on the contraction val rows (the forms every adapter was validated on). Those rows also picked each
  adapter's step, so the fit is slightly optimistic.
- `vote`: each adapter's top meaning is one vote; most votes wins, a tie goes to the higher mean log-probability; its
  confidence is the winner's votes minus the runner-up's (plus the mean's tie-break, under 0.01).

**Bars:** B's (dev-S >= 94.47, dev-R hold >= 110, eval validation wrong <= 1, dev-R tune >= 289). dev-S, hold and eval
validation were read before: this compares with B, it is not held out. If several deciders pass, the order is `mean`,
`vote`, `linear` (fewest fitted numbers first). One set of five is trained (no spread over sets is measured).
Reported beside, not chosen from: each adapter alone, the three span adapters alone (`mean`), B.
**Cost:** the base's 237M parameters once plus five adapters of about 0.9M each, against B's six full encoders; time per
form is measured only if a decider passes (shared layers 0-7 in `fast.py`).

### Phase 5 result (1 Dec ~19:20): no decider passes; B stays the default

Pilot (`pilot5.json`; val macro on the contraction val rows): span 91.4 / 94.2 / **95.8**, pair 81.5 / 88.3 / **91.6** at lr
1e-4 / 2e-4 / 5e-4, so 5e-4 for both (B's own parts on the same rows: span 93.8 / 93.3 / 94.4, pair 95.0 / 97.2 / 96.8). Both
recipes still rose with lr at the grid's top. Each adapter trains in 4-7 min (0.88M parameters). The adapters reload exactly
(chooser parity on the smoke parts: max difference 0.0). `results5_l5.md`, `l55.json`:

| run | margin | dev-R tune | dev-S | dev-R hold | evalv wrong | alone: tune / dev-S / hold | bars |
|---|---|---|---|---|---|---|---|
| B | 0.634 | 290/294 | 94.97 | 110/113 | 1 | 280 / 95.20 / 109 | pass |
| L5/mean | 2.45 | 289/294 | 92.85 | 111/113 | 4 | 276 / 95.20 / 108 | fail: dev-S, evalv |
| L5/vote | 3 | 289/294 | 93.12 | 108/113 | 4 | 276 / 94.29 / 109 | fail: dev-S, hold, evalv |
| L5/linear | 2.95 | 290/294 | 93.50 | 112/113 | 4 | 276 / 94.97 / 109 | fail: dev-S, evalv |
| x/span3 (mean) | 2.37 | 289/294 | 93.74 | 113/113 | 4 | 279 / 94.17 / 110 | fail: dev-S, evalv |
| x/A1-A3 (span, each) | 2.9-3.5 | 289-290 | 91.95-92.68 | 111-113 | 4-5 | 275-279 / 93.2-94.1 / 107-109 | fail |
| x/A4-A5 (pair, each) | 5.9-6.0 | 289 | 78.6-80.3 | 107 | 7 | 214-220 / 82.3-85.1 / 82-85 | fail |

linear weights (A1..A5): 0.667, 0.230, 0.000, 0.392, 0.006 (val cross-entropy 0.045 against the mean's 0.051).

What it shows:
- Alone (no rules), the L5 mean matches B on dev-S (95.20 both) and is 4 below on dev-R tune (276 vs 280). Under `first_rf`
  the margin that keeps tune at the rules' count is 2.45 against B's 0.634: the L5 mix is confidently wrong on a few tune
  forms the rules read right, so it may override the rules only when very sure, and it then fixes fewer rule misses on dev-S
  (92.85 vs 94.97) and eval validation (4 wrong vs 1).
- The span adapters are near B's span parts (val above them, dev-S alone 93.2-94.1); the pair adapters are far below B's
  pair parts (dev-S alone 82-85 vs 88.8-89.5). The top 4 layers do not learn the pair comparison in 1,831 steps.
- `linear` puts no weight on A3 and almost none on A5; it is the best of the three on dev-S and hold but still fails.
- Three runs first failed at 18:46 with `Disk quota exceeded` (the cluster login is over its SSD-pool quota, 11.01 of 11 TB);
  they were rerun unchanged after the run, log and smoke folders were set to write to the disk pool (`lfs setstripe -p disk`).

## Phase 5b: LoRA on all 12 layers, 3 + 3 adapters (declared 1 Dec ~19:30, before any run)

Member A (1 Dec): "having 1 encoder base with multiple LoRAs, or even one on top would be so much more efficient. just try
to match or come close to B's performance. But make sure you don't distill or anything it should be trained on data".

Phase 5 failed mostly on its pair adapters (top 4 layers: dev-S alone 79-80 against B's pair parts' 89), both recipes still
rose at the top of the lr grid, and the pair runs' best step was their last. So:

**System `L6`.** The same frozen MuRIL with six LoRA adapters on **all 12 layers** (the same modules, rank 16, alpha 32,
dropout 0.1; about 2.65M parameters each), one per part of B: A1-A3 the span recipe runs 1-3, A4-A6 the pair recipe runs
1-3. Each trains on its recipe's data and labels (no teacher, no distillation). Layers are no longer shared between
adapters, so each adapter is one full pass, as each of B's parts is; the saving is memory and disk (one encoder and six
small adapters against six encoders).

**Pilot (val only).** Run 1 of each recipe at lr 2e-4 / 5e-4 / 1e-3 x 3 / 6 epochs (warmup and decay scale with the
length). Per recipe, the setting with the best val macro on the contraction val rows wins (a tie goes to fewer epochs, then
the lower lr); that pilot run is the recipe's run 1. No dev-R, dev-S or eval number is read before the six are fixed.
For time (Member A: "parallelise training as much as possible"), runs 2-3 are trained at every setting alongside the pilot
(36 runs, six to a GPU by `multi.sh`); only the chosen setting's runs are read.

**Deciders, bars, order:** as phase 5 (`mean`, `vote`, `linear` with six weights fit on the contraction val rows; B's bars;
if several pass, `mean`, `vote`, `linear`). Reported beside, not chosen from: each adapter alone, the span three, the pair
three, and A1 + A4 (one of each). If a decider passes, its time per form and its folder size are measured against B's.

### Phase 5b result (1 Dec ~20:45): no decider passes; `mean` misses only eval validation; B stays the default

All 36 runs trained in six packs (233171-233176, one A100 each, 19:29-20:30; span 22 min, pair 30 min under six-way sharing,
2-8 GB each), every run exit 0; eval validation scored by 233177 (debug). Pilot (`pilot5b.json`, run 1, val macro on the
contraction rows):

| setting | 2e-4 e3 | 5e-4 e3 | 1e-3 e3 | 2e-4 e6 | 5e-4 e6 | 1e-3 e6 |
|---|---|---|---|---|---|---|
| span | 94.49 | **95.62** | 94.49 | 94.12 | 94.81 | 92.17 |
| pair | 95.62 | 97.77 | 95.98 | **98.12** | 97.59 | 76.53 (diverged) |

So span 5e-4 / 3 epochs and pair 2e-4 / 6 epochs (B's parts on the same rows: span 93.3-94.4, pair 95.0-97.2). Every chosen
run's best step was before its last. `results5b_l6.md`, `l65b.json`:

| run | margin | dev-R tune | dev-S | dev-R hold | evalv wrong | alone: tune / dev-S / hold | bars |
|---|---|---|---|---|---|---|---|
| B | 0.634 | 290/294 | 94.97 | 110/113 | 1 | 280 / 95.20 / 109 | pass |
| L6/mean | 1.65 | 290/294 | 95.07 | 111/113 | 6 | 276 / 95.63 / 107 | fail: evalv |
| L6/vote | 3.95 | 291/294 | 93.61 | 111/113 | 2 | 278 / 95.40 / 106 | fail: dev-S, evalv |
| L6/linear | 2.76 | 291/294 | 95.04 | 111/113 | 5 | 276 / 96.13 / 106 | fail: evalv |
| x/span3 (mean) | 2.47 | 291/294 | 93.79 | 113/113 | 4 | 284 / 94.74 / 111 | fail: dev-S, evalv |
| x/pair3 (mean) | 4.34 | 290/294 | 88.08 | 105/113 | 4 | 253 / 91.50 / 99 | fail: dev-S, hold, evalv |
| x/A1+A4 (mean) | 2.13 | 289/294 | 94.36 | 109/113 | 5 | 273 / 95.15 / 106 | fail: dev-S, hold, evalv |
| x/A1, A2, A3 (span, each) | 1.78-2.71 | 289-290 | 93.47-94.20 | 111-113 | 0 / 1 / 4 | 281-286 / 94.3-95.8 / 108-113 | fail: dev-S (+ evalv A3) |
| x/A4, A5, A6 (pair, each) | 4.39-5.18 | 289-290 | 84.09-89.18 | 105-106 | 4-6 | 242-263 / 89.3-92.0 / 93-100 | fail |

linear weights (A1..A6): 0.249, 0.068, 0.618, 0.405, 0, 0.081 (val cross-entropy 0.031 against the mean's 0.041).

What it shows:
- `mean` passes three of B's four bars (dev-S 95.07 vs 94.97, hold 111 vs 110, tune 290) and fails eval validation: 6
  wrong of 99 against B's 1. Five of its six misses are doctor read as `drive` (3, all ta-en), `dear` or `debit`;
  the sixth is B's own miss (`Dt` dated -> district). The span three alone make the three `drive` misses too.
- Part for part, the adapters match or beat B's parts (each of B's six read the same way, `resultsref_bparts.md`): span
  dev-S 93.47-94.20 under `first_rf` (B's 93.42-93.81), alone 94.3-95.8 (B's 92.95-94.49); pair `first_rf` 84.1-89.2 (B's
  80.7-87.5), alone 89.3-92.0 (B's 88.8-89.5). So all 12 layers fixed phase 5's weak pair adapters. The loss is in the mix:
  B's span parts make 1 eval validation miss each, A1-A3 make 0 / 1 / 4, and the six together make 6.
- Correction: this phase's declaration (and the phase 5 LOGBOOK entry) gave phase 5's pair adapters as "dev-S alone 79-80
  against B's pair parts' 89"; 78.6-80.3 is their `first_rf` reading (B's pair parts: 80.7-87.5). Alone they read 82.3-85.1
  (B's: 88.8-89.5). Phase 5's result section compares alone with alone and stands.
- Single span adapters are near B (A2: tune 290, dev-S 94.20, hold 113, evalv 1, one pass and 2.65M trained parameters)
  but vary by seed (dev-S 93.47-94.20, evalv 0-4 wrong); a row reported beside, not a pick.
- Size, not measured as a decider did not pass: an adapter is 10.6 MB (fp32) + a 156 KB head, so L6 would be MuRIL once
  (~0.95 GB) + 6 x ~11 MB against B's 5.7 GB. Its time per form is B's (each adapter covers all 12 layers: six passes).

### Phase 5b, second set (declared 1 Dec ~20:55, before any run): the spread of L6

The adapters match B's parts one by one and the mix misses 5 more eval validation forms, so is 6 wrong this set's luck?
Runs 4-6 of each recipe at the pilot's settings (span 5e-4 / 3 epochs, pair 2e-4 / 6 epochs; new seeds by `--run`), one
`multi.sh` pack, then the same deciders (`linear` refit on this set's val rows) read on the same bars
(`report5 read --phase 5b2`). Not a pick: neither set is chosen over the other. L6/mean is put to Member A as a smaller
folder only if it passes every bar in both sets; otherwise B stays and the two sets are the spread.

**Result (1 Dec ~21:20): fails again, closer; B stays.** Pack 233602 (20:39-21:14, all six exit 0), scores 233603.
`results5b2_l6.md`, `l65b2.json`:

| decider | set | margin | dev-R tune | dev-S | dev-R hold | evalv wrong | bars |
|---|---|---|---|---|---|---|---|
| B | | 0.634 | 290 | 94.97 | 110 | 1 | pass |
| L6/mean | 1 / 2 | 1.65 / 1.34 | 290 / 291 | 95.07 / 94.36 | 111 / 111 | 6 / 2 | evalv / dev-S, evalv |
| L6/vote | 1 / 2 | 3.95 / 4 | 291 / 291 | 93.61 / 93.15 | 111 / 111 | 2 / 1 | dev-S, evalv / dev-S |
| L6/linear | 1 / 2 | 2.76 / 2.43 | 291 / 292 | 95.04 / 94.52 | 111 / 111 | 5 / 2 | evalv / evalv |

Set 2's linear weights: 0.226, 0.664, 0.143, 0.115, 0.325, 0.226. Its mean misses B's own form (`Dt` dated -> district) and
one ta-en doctor -> drive (set 1 had three). Every L6 reading is at or above B on dev-R tune and hold; dev-S runs 93.2-95.1
around B's 94.97; eval validation runs 1-6 wrong against B's 1. Over two sets L6 lands near B but not reliably at it: no
decider passes in either set, so nothing is proposed. B's own spread over sets is not measured (one set of B was trained).
Single adapters again vary by seed: span runs 4-6 dev-S 93.89-94.24, evalv 1-3; pair runs 4-6 evalv 4-10.

### Wiring L6 (Member A, 1 Dec ~21:40: "LoRA default, B opt-in"; which adapters: "whichever ... generalises well")

**The choice, written before the one new read.** `mean`, not `linear` or `vote`: it fits no number, and `linear`'s
weights did not carry from set 1 to set 2 (A3 0.618 -> 0.143, A2 0.068 -> 0.664), so they fit each set's noise. Not set 1
or set 2 by their numbers: the two are one procedure with different seeds, and their gaps point opposite ways (dev-S
95.07 vs 94.36, evalv 6 vs 2 wrong), which is seed noise; choosing the better-reading one would choose on dev and eval.
Averaging more seeds is what cuts that noise, so the wired system is **all twelve adapters (both sets), `mean`**, read
once on the bars (`report5 read --phase 5b12`) and reported. It is wired unless that read is below both sets' `mean` on
dev-S and eval validation; then set 1's `mean` (the declared system) is wired. On the GPU the twelve share one batched
call on the shared base; on a CPU they cost about twice B's passes.

**The read (1 Dec ~22:20, `results5b12_l6.md`, `l65b12.json`).** Twelve adapters, `mean`, margin 1.36 (set on dev-R tune
by B's rule): dev-R tune 290/294, dev-S 95.27, dev-R hold 111/113, eval validation 2 wrong (dated read as district, B's
own miss; one ta-en doctor read as drive). It reads above both sets' `mean` on dev-S (95.07, 94.36) and level with set 2
on eval validation (set 1: 6), so by the rule above **the twelve-adapter `mean` is wired** (name `L12`). Against B
(290 / 94.97 / 110 / 1) it is level on tune, +0.30 on dev-S, +1 on hold and one more eval validation miss; it fails B's
evalv bar by that one form. `linear` (weights 0 on six of the twelve) and `vote` read 289 / 95.18 / 111 / 2 and
289 / 94.30 / 111 / 1; reported, not chosen.

**Wired (1 Dec ~22:40), on main's refactored pipeline (merge `53cc2d30`).** `RIME_SENSE=lora` is the default and loads
`$SENSE_LORA` (the cluster `$W/short_sense_pair/weights_lora`, 1.1 GB: `base/` = the `muril-base-cased` the adapters were
trained on, byte-identical; `span_r1`-`span_r6` and `pair_r1`-`pair_r6` copied from `p5b_span_5e-4_e3_r{k}/best_proto` and
`p5b_pair_2e-4_e6_r{k}/best_cls`; `manifest.json` with `base`, margin 1.3610479213918252 and each part's source run).
`RIME_SENSE=pair` is B (`$SENSE_PAIR`, unchanged). `sense_pair.py` reads either folder: a manifest with `base` builds one
MuRIL, loads the twelve adapters on it (peft, named `a0`-`a11`), and each part switches to its adapter before it encodes;
views, heads, mix and `first_rf` are B's code. The parts run one after another, one adapter at a time; batching the
adapters into one call is the faster-engine question (phase 4c), not done. `tests/test_sense_pair.py` checks that a part
on the shared base scores as its adapter alone on a fresh base.

**Check for L12 (declared 1 Dec ~22:45, before job 235438's output is read).** The run and comparison of B's (~14:25):
`chooser.py runtime` on `weights_lora`, then `wire_check.py --system l12`. B's read showed that one reply per call moves a
mixed log-probability by up to about 0.07 under bf16, so the 0.05 bound is not reused on the whole-reply read. Pass: in the
study's batches each of the twelve parts gives its run's stored eval validation scores within 0.01, with no top meaning
changed (the port). Reported, not a bar: one reply per call, the forms whose top meaning or `first_rf` answer differs from
the study (each traced to its margin), the largest difference, the right counts (study: dev-R tune 290, eval validation
97 of 99), load time, GPU memory and ms per form against B's (51 ms, 2.7 GB). A port failure sends the default back to
`pair` until it is fixed.

**Read of 235438 (1 Dec ~22:55): pass, and slow.** Every part in the study's batches gives its stored eval validation
scores exactly (largest difference 0.0); one reply per call no top meaning or answer differs (largest difference 0.053
dev-R tune, 0.045 eval validation), right 290 and 97 as the study. But 320 ms per form against B's 51: the peft engine runs
twelve MuRIL forwards per reply one after another (B six), each through 72 peft LoRA wrappers and an adapter switch, and
with one form per call the GPU mostly waits on kernel launches (about 27 ms a forward against B's 8.5; totals measured, the
split not profiled).

**Stacked engine (1 Dec ~23:00; replaces the part-by-part engine of "Wired").** `sense_pair.py` loads the base once and
replaces each of its 72 LoRA'd linears by one that holds all twelve adapters' A and B stacked (`_lora_linear`; the
adapters' safetensors are read directly, no peft at run time). The six span parts read the same tokens, as do the six pair
parts, so each group is one forward: the rows repeated once per part, the base matmul once, each part's block of rows its
own update by two batched matmuls, with peft's casts and order. Two forwards per reply. A part alone (`_Part.scores`) is
the same code with a stack of one. Job 235719 (`runtime`, the check above): 35.6 ms per form (p50 34.5, p95 35.6),
GPU peak 3.11 GB, load 11.5 s; each part alone in the study's batches gives its stored scores exactly (the port bar:
pass); one reply per call no top meaning or answer differs (largest difference 0.026 dev-R tune, 0.019 eval validation),
right 290 and 97. New and not a bar (`<runtime>.groups.jsonl`, `wire_check.py`): the grouped forward in the study's
batches of 16 moves span parts' scores by up to 0.045 with no top change, pair parts' by up to 0.54 with the top meaning
of 0-2 of the 99 forms changed per part (6 part-forms in all); no mixed answer changes.

**Check of the grouped forward (declared 1 Dec ~23:20, before job 235743's output is read; `chooser.py stack`).** The math:
on the CPU in fp32 (no bf16), on the first 32 eval validation forms in batches of 16, the grouped forward gives each part
alone's scores within 1e-3 with no top meaning changed. If it does not, the grouped forward has a bug and `read` goes back
to the parts one after another (each a stack of one, which gives the stored scores exactly) until it is fixed. The rounding
(reported, not a bar): per part, the largest shift and the forms whose top meaning moves, for the grouped forward (batches of
16; one form per call) and for the part alone one form per call (the shape the runtime reads at), all against the part alone
in the study's batches.

**Read of 235743 (1 Dec ~23:26): the math passes, the engine stays.** CPU fp32, 32 forms: the grouped forward gives every
part alone's scores with largest difference 0.0 (to five places), no top change. Under bf16 the shifts are the batch shape's,
not the grouping's: a part alone read one form per call already moves span parts by up to 0.092 and pair parts by up to
0.544, with 9 part-forms' top meaning changed; the grouped forward moves them by up to 0.045 / 0.535 in batches of 16
(6 part-forms) and 0.073 / 0.330 one form per call, as `read` runs (2 part-forms). `stack_check_l12.json`.

## Files

`data.py` (contraction set), `evalsets.py` (dev-S and dev-R forms), `encode.py` (MuRIL vectors, zero-shot scores, probe
features), `probe.py`, `finetune.py` (every MuRIL architecture, `--arch pair|gloss|span`), `report.py` (phase 1),
`job.sh` (cluster: fine-tune, then encode; `GEMMA=1|only` adds or swaps in the Gemma set), `gen.py` + `gen.sh` (phase 2
Gemma data: requests and replies on the cluster, `build` on the laptop), `report2.py` (phase 2 arms and bars), `sweep3.sh`
(phase 3: every config x runs 1-3; `p2` = phase 2's arms, `llm` = the fine-tuned E4B; `TAG=_w EXTRA=SAVE=1` = the same
runs again into `p3_<config>_w_r<k>` with their weights), `report3.py` (phase 3: `sweep` ranks every candidate and mix by
the choice rule, `final` reads dev-S and dev-R hold once, `repro` reads the `_w` reruns' mix the same way, as a check, `explore` an exploratory read, `evalv` the eval validation
read),
`chooser.py` + `chooser.sh` (the pick loaded from its saved weights: parity with the scores its runs wrote on dev-R tune,
latency; `STAGE=score` = the parts' and the shipped `l2r` reader's scores on the eval validation forms; `STAGE=runtime` =
the wired `frontend/planner/sense_pair.py` on dev-R tune and the eval validation forms, then the planner's tests;
`STAGE=soup` = span runs' weights averaged, phase 4b; `STAGE=teacher` = B's mix on the train and transfer rows, phase 4b;
debug queue), `report4.py` (phase 4: `subsets` = 4a), `report5.py` (phases 5 and 5b: the LoRA pilot pick, the deciders, the read; `--phase 5b`), `multi.sh` (several `job.sh` runs on one GPU, one per line of `SPECS`), `bench_read.py` (phase 4-0: the bench's three folders read),
`wire_check.py` (the runtime's dump against the study's stored scores, laptop), `errors.py` (a candidate's dev-R tune misses), `llm_choose.py`
(zero-shot E4B chooser), `llm_ft.py` + `llm.sh` (E4B chooser, LoRA; `FT=1`), `llm_vllm.py` (Gemma 4 31B through vLLM:
the `llm31B` reference and the teacher's scores on the train rows; `llm.sh VLLM=1`), `relabel.py` (the teacher's top
meaning as each train row's label: `contraction_t.jsonl`, `gemma_t.jsonl`, read with `GEMMA=T`), `ngram.py`
(feature-based logistic regression, laptop CPU). Outputs (ignored): `outputs/short_sense_pair/` (the cluster
encode dir's files at its top, the fine-tune run dir as `ft/`, the Gemma set in `gen/`), `outputs/short_sense_pair_p2/`
(phase 2 runs `<arm>_r<k>`), `outputs/short_sense_pair_p3/` (phase 3 runs `p3_<config>_r<k>`, `results3_*.md`).

```
CLUSTER_RIME=$W/rime_ssp shared/jobs/sync.sh                      # code to its own folder on the cluster
submit -q debug -l walltime=00:20:00 -v SMOKE=1 frontend/experiments/short_sense_pair/job.sh   # from $W/rime_ssp
submit frontend/experiments/short_sense_pair/job.sh                 # fine-tune + encode
submit -v MODE=finetune,SAVE=1,OUT=$W/short_sense_pair/runs/pair_ft_save frontend/experiments/short_sense_pair/job.sh   # weights
submit frontend/experiments/short_sense_pair/gen.sh                 # phase 2: Gemma replies -> $W/short_sense_pair/gen/gen_raw.jsonl
python -m frontend.experiments.short_sense_pair.gen build --out outputs/short_sense_pair/gen   # local -> gemma.jsonl
submit -v MODE=finetune,SAVE=1,RUN=1,DATA="$W/short_sense_pair/data/contraction.jsonl $W/short_sense_pair/data/gemma.jsonl",OUT=... job.sh
python -m frontend.experiments.short_sense_pair.probe              # local, after copying enc_* back
python -m frontend.experiments.short_sense_pair.report             # tables; --hold SYSTEM at the very end
bash frontend/experiments/short_sense_pair/sweep3.sh [p2|llm] [CONFIG...]   # cluster login node, from $W/rime_ssp
submit -v VLLM=1,SPLITS=train,GEMMA=1,OUT=$W/short_sense_pair/teacher31B frontend/experiments/short_sense_pair/llm.sh   # teacher
python -m frontend.experiments.short_sense_pair.relabel --teacher $W/short_sense_pair/teacher31B/scores_llm_train.jsonl \
    --data $W/short_sense_pair/data/contraction.jsonl $W/short_sense_pair/data/gemma.jsonl   # -> *_t.jsonl (in a job or locally)
TAG=_w EXTRA=SAVE=1 RUNS="1 2 3" bash frontend/experiments/short_sense_pair/sweep3.sh ctxEMArHG pairM   # the pick, weights kept
TAG=_w EXTRA=SAVE=1 bash frontend/experiments/short_sense_pair/sweep3.sh llm llmftTHG
python -m frontend.experiments.short_sense_pair.ngram --data <contraction.jsonl> [<gemma.jsonl>] --out outputs/short_sense_pair_p3/p3_ngram_r1
python -m frontend.experiments.short_sense_pair.report3 sweep ["a/h+b/h" ...]   # local, after pulling the p3_* run dirs
python -m frontend.experiments.short_sense_pair.errors CANDIDATE   # its dev-R tune misses
python -m frontend.experiments.short_sense_pair.report3 final PICK [REPORTED...]  # once: dev-S + dev-R hold
python -m frontend.experiments.short_sense_pair.report3 repro "ctxEMArHG_w/proto+pairM_w/cls+llmftTHG_w/llm" [NAME...]  # the check
python -m frontend.experiments.short_sense_pair.report3 explore NAME [NAME...]  # exploratory read, no choice (MuRIL-only, ~11:05)
submit -v PARTS=p3_ctxEMArHG_w_r1:proto+...+p3_llmftTHG_w_r3:llm,OUT=$W/short_sense_pair/chooser/parity.json \
    frontend/experiments/short_sense_pair/chooser.sh   # saved weights vs written scores (dev-R tune), latency
submit -v STAGE=score,SET=evalv,PARTS=p3_ctxEMArHG_w_r1:proto+...+p3_llmftTHG_w_r3:llm,OUT=$W/short_sense_pair/chooser/evalv \
    frontend/experiments/short_sense_pair/chooser.sh   # eval validation scores (+ l2r_ref); pull into outputs/short_sense_pair_p3/
python -m frontend.experiments.short_sense_pair.report3 evalv "ctxEMArHG_w/proto+pairM_w/cls~prior" [NAME...]  # vs the shipped default
python -m frontend.experiments.short_sense_pair.report2 choose|devs|hold   # phase 2 arms, in that order
python -m frontend.experiments.short_sense_pair.report4 subsets    # phase 4a (stored scores, laptop)
python -m frontend.experiments.short_sense_pair.bench_read         # phase 4-0, after pulling bench/{pair,l2r,rules}
submit -v STAGE=soup,PARTS=p3_ctxEMArHG_w_r1:proto+p3_ctxEMArHG_w_r2:proto+p3_ctxEMArHG_w_r3:proto,OUT=$W/short_sense_pair/runs/p4_soup \
    frontend/experiments/short_sense_pair/chooser.sh   # phase 4b soup; then STAGE=score,SET=devr+devs+evalv,PARTS=p4_soup:proto
submit -v STAGE=teacher,PARTS=<B's six>,OUT=$W/short_sense_pair/teacherB/scores_train.jsonl[,XFER=...gemma_x.jsonl] chooser.sh
submit -v FIRST=30,OUT=$W/short_sense_pair/gen_x frontend/experiments/short_sense_pair/gen.sh   # the transfer set's replies
python -m frontend.experiments.short_sense_pair.gen build --out outputs/short_sense_pair/gen_x --seen outputs/short_sense_pair/gen/gen_raw.jsonl
PREFIX=p4 EXTRA=SAVE=1 bash frontend/experiments/short_sense_pair/sweep3.sh kd; WALL=00:45:00 ... sweep3.sh kdX
submit -v SPECS=$W/short_sense_pair/specs5b/lr2e-4_e3.txt frontend/experiments/short_sense_pair/multi.sh   # six runs, one GPU
python -m frontend.experiments.short_sense_pair.report5 pilot|read [--phase 5b]   # phases 5 / 5b, after pulling the run dirs
```
