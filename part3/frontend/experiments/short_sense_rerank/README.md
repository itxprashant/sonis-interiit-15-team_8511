# short_sense_rerank: who picks the meaning of a short form with several meanings

**Question.** For a word the tagger tagged SHORT or TITLE whose spelling has several meanings (Dr, St, Dt, min, Cr, Sec, Pt, Col,
Sr), which picks the meaning best: the span renderer's cue rules (`rules/lib/readers.star` `short_sense_reader`), MuRIL scoring
each expansion in the sentence with no training (fill in the middle), the two combined, or the trained P2 sense resolver of 22 Nov?
Member A, 30 Nov: "first benchmark all these and only then take a decision".

**Inputs.**
- dev-S v2 `eval/data/senses_probe/rows.jsonl`, gold rows of the families F_dr F_st F_dt F_cr F_sec F_pt F_col F_sr F_min
  (1,928 rows; contested rows scored apart). dev-S was read once at the P2 gate (22 Nov), so these numbers compare the options;
  they are not a clean held-out claim. Nothing is tuned on it: the rules were written on 30 Nov without reading it, MuRIL is not
  trained, and every threshold is reported as a curve, not picked here.
- MuRIL `google/muril-base-cased` (the masked LM the frontend already loads for its transliteration rerank), CPU.
- P2: its per-family accuracy on the same gold rows, from its stored gate report (`frontend/experiments/sense_p2/results/gate_devs_v2.md`
  on `b88b2bc`). Its per-row predictions are on the cluster, not reachable from this machine.

**Systems.**
- `rules`: the span renderer with the target word labelled `B-SHORT.en` (the tagger's best case) and every other word plain; the
  sense is read off the rendered word. A form said as written is an abstention (counted wrong in accuracy).
- `mlm_*`: every sense of the family (dev-S's inventory, with number variants: second / seconds) put in place of the form; score =
  MuRIL log-probability of the candidate's subwords with the candidate masked (the xlit rerank's PLL). Variants: `sum`, `mean`
  (per subword), `l2r` (each subword scored with itself and the subwords after it masked, the fix for PLL's bias to long words),
  `l2r_mean`.
- `hyb_mlm(tau)`: the MLM pick when its margin (top-1 minus top-2 score) is at least tau, else the rules (Member A's choice of
  authority, 30 Nov). `hyb_rules`: the rules when they commit, else the MLM pick.
- `p2`: reference row.

**Measures.** Accuracy per family and macro over the 9 families; the same on rows whose gold sense is in the rules' inventory
(the rules have no dear, station, patient, colony, serial); coverage and precision of what each system commits to; ms per span.

**Criterion (declared before the run).** The recommendation is the system with the highest macro accuracy over the 9 families,
unless it is more than 3 points below another system on the rules' own inventory, or more than 50 ms per span on CPU. The
decision is Member A's.

**Run.** `python -m frontend.experiments.short_sense_rerank.bench --out outputs/short_sense_rerank/` (needs torch + transformers).

## Results (30 Nov, CPU, `outputs/short_sense_rerank/results.md`)

Accuracy (%) on dev-S gold, 1,928 rows; a form said as written counts wrong; macro = mean of the 9 families.

| system | dr | st | dt | cr | sec | pt | col | sr | min | macro | macro, rules' senses | MLM decides |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules (target forced to SHORT) | 70.5 | 70.6 | 100.0 | 87.1 | 74.2 | 61.2 | 70.9 | 52.8 | 73.4 | 73.4 | 89.2 | |
| majority sense (reference) | | | | | | | | | | 43.5 | 54.7 | |
| mlm_pll_sum | 76.8 | 87.8 | 97.7 | 78.2 | 82.3 | 78.6 | 81.6 | 96.2 | 92.2 | 85.7 | 86.2 | 100% |
| mlm_l2r_sum | 67.6 | 87.8 | 95.4 | 91.2 | 82.3 | 78.6 | 81.6 | 96.2 | 96.9 | 86.4 | 86.6 | 100% |
| hyb_rules[l2r_sum] | 70.5 | 70.6 | 100.0 | 99.4 | 81.9 | 78.1 | 70.9 | 52.8 | 92.2 | 79.6 | 94.5 | |
| **hyb_mlm[l2r_sum, tau 2]** | | | | | | | | | | **89.4** | 93.9 | 72.6% (precision 94.8) |
| P2 resolver (stored gate report, 22 Nov) | 97.6 | 80.1 | 100 | 97.6 | 97.1 | 88.8 | 97.9 | 98.1 | 97.7 | 95.0 | | |

- `hyb_mlm[l2r_sum]` over tau 0 / 0.5 / 1 / 1.5 / **2** / 3 / 4 / 6 / 8: 86.4 / 88.2 / 88.6 / 89.1 / **89.4** / 88.3 / 86.9 / 83.5 / 79.7.
- Averaging per subword (`mean`) is worse than the sum in every variant (pll 77.0, l2r 80.5, all 82.6).
- Paired bootstrap against `rules` (1,000 draws within family, seed 4): hyb_mlm[l2r_sum, 2] +15.9 [+14.1, +17.8];
  mlm_l2r_sum +13.0 [+10.7, +15.3]; hyb_rules[l2r_sum] +6.2 [+5.1, +7.3].
- Contested rows (148): rules 34.5, mlm_l2r_sum 60.8.
- CPU ms per span: rules 8.7, MLM 460 to 521 (every meaning of the family scored, one forward pass per subword).

**Against the declared criterion.** Highest macro of the systems run here: hyb_mlm[l2r_sum, 2], 0.6 below the best on the rules' own
inventory (hyb_rules 94.5), so the 3-point clause holds. Every MLM system fails the 50 ms CPU clause (about 0.5 s per form). P2 is
higher (95.0) but it was removed on 29 Nov, needs its own checkpoint and was trained on Qwen/Gemma text close to dev-S's writers.
Member A, 30 Nov: integrate hyb_mlm[l2r_sum, 2] (`frontend/planner/sense_mlm.py`, `RIME_SENSE`, on by default).

**dev-R check before the merge (1 Dec; decode level, v7 gold overlay, no transliteration, `RIME_SENSE` on vs off).** MuRIL first
changed 102 of 1,312 replies (tune 75, hold 27; MuRIL committed on 241 of 414 tagged forms). Read on tune against the gold
readings: 1 better (`St. Jude Hospital` -> Saint), about 65 worse, the rest capitals only. `Dr. <name>` -> "Dear" 44 (gold
Doctor where it says), `Dt. letter` / `Dt. order` -> "District" 15 (gold dated), ledger `Dr` -> "Doctor" 3 (gold debit),
`Napier St.` -> "Station" 2, `min BALANCE` -> "minutes" 1; margins 2 to 8 nats. In every one the rules had the right word.
dev-S's Dr family holds "dear" as a real meaning and its contexts are not agent replies; dev-R's are.
**Decision (Member A, 1 Dec): rules first.** The rules read the reply; MuRIL (l2r sum, tau 2) reads only the tagged forms they left
as written, and the reply is read again (dev-S: `hyb_rules[l2r_sum]`, 79.6 vs 73.4, +6.2 [+5.1, +7.3]). On dev-R the rules read
all 414 tagged forms, so nothing changes there. A trained pair scorer is the follow-up study (`frontend/experiments/short_sense_pair/`).

**Caveats.** tau = 2 was read off the dev-S curve above (tau 1.5 to 3 is within a point). The rules row is their best case (the
target forced to SHORT); in the pipeline the tagger decides what is read, and MuRIL reads only what the tagger tagged and the
rules left. No sanitizer in the bench. The effect on eval and GPU latency are not measured (cluster bench, `RIME_SENSE=1` vs `0`).
