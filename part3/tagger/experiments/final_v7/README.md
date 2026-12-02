# final_v7: the final tagger run (variant A vs B)

Plan: `docs/plans/final_tagger_run.md`. Conventions: `docs/plans/final_tagger_conventions.md`. Schema: `shared/tags_v7.py`.

**Question.** With the m_ind architecture (MuRIL + family CRF + leaf heads + 5 context subheads) on the relabelled and augmented
data, is the reading language better predicted inside the level-1 CRF (variant A: 18 labels, `native`/`en` in the tag) or by a separate
language head (variant B: 9-label CRF + a 2-way head per plain word and per span)?

**Inputs.** Training rows `$W/final_v7/data/train_*.jsonl` (v6 rows cleaned by `dataset_generation/data/final_v7/` + the new rows),
tuning set `$W/final_v7/data/v5dev.jsonl`, dev-R (`eval/data/devr`) relabelled to v7.

**Criterion (pre-registered, plan §7).** Per run, the checkpoint with the best v5_dev macro-F1 over leaves (tie: subhead macro-F1).
Per variant, the mean over seeds 4, 5, 6. Primary: dev-R e2e fact accuracy with the span renderer. **B is kept if its primary is at least
A's minus 0.3 points**, else A. Validation is reported, never used to choose. Test is read once, for the chosen variant's best seed.

Run state: `STATE.md`.

**Result (29 Nov).** B kept (B - A = -0.23 on dev-R spans@e2e facts, mean over seeds); best seed B_s4, now the runtime tagger (`tagger/v7.py`). Numbers, jobs and the test read: `STATE.md`.

Files: `train.py` (trainer; imports `Net` / `predict` from `tagger/v7.py`), `jobs/train.sh`, `jobs/pick.sh`, `jobs/wire_check.sh`, `plot.py`, `tests/` (`test_train.py`; `test_runtime.py`: the runtime decodes like the trainer).

## LoRA ensemble (Member A, 1 Dec)

**Question.** Do six LoRA adapters on one frozen MuRIL-base, each trained on a random half of the training rows, beat one fully
fine-tuned tagger when combined by majority vote or by a learned linear layer?

**Inputs.** The encoder sweep's training mix (`$W/final_v7/submit_enc.sh`); base `muril-base-cased` (raw, not B_s4); rank 16; 20k steps;
`--subset 0.5` (the seed picks the half); seeds 4-9; encoder learning rate 2e-4, 5e-4 or 1e-3 (`$W/final_v7/specs/lora_lr*.spec`,
`jobs/train_multi.sh`). Combiner: `ensemble_fit.py` fits `Linear(M*L -> L)` over the members' CRF emissions on half of v5dev and reports
token accuracy on the other half (`--holdout 0.5`; the first fit, 1 Dec, scored on the rows it was fit to).

**Members (v5dev macro-F1, last step).** 2e-4: 0.952-0.957, all six usable. 5e-4: s4 collapsed twice (all-O, macro-F1 0 at every
checkpoint), s5-s9 0.951-0.956. 1e-3: s4 died at 12k (0.929), the rest 0.939-0.953. One fully fine-tuned MuRIL-base, same data: 0.960 at 30k.

**Ensembles.** `lora_ens_lr2e-4` (six), `lora_ens_lr5e-4` (s5-s9), `lora_ens_all11` (both); each as `vote.json` and `linear.json`.

**Criterion.** 7 eval sets against B_s4 (won / lost spans, repairs off): worth pursuing if the net beats the MuRIL-base control (90 / 76)
and C3 (59 / 27), and the regression suite holds its gate. Latency reported: M members are M encoder passes per reply.
