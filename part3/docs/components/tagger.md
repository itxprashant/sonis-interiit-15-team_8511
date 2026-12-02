# Tagger

Agent map for `tagger/`. The training data is built by `docs/components/dataset_generation.md`. The label sets are in `docs/components/tags.md`
(the 14 classes), `docs/components/tags_v7.md` (the final tagger's schema) and `docs/components/tags_v6.md` (what `m_ind` emits); the system
picture is `docs/part3_overview.md`.

**Which tagger (2 Dec, evening):** a **LoRA adapter on the shared frozen MuRIL-large** (`tagger/v7.py`), run `LLs_r64n_lr2e-4`: rank 64,
alpha 128, on query / key / value / dense, LayerNorms and biases trained (`--lora-train-norms`), lr 2e-4, 30k steps on the C8 data
(spoken-as language relabel + C4 unit rows + C5 Indian-word rows), the step picked on dev (22k, macro-F1 0.9637). Default
`TAGGER_DIR=weights/tagger_lora_large/tagger_lora_large.pt` (the shipped export of run `tagger_lora_large_r64`'s `ckpt_adapter.pt`, the jobs' default; `ENCODER` = `weights/muril-large-cased`). On the 7 eval sets (repairs off): +25 spans vs
C3 (62 won / 37 lost) and +12 vs C8L (50 / 38); repairs on +20 vs C3; regression suite 8 won / 12 lost vs C8L of 771 cases, `spoken_lang`
93 / 100 / 100 like C8L. One seed: the sweep's seed pair of another arm spread −24 / +4 vs C3, so read +12 as "at least C8L", not more
(`tagger/experiments/final_v7/OVERNIGHT_2DEC.md`). **Two kinds of tagger checkpoint load through the same `tagger.load` / `V7Tagger` and
the same batched `decode`, so they swap by path:**

- an **adapter on the shared frozen base** (adapters + its LayerNorms / biases + heads, `tagger/export_adapter.py`): the default above.
  It opens a view of `shared/encoder_base.py`'s cached MuRIL-large (`ENCODER`, the jobs' `weights/muril-large-cased`; or `RIME_SHARED_ENCODER`),
  the base the short-form adapters and the spelling adapter share, so one MuRIL-large serves all of them. The first adapter (run
  `LL8f_lr5e-5` step 24k) stays at `runs/tagger_lora_large/ckpt_adapter.pt`.
- a **full fine-tune**: **C8L** (MuRIL-large, every weight in the `.pt`; trained from scratch on the C3 mix then warmed 8k steps on the C8
  data, seed 5), shipped as `TAGGER_DIR=weights/tagger_v7_C8L/tagger_v7_C8L.pt` (trained as run `C8L`, `ckpt_8000.pt`), the default
  from the morning of 2 Dec, not used for the outputs. Against C3: +18 / +13 / +20 spans (seeds 4 / 5 / 6, repairs off).

The other learned components on the same base (2 Dec): the frequency spelling ranker (`RIME_XLIT=freq`, the jobs' default,
`weights/spell_freq`), the spelling adapter (`RIME_XLIT=head`, a research option, weights not shipped; `docs/components/frontend.md`
"Opt-in options") and the L12 short-form adapters (`frontend/planner/sense_pair.py`) open views of `shared/encoder_base.py`, so with
the adapter tagger one MuRIL-large serves them all. The short-form meanings run on MuRIL-large by default since 2 Dec: two adapters (`weights/sense_lora_large_2`).

C3 (MuRIL-base; shipped as `weights/tagger_v7_C3/tagger_v7_C3.pt`, trained as run `C3`, `ckpt_8000.pt`; not used for the outputs) was
the tagger until 2 Dec. `m_ind` (`tagger/mind.py`) stays a loadable reference, as does an ensemble `.json` (`tagger/ensemble.py`):
research options, weights not shipped.

**Earlier taggers** (discontinued; `muril.py` still loads V1 / V2 runs, for `spelling_ranker/` and old runs only):

- V1 / V2: flat 14-class MuRIL + CRF trained on `gemma_v1`. `V2_s1234` was the runtime default until the final tagger. It and the fallback adapter `out4_1b_r4` must not ship (Claude-written training rows, PS §9).
- v5 sprint (`tagger/experiments/two_level/`, checkpoint `e2_v5_plus_v1`): eval-aligned 16-tag labels (`docs/components/tags_v5.md`) and two-level schemes. Report: `docs/reports/tagger_v5_sprint.md`.
- v6 / goal 2 (`tagger/experiments/attr_v6/`, checkpoint `L_final`; its best arm is `m_ind`): per-span context attributes (`docs/components/tags_v6.md`). Report: `docs/reports/tagger_v6_goal2.md`.
- Results of all of these: `docs/results.md`, `docs/experiments.md`, `docs/LOGBOOK.md`. Removed tagger experiments (`tagger_bakeoff`, `tagger_prompt_probe`, `tagger_heads_ablation`, `tagger_pooling`, `tagger_embedding_style`, `gold_425_runners`): branch `docs/audit` @ `b88b2bc` (`docs/archive/README.md`).

## Layout

```
tagger/
  __init__.py       the tag seam: TagResult (labels, attrs, attr_p, conf) and load(spec): "rules" -> RuleTagger, a .pt -> V7Tagger,
                    an m_ind run folder -> MindTagger; every tagger answers decode(word_lists, pairs, ids=None) -> [TagResult]
  v7.py             final_v7 at runtime (THE tagger): V7Tagger(ckpt).decode(word_lists, pairs) -> one dict per reply: labels, attrs, attr_p, conf
  export_weights.py weights-only export of a ckpt_<step>.pt (state dict + meta.json) for the code.zip download; V7Tagger loads it unchanged
  crf.py            the one linear-chain CRF (nll / Viterbi decode / marginals); v7.py, mind.py, muril.py and the trainers import it
  mind.py           m_ind at runtime (reference): MindTagger(run_dir).decode(word_lists, pairs) -> v16 renderer labels, attrs, attr_p
  muril.py          MuRIL V1 / V2 inference (discontinued checkpoints; spelling_ranker builds on its encoder code)
  rule_chunker.py   regex fact-span chunker, stdlib only (used by rule_tagger.py, eval/handwritten and frozen editor studies)
  rule_tagger.py    rules-only tagger, the end-term control: RuleTagger().decode(word_lists, pairs), same output as V7Tagger
  annotation_guideline.md   GoLLIE-style guideline behind the class set
  data/token_gold_425/      the 425-row token gold (frozen), its label guide and build scripts (section "Token gold" below)
  experiments/      two_level/ (v5 sprint), attr_v6/ (goal 2: m_ind's trainer), final_v7/ (the final run), audit_v7/ (where B_s4 fails; red-team probes),
                    depth_arms/ (B_s4 on 1/8, 1/4, 1/2 of train_v7: the data-size curve)
  tests/            test_mind.py (mind.py gives the trainer's output on the same weights), test_rule_tagger.py (one hand-made line per rule),
                    test_export_weights.py (the export loads and tags like the source), regress/ (see "Regression suite" below)
```
A winning experiment is promoted into `tagger/` as production code, with a LOGBOOK entry saying so (`docs/experiments.md`).

## Final tagger: final_v7 (`B_s4`, then C3)

Model (`tagger/v7.py`, `V7Tagger`; it owns `Net`, `label_set`, `batchify`, `predict`, which the trainer imports): `google/muril-base-cased` + a
level-1 CRF over NUM / CODE / ABBR / NAME + a 2-way reading-language head (`native` / `en`) per plain word and per span (variant B: 9 CRF labels;
variant A puts the language in the CRF, 18 labels) + a leaf head per family + the five context subheads. Schema: `shared/tags_v7.py`
(`docs/components/tags_v7.md`). Output labels are v16 strings: `HI` / `EN` / `TA` for a plain word, `B-` / `I-<leaf>.<lang>` for a span
(`B-MONEY.hi`), plus `attrs` (a non-default context value, kept when its probability is at least `tau`, default 0.5) and `attr_p`.
Replies longer than 60 words are cut at a sentence end.

- **Run folder:** `tagger/experiments/final_v7/` (README: question and pick rule; `STATE.md`: run state; `train.py`, `jobs/train.sh`, `jobs/pick.sh`, `jobs/wire_check.sh`). The plan is `docs/plans/final_tagger_run.md`.
- **Training:** `python -m tagger.experiments.final_v7.train --variant A|B --seed 4 --steps 30000 --train FILES --dev FILE --out RUN_DIR` (hyperparameters and flags in `train.py`; on the cluster `submit -v VARIANT=B,SEED=4,OUT=... tagger/experiments/final_v7/jobs/train.sh`, debug-queue smoke first: `docs/cluster/cluster.md`). It trains on `train_v7` (127,947 rows: open-model labels only, no `claude_synth`; built by `dataset_generation/data/final_v7/`) and writes a `ckpt_<step>.pt` every 2,000 steps with `meta.json` and the tokenizer beside them. The best checkpoint per run is the best v5dev macro-F1 over leaves.
- **Shipped weights:** the LoRA adapter, the export `weights/tagger_lora_large/tagger_lora_large.pt` (+ meta.json with its LoRA settings and
  the run's tokenizer files) on the shared encoder `weights/muril-large-cased/` (its model.safetensors a download; `eval/release/weights.md`), made
  from the cluster checkpoint `workdir/member_a/final_v7/runs/tagger_lora_large_r64/ckpt_adapter.pt` (2 Dec evening; exported from
  `runs/LLs_r64n_lr2e-4_best/ckpt_best.pt` by `tagger/export_adapter.py`) on `models/encoders/muril-large-cased`; C8L = `runs/C8L/ckpt_8000.pt` (2 Dec; copy of `runs/C8L_s5/ckpt_8000.pt`; shipped as `weights/tagger_v7_C8L/`); C3 = `runs/C3/ckpt_8000.pt` (1 Dec; shipped as `weights/tagger_v7_C3/`) and `B_s4` = `runs/B_s4/ckpt_30000.pt` before it. C8L and C3 are not used for the outputs.
  Numbers: `docs/results.md`.
- **C3:** `--init` B_s4, 8,000 steps, encoder lr 2e-5, seed 4 (run `C2fw_s4`, copied to `runs/C3`). Data: `data_c2f` (the C2 mix after
  `dataset_generation/data/final_v7/surgery.py` + agent-only clock / date swaps) + `data_c3` (Gemma-written C3 cells, `cells.C3_CELLS`;
  Gemma + Qwen labels, reconciled and salvaged). Plan and run log: `docs/plans/endterm_tagger_renderer_fixes.md`. The planner's shape
  repairs D19-D27 (`frontend/planner/plan.py`, `RIME_SHAPE_REPAIRS`) cover label shapes C3 still gets wrong. Trainer options added on
  1 Dec: `--init`, `--freeze-enc`, `--lora R` (frozen encoder + LoRA), `--subset S` (bagging); any Hugging Face encoder through `ENCODER`
  (`load_tokenizer` / a character path for CANINE in `tagger/v7.py`).
- **Loading:** `V7Tagger(ckpt)` reads `meta.json` beside the `.pt`. The bench's `tag` stage loads a `.pt` `TAGGER_DIR` through `V7Tagger` and writes `attrs` / `attr_p`; `build_frontend(ckpt, xlit_dir, mlm, encoder)` loads it for the final system. An m_ind run dir (`meta.json` variant `v6_*`) loads through `MindTagger` and an ensemble `.json` through `EnsembleTagger` (`tagger/ensemble.py`): research options, weights not shipped. All through `tagger.load` (`tagger/__init__.py`), which refuses any other folder. `tagger/tests/regress/run.py` alone still opens an old folder with `MurilTagger` (V1 / V2, references only; `tagger.v7.load_tagger` was removed on 1 Dec). Runtime equals trainer decode: `tagger/experiments/final_v7/tests/test_runtime.py`. The heads and the CRF copy the scores to the CPU once per batch (1 Dec; the labels and probabilities are the same: `tagger/tests/test_crf.py`, `eval/experiments/frontend_speed/`). The span heads still run one span's row at a time: one call over all spans is faster but not exact (on the CPU a matmul over more rows rounds differently), so it is measured there ("Tag check") and not shipped.
- **Export:** `python -m tagger.export_weights RUN/ckpt_8000.pt OUT_DIR [--name tagger_v7_C3] [--verify MURIL_DIR]` (`eval/jobs/hash_models.sh` runs it for the shipped tagger) writes a tensors-only `<name>.pt` and `meta.json` (variant, encoder id, label set) for the code.zip download. `V7Tagger` loads the pair unchanged; `--verify` compares every tensor and a few lines' labels against the source.
- **Provenance:** CuCom rows in `train_v7` are allowed: an open dataset released 31 Jan 2025, before the PS; its generator is named nowhere, so it may be a closed model (disclosed in `docs/release/data_manifest_part3.md`; Member A, 29 Nov). Test gold: the REVIEW.md defaults were accepted (Member A, 29 Nov). Open: lang rule 3 is not applied to training or test gold (Member A).

## m_ind (reference)

Scheme `two`: a CRF over the families NUM / CODE / ABBR / NAME with the reading language in the label (`B-NUM.hi`), then per span an
independent MLP per family and per leaf (`--head ind`) picks the v16 leaf and its context value (`ORDINAL.fem`, `ID.as_number`,
`SCORE.by`, ...). Decode: the leaf is the argmax of summed subclass mass, the value is kept when its probability is at least 0.9
(`TAU`). Replies longer than 60 words are cut at a sentence end. Trained 10k steps on `attrs_v5train_*` + `attrs_synth6_*` by `tagger/experiments/attr_v6/train.py`; a research option, weights not
shipped (trained as the cluster's `workdir/member_a/tagger_v6/runs/m_ind/`: `model.pt`, `meta.json`, tokenizer; encoder `muril-base-cased` from `meta.json` or
`ENCODER=`). Its data includes v5_train's CuCom rows, which are allowed.

```
from tagger.mind import MindTagger
labels, attrs, attr_p = MindTagger(run_dir).tag([["aapki", "4th", "kist"]], ["hi-en"])
```

## Rules-only tagger: `tagger/rule_tagger.py`

`RuleTagger` does the trained tagger's job with no model, so the report can show what B_s4 adds (PS blocker A5). Same interface and
output as `V7Tagger` (v16 labels over the 15 v7 leaves + lang; `attrs` / `attr_p` None, so subhead values stay `default`; `conf` 1.0,
because the renderer takes `min(conf)` as a number). It feeds the same planner, renderer, xlit, fallback and voice; the bench runs it as
`tag rules` (`labels_rules.json`). Every rule is a written shape (the module docstring lists them): `rule_chunker` facts, ordinal / fraction /
score / measure shapes, letters, title + name from `name_titles.tsv` / `names.tsv`, short forms from `short_forms.tsv`, language by script +
`function_words.tsv` + `en_words.txt`, number-span language by the "Reading language" rules of `docs/components/tags_v7.md`. Tuned on dev-R tune only
(hand-made test lines, none from eval). Scores: `docs/results.md`.

## Token gold

`tagger/data/token_gold_425/` is the frozen 425-row token gold (8,477 tokens). `gold/source_v13/eval_set.v13.jsonl` is the original 13-label
source; `python -m tagger.data.token_gold_425.from_bench` maps it onto the 14 `TAGGER_CLASSES` + `lang` and writes `gold/eval_set.jsonl`
(`gold/fewshot.jsonl` is the 28-row few-shot pool, built the same way). `LABEL_GUIDE.md` is the labelling spec; `build/README.md` records how the
gold was made (a method record, not a rerunnable pipeline). Path constant: `shared.paths.TOKEN_GOLD`.

## Truth

| What | Where |
|---|---|
| seed, RNG | `shared.rng.rng_for`, never `random` |
| class set | `shared/semiotic.py` (14 `TAGGER_CLASSES` + lang); v7 schema `shared/tags_v7.py`; v6 schema (m_ind) `shared/tags_v6.py` |
| runtime decode | `tagger/v7.py` (final_v7: the shipped LoRA adapter, also C8L and C3; the trainer imports `Net` / `predict` from it). `tagger/mind.py` is the m_ind reference (weights not shipped) |
| token gold (425) | `tagger/data/token_gold_425/gold/` |
| experiment ledger | `docs/LOGBOOK.md` |

## Regression suite: `tagger/tests/regress/`

572 hand-written probe rows in 11 families (`mixed_fraction`, `count_vs_id`, `bare_clock`, `proper_nouns`, `product_model`, `unicode_math`, ...), each a target, contrast or held-out row,
with expected leaves and languages and, with `--frontend`, expected spoken substrings. They are test rows and never train: every word of `heldout_vocab.json` is kept out of
the generated and swapped data, and `dataset_generation/data/final_v7/mine.py` reads `cases.jsonl` as an eval file. `python -m tagger.tests.regress.run --tagger <ckpt | run dir | gold | plain>`
runs it; `--compare base/results.jsonl` applies the plan's gate against B_s4. Rules, families and gate arithmetic: `tagger/tests/regress/README.md`. `pytest tagger/tests/regress` needs no torch.
