# tagger

Decides what each span is and which language it is read in.

| Path | What |
|---|---|
| `v7.py` | **the runtime tagger**: final_v7, a LoRA adapter on the shared MuRIL-large (`shared/encoder_base.py`; `docs/components/tagger.md` "Which tagger"), or the earlier full fine-tunes C8L (MuRIL-large) and C3 (MuRIL-base); `V7Tagger(ckpt).decode(...)` -> one dict per reply (`labels`, `attrs`, `attr_p`, `conf`); weights: the shipped adapter `weights/tagger_lora_large/tagger_lora_large.pt` on `weights/muril-large-cased/` (the jobs' default), the earlier `weights/tagger_v7_C8L/`, `weights/tagger_v7_C3/` (not used for the outputs) |
| `export_adapter.py` | a LoRA (+ norms) run's checkpoint -> an adapter checkpoint for the shared base |
| `export_weights.py` | weights-only export of a `ckpt_<step>.pt` (state dict + `meta.json`) for the code.zip download; `V7Tagger` loads the pair unchanged |
| `crf.py` | the one CRF (`nll`, `decode`, `marginals`) that `v7.py`, `mind.py`, `muril.py` and the trainers use |
| `mind.py` | m_ind, a loadable reference (the interim tagger before final_v7; a research option, weights not shipped): `MindTagger(run_dir).tag(...)` |
| `muril.py` | MuRIL V1 / V2 inference (discontinued checkpoints; kept for `spelling_ranker/` and frozen studies) |
| `rule_chunker.py` | regex fact-span chunker (stdlib only) |
| `rule_tagger.py` | `RuleTagger`: the rules-only control tagger, same `decode` output as `V7Tagger`, no model |
| `annotation_guideline.md` | the GoLLIE-style guideline of the 14-class set (v3e era) |
| `data/token_gold_425/` | the 425-row token gold (frozen) and its build scripts |
| `tests/` | `test_mind.py`, `test_rule_tagger.py`, `test_export_weights.py`; `tests/regress/` is the hand-written regression suite for the retrain (`tests/regress/README.md`) |
| `experiments/two_level/` | v5 sprint (16-tag labels, two-level schemes); arm `e2_v5_plus_v1` discontinued |
| `experiments/attr_v6/` | goal 2: m_ind's trainer |
| `experiments/final_v7/` | the final tagger run on the v7 schema (trainer, jobs, STATE.md); its trainer imports `Net` / `predict` from `v7.py` |
| `experiments/audit_v7/` | where B_s4 fails, per leaf / pair / script, and red-team probes |
| `experiments/depth_arms/` | B_s4 trained on 1/8, 1/4 and 1/2 of `train_v7` (the data-size curve) |

The final tagger is final_v7's LoRA adapter on the shared MuRIL-large (2 Dec evening; C3, `B_s4` warm-started, was it 1-2 Dec, then
C8L); m_ind and an ensemble `.json` (`ensemble.py`) stay loadable as research options, weights not shipped. Old tagger experiments and checkpoints are discontinued; their code is on branch `docs/audit`
@ `b88b2bc` (`docs/archive/README.md`). Map: [docs/components/tagger.md](../docs/components/tagger.md). Tests: `pytest tagger`.
