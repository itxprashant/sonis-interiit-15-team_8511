# Part 3 data manifest: notes

`data_manifest_part3.csv` lists every source that reaches the shipped Part 3 system or its evaluation. Text has no hours, so `amount`
and `unit` give rows. Licences come from dataset or model cards (Hugging Face API / README, repo LICENSE files, the cluster copies of
the cards); where a card has no licence the cell says UNKNOWN. Nothing here was sent anywhere: the public lookups named only public
datasets and models.

## What `train_v7` is made of (127,947 rows)

Counted with `grep -o` on the `source` field of `train_v7.jsonl` on the team cluster.

| group | rows |
|---|---|
| Gemma-written, stored (`gemma_v5_synth`) | 53,355 |
| Gemma-written, final run (`v7gen`) | 16,589 |
| real text, stored (`tanglish` 13,348, `cucom_user` 9,937, `cucom_agent` 8,535, `sangraha_ta` 7,483, `comi` 6,919, `naamapadam_hi` 2,620, `naamapadam_ta` 1,237, `hinglish_top` 1,079, `phinc` 783, `cmu_dog` 637, `massive_hi` 293, `massive_ta` 172) | 53,043 |
| real text, mined by `final_v7/mine.py` (`tanglish` 1,482, `sangraha_ta` 1,064, `dravidian_codemix` 723, `naamapadam` 691, `hiner` 364, `comi_lingua` 296, `l3cube` 142, `mucs` 119, `setu` 77, `massive` 2) | 4,960 |

`v5dev` (1,877): `gemma_v5_synth` 1,053, `tanglish` 190, `cucom_agent` 166, `cucom_user` 163, `comi` 109, `sangraha_ta` 86,
`naamapadam_hi` 35, `hinglish_top` 24, `phinc` 18, `cmu_dog` 18, `naamapadam_ta` 11, `massive_hi` 3, `massive_ta` 1.
`synth_dev` (1,361: 858 `gemma_v5_synth` + 503 `v7gen`) is held out and never trained.

Every real row's tags were written by Gemma 4 31B and re-read by Gemma and Qwen3.8-27B, with the stored label as a third vote
(`reconcile.md`). The Sonnet audits (1,000 rows, 500 generated rows) only checked rows; deterministic code (`fixes.py`) made the
fixes. Per-source counts in the CSV for stored rows that appear in both train and dev are train counts.

## The short-form reader L12 (shipped from 2 Dec)

L12 (`frontend/planner/sense_pair.py`, `RIME_SENSE=lora`) is twelve LoRA adapters on a frozen MuRIL. Its data (two rows of the CSV,
`role` = `sense_train`): the contraction set (10,792 rows of human text from the tagging pool's candidates, a short form put in the place
of its full word by code) and the Gemma set (14,001 agent replies written by Gemma 4 31B it, contracted by the same code). The pair
adapters learn the written meaning of the contraction set; the span adapters learn both sets with each train row's meaning replaced
by Gemma 4 31B's top choice (`relabel.py`). Prompts, settings and hashes: `freeze_part3.txt` "Training-data generators" and
`frontend/experiments/short_sense_pair/README.md`. No row was written or labelled by a closed model.

## Licences that are restrictive or unclear

| source | rows in `train_v7` | issue |
|---|---|---|
| L3Cube HingLID (`l3cube_v7mine`) | 142 | CC-BY-NC-SA-4.0. Kept: the licence permits research use and nothing is sold; no row is redistributed (training only). `mine.py` excludes only CuCom and the Bhojpuri sets, so the rows entered. |
| HiNER (`hiner_v7mine`) | 364 | CC-BY-SA-4.0 (card; `harvest/const.py` now records it instead of the placeholder `check-card`). The card says "we do not distribute the ILCI portion of the data": the public `train.json` we mined holds no ILCI text. |
| Tanglish-Corpus-185k | 14,830 | Card CC-BY-4.0; the text is public YouTube and Reddit comments (and about 32k DravidianCodeMix sentences, CC-BY-4.0). Kept under the dataset's licence (research use, attribution). 20 rows ship in the eval set; no handles, emails, links or phone numbers in them. |
| CuCom | 18,472 | Apache-2.0, public since 31 Jan 2025, before the PS (22 Oct 2026). The dialogues are LLM-generated and nothing names the model (README, web search 30 Nov), so it may be a closed one. Used as a released open dataset that predates the PS (decided 29 Nov). |
| CMU Hinglish DoG | 637 | CC-BY-SA-3.0 and GFDL (ShareAlike). |
| MUCS (transcripts), `wordfreq` list | 119 / lookup | CC-BY-SA-4.0. |
| Naamapadam | 4,548 | CC0 on its card, derived from Samanantar (CC-BY-NC-4.0). Kept: both permit research use. |
| OmniVoice (Part 2) | none | Model weights CC-BY-NC per its README. |
| Indic-Transcribe (ASR in the bench) | none | Indic Open Model License v1.0: attribution, same licence on derivatives, sign-off before hosting as a service. |
| WavLM-base-plus-sv | none | The HF card has no licence field; it points to the UniSpeech repo LICENSE, which is CC BY-SA 3.0 (checked 30 Nov). |

## Counts I could not pin down

- The hi / ta split of the 691 mined Naamapadam rows (the mined file stores `naamapadam_v7mine` without the language).
- How many `train_v7` rows come from the DravidianCodeMix share of Tanglish-Corpus-185k (the Tanglish rows do not say).
- Which Gemma-written rows were built from which brief family (the stored `gemma_v5_synth` mixes v5 and v6 briefs).
- `final_v7/MANIFEST.md`'s generate / reconcile / gates rows are filled from STATE.md (the final reconcile and the generation audit).
- Tools of the training run (A100 hours) belong in the GPU-hours total, not here.

## PS section 9 flags

- No `claude_synth*` row is in `train_v7`, `v5dev` or `synth_dev` (source-field check above). The 30,409 Claude rows live only in
  `gemma_v1`'s train split and every loader that reads it drops them (`tagging_v5/rows.py:60`, `two_level/build_data.py:121`, `two_level/train.py:86`, `attr_v6/train.py:117`, `final_v7/label.py:221`, `final_v7/lint.py:203`).
- Eval text in training: `mine.py` and the v7 writer filter on an 8-word run or a shared ID / phone / email value against
  validation, test, hand-written and dev-R. `python -m eval.curation.overlap` repeats that check (plus the 8-word run after
  lower-casing and dropping punctuation) for any training file. Against `gemma_v1`'s train split (the pool `train_v7`'s stored
  rows come from; 355,665 rows, 30 Nov): no test row is a copy of a training row. The closest, `sangraha_ta:98982bdd21b0`,
  shares 51% of its normalised 8-word runs with sibling rows of the same web template; the test rows sharing a value share stock
  numbers (a bank helpline, 9876543210). In validation, `comi_lid_test:6782ca8fafc9` is a training row's opening words, verbatim,
  and 10 rows share 50-83% with template siblings (train timetables, a product sheet). They stay in the set: the reported
  validation numbers include them, and the test split is clean of copies.
  On C3's own training data (1 Dec, job 234977: the 8 files of `runs/C3/meta.json`, 202,331 rows): no eval row is a copy. The largest
  share of an eval row's 8-word runs found in training is 0.14 verbatim (raw8) and, after lower-casing and dropping punctuation
  (norm8), 0.47 on test, 0.58 on validation, 0.55 on dev-R, 0.14 on the hand-written slice and 0.11 on hard (shared agent phrasing:
  greetings, sign-offs). Rows that share an ID / phone / email value with some training row: test 7, validation 14, dev-R 2,
  hand-written 3 (stock values reused across replies, e.g. a helpline). The hit list is in the job's `overlap_c3.tsv`.
- The shipped tagger is C3 (1 Dec): B_s4 (trained on `train_v7`) warm-started 8,000 steps on the C2f data and the C3 cells
  (`final_v7/MANIFEST.md`, "C2 mix" and "C3 mix"; CSV rows "final_v7 C2 / C3 generated cells", "swaps", "name swaps and label fixes").
  Every new sentence is Gemma 4 31B's and every label Gemma's, Qwen3.8-27B's or code's; no closed model. Three disclosures:
  salvaged rows keep one model's read chosen by code (rule 4: Gemma's alone; C3's 11,507 salvaged rows are not renderer-gated), not the two-model agreement `train_v7` used;
  `clock_date_swaps.py` rows pass no held-out or eval filter; label surgery relabelled 37 vehicle numbers as clocks (fixed after C3).
  C3's training data: 201,998 rows (`final_v7/MANIFEST.md` "C3 training" has the count of each of its 8 files).
- C3 was picked on 7 sets that include test, and the planner's shape repairs D19-D27 were written from the previous candidate's
  losses on the same sets, so C3's test numbers are not a read-once test.
- Eval and dev sets are not training text, so PS section 9 does not limit how they were made; the CSV says what each holds.
  `eval/data/clean`: 1,312 Gemma-written rows, 229 verbatim public-dataset rows (credit their sources) and 157 `legacy`
  rows written by LLM agents (a Claude brief). Gold fixes: Claude agents (30 clean, 108 dev-R rows) and Sonnet readers
  (7 test rows), under the team's rulings. The hand-written slice was revised by Gemini (closed model); `hard_v1` was
  written by Claude and is never reported.
- CuCom is an open dataset (Apache-2.0) released on 31 Jan 2025, before the PS. Its README calls the conversations synthetic
  and names no model; no paper or other record of its generator was found (web search, 30 Nov), so it may have been written
  by a closed model. We did not generate it or prompt any model for it: we use it as a released open dataset that predates
  the PS, and every label on it comes from our open models (decided 29 Nov).
- `spelling_ranker/` is not imported by the frontend. It uses the `V2_s1234` encoder (trained on Claude rows) and Samanantar (NC),
  OPUS-100 (licence unknown) and IndicInstruct (no licence field; lm_sys chats). Leave it out of the release.
- Two studies call open-weights models through an API; neither ships. The questionnaire: OpenRouter `google/gemma-4-31b-it`
  and `deepseek/deepseek-v3.2` (rounds 1-11). The agent harness: Fireworks (DeepSeek V4.1 Flash, GLM-5.3, Kimi K3.1 Pro; exact ids
  in its run config on the team server). The harness corpus held the 13,227 Claude-written ta-en rows as evidence for the rules
  it wrote (no model trained on it; the harness is not part of this submission).
- The Hinglish-TOP loader reads the dataset's test split into training. Not a PS rule; we report no Hinglish-TOP benchmark number.
  77 SETU rows (planned as the held-out `test_b`) were mined into `train_v7`; `test_b` is not reported anywhere.
