# `main` after the tagger-v5 merge: architecture, results and PS audit (27 Nov 2026)

## Contents

- **What was merged.** `origin/tagger-v5-sprint` (`4e25de1`, 265 commits) was merged into `main` (`af59d78`, the 25 Nov promotion of the tested research changes).
- **What changed since the mid-term (12 Nov, `75d5812`)** and what it measured.
- **A rule-by-rule check against the PS.**

Every number below is from the files and jobs named next to it. Those marked *(verified 27 Nov)* were re-run or recounted while writing this report. The rest are quoted from the sprint's reports and logbook and were not re-run.

## Summary

- **The merged system writes exactly what v5 writes.**
  - Default text on all of `eval/data/clean` (1,706 rows) and the 100 hand-written replies is byte-identical to `tagger-v5-sprint` *(verified 27 Nov)*. This uses gold tags, identity transliteration and `regex@decode`. v5's measured results therefore apply to `main`.
  - `pytest`: the same single known failure as both parents.
  - `run_all.sh`: output identical to v5.
- **What changed since the mid-term.**
  - A 16-tag schema.
  - Training labels aligned to the eval's definitions (prompt v5a).
  - A new tagger trained without the Claude-written rows.
  - Renderer v5 (lexicons and readers for the "others" classes).
  - An optional meaning planner (P1).
  - An LLM judge that agrees with hand reading 95% of the time.
- **What it measured.**
  - The PS measure (heard reply score) is +0.5 on test (not significant) and **+2.8 [+0.2, +5.4]** on the hand-written replies.
  - The large gains are outside that measure: others (ordinals, fractions, measures, abbreviations) **+21** on test, and the dev-R meaning check 71.5 → 94.1.
- **PS compliance.**
  - The v5 tagger meets the open-model training-data rule (PS §9).
  - The **legacy V2 tagger** and the **fallback adapter `out4_1b_r4`** were trained on Claude-written text. Neither may be in the frozen system. Done 29 Nov (A1, A2): `eval/jobs/holy.sh` defaults to final_v7 B_s4 and the fallback is the prompted base Gemma 4 E4B with no adapter.
  - **CuCom** is a synthetic dataset whose generating model is not named, and it is about 25% of v5's training rows. Closed 29 Nov (A3): allowed, the dataset predates the PS release (Member A).
  - The baseline runner still edits Sarvam-M's output (`clean_reply`), which Appendix C forbids.
- **Must fix before the freeze** (A1 to A3 are done, see §5): the input sanitizer (markdown bold changes amounts), the baseline, a rules-only control on renderer v5, and `freeze.txt` with the data manifest. Details in §5.

## 1. The merge

**Sources.**
- `main` = `af59d78`: the 25 Nov promotion. It added the Tamil reader fixes, the opt-ins `tamil_spelling_punctuation` / `english_script` / `frontend/handoff/`, the shared `boundary_trace` hook and wrong cases WC-P1–P5.
- `origin/tagger-v5-sprint` = `4e25de1`.
- Merge base `756d881`.
- The work was done in a separate worktree; no other checkout was touched.

**Conflicts (12) and how each was resolved.**

| File | Resolution |
|---|---|
| `frontend/handoff/*` (add/add) | **`main`'s version** (the 25 Nov promotion of the prosody study). v5 carried an older snapshot from an 18 Nov merge of `research/part3-audio-prosody` (`547e148`) |
| `frontend/regex_based/render.py` | v5's readings (Hindi ordinal agreement, bare scale words, Tamil numeric dates, `காலை மணி 9`) and v5's lone-`)` rule. `main`'s `english_translit` / `english_script` parameters and its `boundary_trace` hook (the old `item_trace` parameter is gone) |
| `frontend/regex_based/pipeline.py` | `main`'s hook call (`boundary_trace`, `english_translit`) |
| `frontend/regex_based/route.py` | v5's unit call and its short-form expansion on plain words (`RIME_PLAIN_SHORT`). `main`'s Tamil amount and தேதி fixes merged in without conflict |
| `pyproject.toml` | Union of both test-path lists |
| `AGENTS.md`, `docs/components/frontend.md`, `docs/LOGBOOK.md`, `docs/wrong_cases.md` | Both sides kept. LOGBOOK newest first; one duplicated `experiments/` listing line removed |

**Left out of `main` on purpose.** These still live on `research/part3-audio-prosody`; see `docs/archive/README.md`. (Later on 27 Nov the
current study, as of 24 Nov, was merged into `main` as `eval/experiments/prosody_research/`; `pause.py` came back with it, unused by `delivery`; the handoff conftest stays out.)
- v5's stale copy of the prosody study (`eval/experiments/prosody_research/`, 27 files from 18 Nov).
- Its `frontend/handoff/pause.py`, which "did not beat pause at the comma".
- `frontend/handoff/tests/conftest.py`, which marked those study tests and two handoff tests as expected failures.

**Adapted so both sides work together.**
- **`boundary_trace` records** (`render.py`) gained two fields:
  - `part`: the item's rendered `[lang, text, attached]`, which the retrieval and editor experiments read;
  - `src_punct`: the source's marks, including a closing bracket the renderer now drops.

  `punct` keeps `main`'s meaning: the marks actually written.
- **`frontend/handoff/sidecar.py`** gained `src_trail`, the closing counterpart of `src_lead`. The `source` and `joined` policies restore a dropped `)`, so `refund (மூவாயிரத்து இருநூறு ரூபாய்) இன்று` is balanced again. A lost closing mark also counts towards a boundary's `source_mark`.
- **Two editor experiments** (`tamil_reader_union.py`, `tamil_context_phone_aliases.py`) read the reader type through `_item_kind`, which accepts both trace formats. `tamil_calendar_tag_replay.py` replays pinned old commits and is unchanged.
- **Handoff tests re-frozen on the merged renderer:**
  - `test_delivery.py`: renderer v5 reads `DL 44 0718` as "forty four"; `DL 440718` keeps the doubled-digit reading these tests are about.
  - `test_sidecar.py`: "current" now drops both brackets, and the lost `)` is a new lost-mark boundary.

**Verification** *(27 Nov, CPU)*:

| Check | `main` (`af59d78`) | v5 (`4e25de1`) | merged |
|---|---|---|---|
| `pytest` (project test paths) | 1 failed / 1,226 passed / 4 skipped | 1 failed / 1,578 passed / 34 skipped (+49 xfailed, 35 xpassed under its conftest) | **1 failed / 1,611 passed / 35 skipped** |
| The one failure | `test_synth_v4::test_labels_follow_v3e_rules` | same | same |
| `regex_based/tests/run_all.sh` | n/a | 397 passed, 164 ext | **identical output to v5** |
| Default text, gold tags, `regex@decode`, `FAKE=1` | n/a | n/a | **0 of 1,706 clean and 0 of 100 hand-written rows differ from v5** |
| `main`'s Tamil golden tests (`test_tamil_readers.py`) | pass | pass (10/10) | pass |

Not run: anything that needs the MuRIL weights or torch (tagger end-to-end, `test_spelling_punctuation.py`), and any audio.

## 2. Architecture: mid-term vs `main` now

| Stage | Mid-term (`75d5812`, 12 Nov) | `main` (27 Nov) |
|---|---|---|
| Tag set | 14 classes + word language (`docs/components/tags.md`) | **16 leaf tags** (`docs/components/tags_v5.md`): ABBREVIATION split into TITLE / SHORT, plus SCORE. Projected to the 14 runtime classes. A two-level head and range-as-composition were tried and not adopted (seed noise) |
| Training labels | Gemma prompt v3e; definitions differ from the eval gold (word-joined ranges, short forms) | **Prompt v5a**, aligned to the eval definitions. Gemma 4 31B relabelled 58k real rows (`dataset_generation/data/tagging_v5/`) |
| Training data | `gemma_v1`: 386k train rows, **30,409 Claude-written** | `v5_train` (58,554 real + 57,080 Gemma-synthetic) + 100k `gemma_v1_rule16`. **Claude rows dropped**; rows overlapping the eval removed |
| Tagger | V2_s1234 (MuRIL + CRF) | `e2_v5_plus_v1` (MuRIL + CRF from public `google/muril-base-cased`). **Not yet the runtime default** (§5) |
| Attributes | None | `L_final`: a learned head on the frozen v5 tagger (ordinal gender, ID read as number, score "by"), `RIME_ATTRS` on by default; +2 spans |
| Renderer | Regex readers | **Renderer v5.** Short-form lexicon, Hindi ordinal agreement, units, symbols, codes, fractions, a SCORE reader. Round 2: Tamil numeric dates, decimal lakh/crore, Roman numerals, ratios, day ranges. No invented "rupees" after a bare scale word. Plus `main`'s Tamil reader fixes |
| Meaning planner | None | **P1** (`frontend/planner/`, opt-in runner frontend `plan`): rules decide `Dr`/`St`/`Dt`/`min`, `25m`/`5k`, `x/y`, clock-shaped durations, then rewrite the span. The learned P2 resolver failed its gate |
| Opt-ins (off) | None | `tamil_spelling_punctuation`, `english_script`, `frontend/handoff/` (phrase-by-phrase delivery), `frontend/retrieval/`, `frontend/editor/` |
| Evaluation | Strict accepted-reading lists | Plus **judge v2** (Gemma 31B), **dev-R** (1,312 Gemma-written hard replies, tune 923 / hold 389, with a meaning check) and dev-S (sense probe) |
| Spelling, fallback, TTS | IndicXlit + MuRIL picker; Gemma fallback; OmniVoice | Unchanged. The fallback must stay out of the frozen system (§4) |

## 3. Results

**Test split, run once (job 190940), same renderer, so only the tagger differs** (`docs/reports/tagger_v5_sprint.md` §7):

| Tagger | Facts | Names | Others | Reply score [95% CI] | Facts lost to the tagger |
|---|---|---|---|---|---|
| V2 (mid-term) | 94.2 | 91.6 | 83.2 | 93.5 [91.7, 95.0] | 2.3% |
| `e2_v5_plus_v1` | **94.9** | 91.6 | **85.0** | **94.6** [93.0, 95.9] | **1.4%** |

The gain is all in Tamil–English (reply 91.4 → 93.8); Hindi–English is unchanged (95.3).

**Mid-term code against `main`'s code, one scorer** (jobs 195391–95; `eval/experiments/midterm_vs_now/README.md`):

| Set (exposure) | PS measure: heard reply score, mid → now | Paired diff [95%] | Others (text), mid → now | dev-R meaning, mid → now → now + P1 |
|---|---|---|---|---|
| test, heard | 91.2 → 91.7 | +0.5 [−1.4, +2.6] | 64.0 → 85.0 | |
| hand-written, heard | 82.6 → 85.4 | **+2.8 [+0.2, +5.4]** | 73.4 → 77.0 | |
| validation (tuned), text | 92.7 → 94.5 | +1.8 [+0.9, +2.7] | 66.5 → 88.7 | |
| dev-R hold, text | 87.8 → 88.5 | +0.8 [−1.5, +3.0] | 49.5 → 64.1 (P1 78.9) | 71.5 → 80.8 → **94.1** |

**Renderer v5 on gold tags (validation decode, others by class)** (`frontend/experiments/renderer_v5/README.md`):

| Class | Before | After |
|---|---|---|
| Abbreviations | 51.6 | 95.3 |
| Measures | 57.2 | 85.1 |
| Symbols | 60.1 | 92.9 |
| Fractions | 74.7 | 97.0 |
| Ordinals | 68.4 | 79.7 |
| IDs | 54.8 | 71.8 |

**The labels mattered more than the model.** On validation e2e (`tagger_v5_sprint.md` §5), 5,000 rows labelled with the eval-aligned definitions beat 355k rows labelled with the old ones:

| Training data | Facts | Others |
|---|---|---|
| 5,000 rows, eval-aligned labels | 94.4 | 84.2 |
| 355k rows, old v3e labels | 93.2 | 75.0 |

Dropping the Claude rows under the old recipe cost about 0.7 facts: V2 93.9 against 93.2 with open-model data only. The v5 recipe more than recovers it (94.9).

**Mixed-language listening.** This is the mid-term in-house test (`eval/experiments/mixed_reading_midterm/scored.json`, *verified 27 Nov*):
- Pass rate: ours **0.49** [0.39, 0.60] against Sarvam-M 0.38, a difference of +0.11 [−0.05, +0.27].
- hi-en 0.60 against 0.37; ta-en tied at 0.39.
- Right language (Q1): 0.69 against 0.49. Same person (Q2): 0.99. Natural (Q3): 0.69 for both.
- Caveats: 3 team listeners per pair, the FLEURS voice rather than the Part 2 voice, and some clips played sped up.

**How to read these numbers.**
- The PS measure barely moves on test because the mid-term system was already near its ceiling there: gold text through the same voice is heard at 95.9.
- Most of the gain comes from rules (renderer v5, P1). The learned part is the tagger: +0.7 facts and +1.1 reply on test, and the facts gain on the hand-written set.
- **Exposure.** Validation and dev-R tune were tuned on heavily. The test split is no longer held out: an error analysis read its misses "to choose work", which started the v5 relabelling, and it was read again for M8 and mid-vs-now. The renderer rounds were fitted to validation, so others on gold tags is 87.9 on test against 90.5 on validation. **The hand-written +2.8 is the cleanest evidence.**

## 4. PS compliance audit

**What passes**

| Requirement | Status | Evidence |
|---|---|---|
| Part 3 training data only from open models (§9) | ✓ v5 tagger and attribute head | `claude_synth` is dropped in `tagging_v5/rows.py:60`, `two_level/build_data.py:121`, `two_level/train.py:123`, `attr_v6/train.py:117`. Writer and labeller: Gemma 4 31B, snapshot `3548789…`, local vLLM |
| Freeze each training-data LLM's checkpoint, prompt and settings; report data size | ✓ for v5 | Writer at temperature 0.9, top-p 0.95, seed per brief; labels and attributes at temperature 0, seed 4; prompt v5a in the repo; sizes in `tagger/experiments/two_level/results/build_report.md` |
| No inherited tainted weights | ✓ | v5 starts from public `google/muril-base-cased` (`two_level/train.py:215`) |
| No eval text in training | ✓ | Rows sharing an 8-gram or a fact value with the eval or hand-written sets dropped (173 real, 676 synthetic) |
| No closed API inside the system | ✓ | Judge v2 is Gemma. No closed endpoints in v5's code |
| A learned contribution, with rules beside it | ✓ | v5 tagger + `L_final`. Renderer v5 and P1 are rules, which is allowed next to a trained component, with an ablation |
| Claude's role | ✓, disclose it | Claude wrote code, rules, briefs and the meaning catalogue, and audited samples (dev-R G7, sense data C4). It wrote no training sentence or label (`docs/archive/plans/tagger_v6_goal2.md`: "Claude-written text is never trained on") |

**What does not pass yet**

| # | Issue | Severity | Evidence | Fix |
|---|---|---|---|---|
| A1 | **V2_s1234 was the benchmark default** (`eval/jobs/holy.sh:22` on 27 Nov), and it was trained on 30,409 Claude-written rows | Was a blocker. Done 29 Nov: `holy.sh:20` defaults `TAGGER_DIR` to final_v7 B_s4 | `docs/LOGBOOK.md` (17 Nov source audit) | Switch the runtime and job default to `e2_v5_plus_v1` / `L_final`; never ship V2 |
| A2 | **The fallback adapter `out4_1b_r4`** was trained on data3, built from the Claude templates `templates_all.jsonl` (about 13% from DeepSeek templates) | Was a blocker if used. Done 29 Nov: the shipped fallback is prompted base Gemma 4 E4B, no adapter (`frontend/fallback/reader.py`) | `frontend/experiments/escalation/lora/build_data.py`, `build_lock_data.py:366` (base rows unfiltered); LOGBOOK 9 Nov | Freeze without the fallback (v5's runs don't use it), or rebuild without template rows and retrain |
| A3 | **CuCom is synthetic and its generator is unnamed** ("synthetic user-agent conversations… LLM-based assistant", Apache-2.0, `github.com/vakyansh/cucom`). It is 119,460 of `gemma_v1`'s 386k train rows (31%), **20,205 of v5's 60,000 real rows**, and about a third of the 100k rule-moved rows: **≈53k of ≈216k tagger rows (≈25%)** *(verified 27 Nov by re-running the seeded `rows.py v1sub`)* | Grey zone: a closed generator would break §9. Closed 29 Nov: allowed, the dataset predates the PS release (Member A) | Same | Ask the judges or the dataset authors. Hedge with a no-CuCom arm: rows are already labelled, training takes about 35 min on an A100, and the sprint found volume past ~10k aligned rows doesn't matter. `L_final` has the same exposure |
| A4 | **The baseline edits Sarvam-M's output.** `clean_reply` cuts preambles and notes (164 of 519 test replies), but Appendix C says "unchanged" | Rule violation | `eval/runner/frontends.py` (`clean_reply`, `extract_completion`) | Frozen baseline = the decoded completion byte for byte; report the cleaned version only as an extra row. The mid-vs-now Sarvam-M rows are the cleaned outputs |
| A5 | **No clean controlled comparison for the trained component.** V2 vs v5 uses a Claude-tainted control. The PS asks to "remove your contribution or replace it with a simple alternative" | Rigour is capped at 1 without one | Last rules-only run: mid-term era | Rules-only span finder + renderer v5 against v5 tagger + renderer v5, same voice, Appendix A CIs |
| A6 | **Test split exposed** (§3) | Rigour and honesty | `docs/LOGBOOK.md` (tagger error analysis "reads the test split, so it chooses work") | Say so in the report; quote the hand-written and fresh sealed sets |
| A7 | **Robustness.** On renderer v5 with rules-only labels: `**₹1,20,000**` → "एक बीस शून्य शून्य शून्य"; `**₹2,500**` → "दो पाँच सौ"; `A-२०४` → "दो सौ चार"; ALL-CAPS Hindi spelled letter by letter *(verified 27 Nov)*. The tagger path was not run | Risks facts on other teams' text; "every output must work" | `docs/wrong_cases.md` WC-R1–R4 | One input sanitizer for our system and all controls, never the baseline: NFKC digits (`fold_native_digits` in `shared/preprocess.py`), strip markdown emphasis, bullets and newlines become sentence breaks, case-normalise all-caps runs. Ablation row |
| A8 | **Freeze bookkeeping.** No `freeze.txt`, no `data_manifest.csv`, no GPU-hour total; no one-command generator through the Part 2 voice with per-item seeds (`eval/runner/audio.py` seeds per batch of 8) | Deliverables, reproducibility | — | Build `generate`; write the manifest with every source's licence (CuCom, Tanglish, COMI, Sangraha, Naamapadam, MASSIVE, PHINC, Hinglish-TOP, CMU-DoG) and every training LLM |
| A9 | **Anonymity in `code.zip`** | Rule | Cluster home paths in job scripts (`GEMMA_SNAP=<cluster home>/…`), member names in docs | Scrub before zipping |

## 5. Before the freeze (in order)

Per the team's 27 Nov plan, the internal freeze is around Sun 29 Nov and the end-term is 4 Dec; older repo docs say 10 Dec.

1. **A1:** make `e2_v5_plus_v1` / `L_final` the runtime and job default.
2. **A2:** freeze without the fallback adapter.
3. **A4:** baseline exactly per Appendix C.
4. **A7:** input sanitizer, with ablation.
5. **A3:** closed 29 Nov: CuCom is allowed, the dataset predates the PS release (Member A). A1 and A2 are done (holy.sh defaults to final_v7 B_s4, no fallback adapter).
6. **A5:** rules-only control on renderer v5, through the same voice.
7. **A8:** the `generate` command (Part 2 voice, per-item seeds, output validator), `freeze.txt`, the data manifest, the GPU-hour total.
8. **A6, A9:** report wording and the `code.zip` scrub.

## 6. Sources

**Repo:**
- `docs/reports/tagger_v5_sprint.md`, `docs/reports/tagger_v6_goal2.md`, `docs/plans/frontend_v7_planner.md`
- `eval/experiments/midterm_vs_now/README.md`, `frontend/experiments/renderer_v5/README.md`
- `tagger/experiments/two_level/{build_data.py,train.py,arms.tsv,results/build_report.md}`, `dataset_generation/data/tagging_v5/{rows.py,write.py}`
- `dataset_generation/data/gemma_labels/clean.py`, `frontend/experiments/escalation/lora/{build_data.py,build_lock_data.py}`
- `eval/runner/frontends.py`, `eval/jobs/holy.sh`, `eval/experiments/mixed_reading_midterm/scored.json`
- `docs/LOGBOOK.md`

**Recounts (27 Nov):** the `gemma_v1` source counts and the reproduced v5 row selection, against the local copy `outputs/retrieval_research/source/data/gemma_v1.jsonl.gz` (the `outputs/` folder is ignored by git).

**External:** CuCom README, https://github.com/vakyansh/cucom.
