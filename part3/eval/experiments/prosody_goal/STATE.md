# prosody_goal STATE (rewritten after every gate, job, result, decision)

Plan: `docs/plans/prosody_goal_run.md` (decisions §10). Rules: `README.md` here (amendments dated inside).
Clock start S0: **2026-11-27 15:15 IST**; stop new work 2026-11-28 13:15 (hour 22); box ends 2026-11-28 15:15. GPU cap 34 GPU-h.
Branch `research/prosody-goal` = origin/main 10db99d + merge of the run (`bcaacb9`); old branch `research/prosody-goal-pre`.

## Now (29 Nov ~10:20): NEXT BLOCK DONE (Member A: "the cluster is up, finish whatever is pending")
Probes N1-N4 run and reported (README N-1, LOGBOOK 29 Nov); B behind an off-by-default flag. Waiting for listener
scores on the E5 slow-voice pages, P7 and the N pages. GPU ~29.6 of 34.

## The cluster jobs (this run)
- **Second block: 208460 `pgoal_s5_hi` (2:30), 208461 `pgoal_s5_ta` (2:00); packs 208462 / 208463 afterok.**  code: `$W/prosody_goal/code` via `pgoal_sync.sh`
- done: 204730 (env fail), 204745 smoke, 204771 manifest, 204780/1/2 bench/pack/router, 204787 A1 smoke,
  204809 L3 removal (random) PASS, 204995-205001 E4 smokes (debug).
- done 204774/204775 full alignment (2:00 each, standard): 163/173 shards (10 left by deadline; resumable),
  ~157 h aligned; labels per set: see LOGBOOK / `p_align summary $W/prosody_goal/p_align/labels`.
- done 204804/204805 A1 ta/hi (standard, ~42 / 33 min): 998 / 874 clips complete. Pulling to outputs/prosody_goal/runs/.
- done 205052 P model smoke (end to end OK), 205054 L3 pilot_data smoke (OK; pilot slice 4.08 h: hi 2.41 ta 1.67).
- **205087 `pgoal_pm_feat` (1:00) -> 205088 `pgoal_pm_pre` (1:00, afterok)**: Track P featurize + pretrain.
- **205089 `pgoal_l3_pdata` (0:30) -> 205090 `pgoal_l3_pilot` (0:30, afterok)**: L3 pilot data + 500 steps.
- **205127 `pgoal_p_sa` debug**: SpeechArenaBench features for the filter check (OUT=$W/prosody_goal/p_align_sa).
- Next after pretrain: filter check -> finetune (UTTS=$W/prosody_goal/p_filter/finetune_utts.txt) -> evaluate (P5).
  After L3 pilot: MODE=removal ADAPTER=runs/pilot/checkpoint-500 -> MODE=pilot_eval.

## Results
- Part 2 audit: base OmniVoice sha256 `730839316de5…`, no adapter served.
- Twelfth line replication: Hindi StW331pkc holds 3/3 (confirmed twice); Tamil 1/3 -> `results/twelfth_replicate.md`.
- L3 removal mechanics PASS (random adapter, 20 replies bit-identical after unload).
- **E1/E2 (S1 gate): OPEN** after correcting two pause-share metrics' type tag to the README's "thresholded" (first
  reading closed; both kept): switch_pause_excess D1 tts hi 0.86 / ta 0.81 (control 0.50); unmarked_pause_rate D1
  tts ta 0.80; rushed_start_index D4 native hi 0.99. Nothing for D2/D5/D6. `results/e1_card_admission.md`.
- E4 smokes: nj/utmos/ridge/qwen/gemma produce rows; part4 crashes in member_d judge.py; wavlm 0 rows (fit split);
  both LLMs answer "B" in both orders on the pairs seen (position bias -> ties). Agent fixing.
- Alignment labels (agree share): rasa hi 136k (.76) ta 58k (.79); indictts hi 78k ta 42k; mucs 52k (12k switch);
  indicvoices(-r) hi 78k ta 49k; vaani hi 54k ta 29k (detector fails 66% there: no label, not a wrong one).
- **A1 (exploratory, 1 seed; `results/a1_{ta,hi}.md`)**: `speed=` is a lever. Slow Tamil voice S_11: unplanned
  pauses -1.23/reply [-1.60,-0.85], facts 0.000. Fast Hindi voice S_09: marks with a pause +0.34 [+0.17,+0.50],
  facts +0.02. Ellipsis / doubled comma add pauses but lose facts (hi fast ellipsis facts -0.35). E_ta (English in
  Tamil script) loses facts (-0.15) in both voices. L_none cuts slow-voice pauses -0.38 but facts -0.09.
  -> candidate for A4: speed chosen from the prompt rate; needs a declared test on unread replies.
- Filter P3-1 selection: pass ~90% of studio utts; fine-tune pool hi 20 h (9,956 utts), ta 14.2 h (7,101);
  `results/p_filter_report.json`; list at `$W/prosody_goal/p_filter/finetune_utts.txt`.
- **P5: Hindi PASS, Tamil FAIL** (`results/p5.json`, LOGBOOK). P replaces the rule in Hindi only; Tamil P = metric.
  Fine-tuned < pretrained; MLP > transformer on unmarked (reported).
- Filter check on rated arena clips: ok (+0.19 [+0.03, +0.35]) `results/p_filter_check.json`.
- L3 pilot adapter removal PASS (205344). **L3 pilot gate FAIL -> L3 STOPPED** (hi +0.05 [-0.02], ta +0.24 [+0.09];
  arm F hi +0.13 ta +0.33 reported). `results/l3_pilot_token_effect_*.json`. Frees S4's ~10 GPU-h.
- L1 fit 205980: usable (66,803 phrases, heard 0.98, frames coef +2.63 [1.84,3.44], held-out AUC 0.64, calibrated)
  -> `results/l1_fit_report.md`. First fit 205937 crashed (cache key bug, fixed).
- **L2 FAIL (dropped as declared)**: facts at ceiling; unplanned pauses -0.6 to -1.4 per reply in every voice
  (reported) `results/l2_hi.md`.
- **E4 partial** (`results/e4_admission_partial.md`): ridge_head admitted as "pause amount" (D1/D2 hi tts 0.96,
  comma control 0.91) and for D4 hi tts (0.89); UTMOSv2 blind (~0.5); Qwen B/B on 98% of pairs (no signal); WavLM
  head detects edits (null stretch 0.93), not admitted. nj (audiobox/indicmos) 206571 and part4 206572 re-sent.
- **P6 (Hindi): NOT DECIDED** (every voice underpowered on some criterion); facts non-inferior everywhere; unplanned
  -0.32..-1.13 in slow voices; marks with a pause -0.03..-0.05; +2.7 s per reply. `results/p6_hi.md`.
- **L1: FAIL both languages** (fewer pauses, facts lost; Part 2 speaker hi -0.15). `results/l1_{hi,ta}.md`.
- **E4 final** `results/e4_admission.md`: ridge head only; part4 not run (judge.py manifest-order assert).
- P inference done (205721). **205836 `pgoal_p6` (7:00) and 205837 `pgoal_l2` (1:00) running** (Hindi only).
- E4 blocked: laptop upload ~0.02 MB/s; rebuild the bench on the cluster (D1/D2/C/D3/D4 + gain/stretch nulls; no pyworld
  or ffmpeg there) if time allows; else E4 = smoke only, reported.
- P6 power -> Member A chose margin -0.05 (P6-1), v21+v22 = 120/lang.

## Rules declared in README
Common protocol; E1-E5; A1-A4; P1-P7; L1-L3; R1; twelfth line; S5. Amendments: v16->v21, reserved pools, P6-1,
P3-1 (filter thresholds), P5-1 (superseded), P2-1 (B by attribution), P5-2, L3-1, L3-2, E4-1.
Reply sets: v21+v22 P6, v18 L2, v19 L1, v20 L3, v17 sealed S5 (Tamil re-frozen under v5); A1 uses `cases_*_a1` (v5 copies).

## Decisions
- **Finish mode (Member A, 27 Nov ~22:50): finish the plan.** Let P6/L1/A4/E4 land, apply rules, run S5 only for paths
  that passed (smaller if none passed), build the PS-form pack, report by 13:15. D8 Vaani packs not built: Vaani-in-
  fine-tune reported untested.
- Subagents: Fable design/critic, Sonnet clear-spec.
- Old packs not found anywhere reachable (Member C's laptop); rebuild deferred, low priority.
- Router prompts: only 3/6 speakers per lang have a 15-25 s run; relax (concatenate across row groups) before A4.
- D7 morph not in the bench (E4-1).
- Local envs: `.venv` (numpy/scipy/librosa/pyworld), `.venv-l1` (renderer; pytest via PYTHONPATH=/tmp/pt),
  `.venv-omnivoice` (torch cpu; `uv run --active --no-project --with pytest --with pyarrow [--with peft]`).
- Bench locally: outputs/prosody_goal/bench/merged (40,396 wavs); E4 subset upload retried in background (b5rpzex1c).

## Subagents running
(none)

## Waiting for scores (Member A)
- `outputs/prosody_goal/packs/n/n_n{1,2,4}_{hi,ta}/*.html`, `n_n3_ta` (keys outputs/prosody_goal/private/key_n_*.json)
- `outputs/prosody_goal/packs/e5/e5_{hi,ta}_{1,2}.html` (E5 PS form; keys outputs/prosody_goal/private/key_e5_*.json)
- `outputs/prosody_goal/packs/p7_hi.html` (P7, 30 A/B items, Hindi, PP vs R; key outputs/prosody_goal/private/p7_hi_key.json)

## GPU-hours (standard queue, wall x GPUs; debug free)
alignment 2 x 2.0 = ~4.0 (charged walltime) ; A1 ~1.3 ; total ~5.3 / 34
