# Goal run: naturalness and pauses of the spoken reply (report)

Branch `research/prosody-goal` (origin/main `10db99d` + this run; merge `bcaacb9`). Plan `docs/plans/prosody_goal_run.md`
(decisions §10). Rules: `eval/experiments/prosody_goal/README.md`, every rule and amendment dated and committed before the
audio it judges. Live state: `STATE.md` beside it. Runs: `docs/LOGBOOK.md`. Result files: `eval/experiments/prosody_goal/results/`.
Box: 27 Nov 15:15 to 28 Nov 15:15 IST.

Two raters (one per language) have scored the Part 2 speaker's E5 pages (see Current best). Every other number below
is a measured acoustic effect, a recogniser's transcript or a model score.

## Current best

**Current best delivery (28 Nov 2026): B, the study's arrangement for each voice type.** For the Part 2 speaker,
the phrase plan (`Pj`, Tamil) or one call per sentence with short held silences (`S4X42p`, Hindi). For slow voices,
`StW331pkc` (Hindi; held on three sets of unread replies) or `HtW331` (Tamil). It is the only arrangement that fixed
dropped words, and both raters liked it best on the sealed replies (natural: Hindi 5 of 7 against 4 of 6 for the
current handoff; Tamil 3 of 7 against 2 of 7). Neither the learned pause plan nor the speed change should be used. One
rater per language, 7 replies, Part 2 speaker only, so treat this as direction, not proof. Nothing is a default:
B is opt-in through `frontend/handoff/` and the study's `infill.py`. Details: `docs/reports/prosody_goal.md`.

Listener scores so far: `eval/experiments/prosody_goal/results/e5_{hi,ta}_1_scores.md`.

## Answers to the five questions

| # | Question | Answer by its declared rule |
|---|---|---|
| 1 | Which automatic measures can be trusted | Card metrics admitted on the defect bench (TTS clips):<br>- **switch-pause excess**: AUC 0.86 hi / 0.81 ta; comma control 0.50, so it reacts to switch pauses, not pauses in general<br>- **unmarked-pause rate**: ta 0.80<br>- **rushed-start index**: native hi 0.99<br><br>Learned judges: only the team's **ridge head** is admitted. It admits as "pause amount" (D1/D2 0.96, but the comma control is 0.91) and for rushed starts (D4 0.89).<br><br>Not admitted:<br>- **UTMOSv2**: blind (about 0.5)<br>- **Audiobox**: below 0.5<br>- **IndicMOS**: the null edits move it<br>- **WavLM defect head**: detects the editing itself<br>- **Qwen pairwise**: answered "B" in both orders on 98% of pairs<br><br>Nothing admitted detects a **flat** reading, a pause **inside a number** specifically, or a **join step** |
| 2 | Audio layer, no training | **A1** (exploratory, one seed): **`speed=`** works.<br>- Slow Tamil voice at 1.1: −1.23 unplanned pauses per reply [−1.60, −0.85], no fact lost.<br>- Part 2 speaker (hi) at 0.9: marks with a pause +0.34 [+0.17, +0.50].<br>- Ellipsis, doubled comma and English in Tamil script all lose facts.<br><br>**A4 router** (28 Nov 14:05; `results/a4.md`): **Hindi FAIL, Tamil NOT TESTABLE**; not wired.<br>- Hindi: the slow arrangement HtW331 beats the fast plan on 8 of 9 held-out voices, including 5 of 6 native read voices. The threshold set on development voices sends nearly all of them to the fast path, so "always slow" beats any threshold.<br>- Tamil: most voices are "either"; only 2 held-out voices are clearly slow-labelled, under the 3 needed.<br>**A2 / A3**: not run |
| 3 | Learned pause predictor (Track P) | **P5: Hindi PASS, Tamil FAIL.**<br>**P6** (Hindi, real audio): **NOT DECIDED by the rule**, because every voice was underpowered at 120 replies on at least one criterion. Measured effects are below |
| 4 | Learned length model (L1) | **FAIL in both languages.** It removes slow-voice pauses but loses facts. Details below |
| 5 | Pause tokens (L3) | **No at 500 steps.** The adapter is additive and exactly removable: with it unloaded, output is bit-identical to Part 2's base on 20/20 replies, for both the random and the trained pilot adapter. But the token effect fails the pilot gate (hi +0.05, ta +0.24; needs ≥ 0.5 and a lower bound ≥ 0.3), so L3 stopped |

The study's twelfth line, owned by this run: **StW331pkc for slow Hindi voices is confirmed twice** (holds in 3 of 3
held-out voices on study v16, after 2 of 3 on v15). **Tamil did not replicate** (1 of 3).

## Recommendation (opt-in, nothing is a default)

- **Hindi slow voices:** StW331pkc (the study's arrangement, now confirmed twice).
- **Hindi Part 2 speaker:** the study's S4X42p stays.
- **Tamil:** HtW331 for slow voices, the phrase plan for the Part 2 speaker, as the study left them.

This run adds no new default path. Four candidates are each worth a listener's time before any of them is adopted:

1. The learned pause plan PP in Hindi (P6 below).
2. One P-placed break in long unmarked runs (L2).
3. `speed=` chosen from the prompt rate (A1).
4. For unknown Hindi voices, the slow arrangement HtW331 by default. The A4 audio favours it on 8 of 9 held-out voices; this was not a declared rule, so it is a candidate only.

The router selection function exists in `frontend/handoff/delivery.py` (`select_path`, `ROUTER_RULE = None`). It is off.

Under D3 (the safer assumption), waveform edits and regenerate chains count as forbidden. The phrase plan generates one call per phrase, with fixed silences and no choice between generations, so that reading does not cover it: it stays shippable. The team can overrule this reading.

## Track P in detail

- **Labels:** about 157 h of native speech were aligned by two aligners, giving about 575k labelled boundaries.
  - Aligner A is MMS; aligner B is Whisper cross-attention, scored by attribution (Amendment P2-1).
  - MUCS contributes 12k labels at language switches.
  - In Vaani, 66% of boundaries have no usable silence detector, so they carry no label.
- **Quality filter (P3-1):** about 90% of studio utterances pass. The filter check on 187 rated SpeechArenaBench clips is ok: pass rate in the top third minus the bottom third is +0.19 [+0.03, +0.35].
- **Fine-tune pool:** hi 20 h, ta 14.2 h. Vaani was not in the fine-tune; D8 was not scored, so Vaani-in-fine-tune is reported as untested.
- **P5, Hindi:**
  - marked accuracy vs the rule: +0.034 [+0.019, +0.051];
  - unmarked log-loss gain over the prior: +0.037 [+0.019, +0.054], and over the logistic: +0.035 (65 speakers);
  - at switches: +0.075 [+0.044, +0.112] (22 speakers).
- **P5, Tamil:**
  - marked: 0.000 [−0.032, +0.032];
  - unmarked over the prior: +0.020 [−0.007, +0.045];
  - switches: not measurable.
- **Model comparisons:** fine-tuning made P *worse* than pretraining alone (unmarked −0.021 hi, −0.027 ta), and the per-boundary MLP beat the transformer on unmarked boundaries (−0.015). Both are reported; neither was re-gated.
- **P6** (Hindi, `cases_hi_v21` + `v22`, 120 replies × 4 voices × 3 seeds, PP vs the rule plan R; `results/p6_hi.md`):

  | Voice | Facts PP − R | Unplanned pauses / reply PP − R | Marks with a pause PP − R | Generation s |
  |---|---|---|---|---|
  | Part 2 speaker | +0.007 [−0.001, +0.019] | 0.000 | −0.053 [−0.080, −0.030] | +2.7 |
  | v3_bn_male | −0.001 [−0.013, +0.011] | −0.32 [−0.44, −0.21] | −0.040 [−0.063, −0.020] | +2.8 |
  | v3_gu_female | +0.001 [−0.009, +0.012] | −1.13 [−1.36, −0.89] | −0.046 [−0.070, −0.025] | +2.7 |
  | v3_gu_male | −0.014 [−0.031, +0.001] | −0.57 [−0.70, −0.45] | −0.034 [−0.056, −0.015] | +2.6 |

  - **What this shows:** facts are non-inferior everywhere (−0.05 margin). Unplanned pauses fall in every slow voice, and first audio is unchanged or faster. PP cuts more phrases than R (6.4 against 3.5 per reply), which costs about 2.7 s more generation per reply.
  - **The cost:** marks with a pause fall by 0.03–0.05, below the −0.02 margin in two voices and touching it in a third. Under Amendment P6-2 those cells are labelled "underpowered: not gated", so the verdict is NOT DECIDED.
- **P7 disagreement pack: built** (28 Nov 12:41): `outputs/prosody_goal/packs/p7_hi.html` is one self-contained file
  with 30 blinded A/B items (PP against R, Part 2 speaker, Hindi): "Which version pauses in more natural places?". The key
  is apart, in `outputs/prosody_goal/private/p7_hi_key.json`. PP and R disagree at 10% of boundaries
  (`results/p7_disagreement.md`). **Waiting for Member A's scores.** Score with `p7_pack score <answers> <key>`.

## L1 and L2

- **L1** (`results/l1_{hi,ta}.md`; fit `results/l1_fit_report.md`): the fit is usable, with 66,803 development phrases, good calibration and held-out AUC 0.64. In the audio:
  - L against the floor arm F cuts unplanned pauses in every slow voice: hi −0.53 to −2.84 per reply, ta −1.1 to −6.4.
  - But it loses facts: Part 2 speaker hi −0.15 [−0.26, −0.07], also lower under Whisper; codes are lower in Hindi.
  - **FAIL in both languages.** It is the study's trade-off again: less time gives fewer pauses and fewer words.
- **L2** (Hindi, `results/l2_hi.md`): **FAIL by rule**, because facts were at ceiling and could not rise.
  - Unplanned pauses fell in every voice: Part 2 speaker 1.17 → 0.37, slow voices −0.62 to −1.40.
  - No fact was lost, and first audio came about 0.2 s earlier.

## Not finished, and the next command for each

The background watcher hung from about 01:00 to 12:20, so about 11 hours passed with every job finished and nothing new
started. These are the consequences:

- **S5 confirmation on sealed v17:** run in the second block (below).
- **E5 PS-form pack:** built in the second block (below).
- **E4 Part 4 judge:** `member_d/judge/judge.py` asserts its Whisper features are in manifest order, and the assertion still fails even with a sorted, one-language manifest. Not run.
- **D7** (Member D's morph operators) is not in the bench. A2, A3 and R1 were not run.
- **Old packs:** the study's 42 A/B packs and the written-form packs were not found on the cluster, the laptop or the team VM. They were not converted.
- **Alignment:** 10 of 173 shards were left unaligned at the deadline; the job can resume them.

## Costs

GPU, from the standard queue's wall time (debug runs are free, and failed runs are included):

| Work | GPU-h |
|---|---|
| Alignment (2 jobs, deadline-stopped) | about 3.5 |
| A1 | about 1.3 |
| Track P model | about 0.7 |
| L3 pilot data, pilot and eval | about 0.7 |
| P inference | about 0.05 |
| P6 (hit its 7 h walltime in the pitch stage) | about 7.0 |
| L2 | about 0.45 |
| E4 bench build, judges and reruns | about 2.3 |
| L1 fits, Hindi run and Tamil run | about 6.0 |
| A4 (two runs) | about 2.6 |
| **Total** | **about 25 of the 34 GPU-h cap** |

Generation cost per reply in Hindi: one call about 1.2–1.6 s, the rule plan R about 4.2–4.8 s, the P plan PP about 6.9–7.5 s, and L2's extra break about +1 s. First audio for both plans is about 0.9–1.1 s.

## Caveats

- Replies are model-written and no native speaker reviewed them.
- E1's pause-metric admission came out open only after a type tag was corrected following the first scoring. Both readings are kept (`results/e1_card_first_reading.md`, `results/e1_card_admission.md`).
- Native bench cells were mostly too small.
- MUCS speaker keys are tutorials, so speaker-disjointness cannot be verified for MUCS.
- No multiplicity correction is applied anywhere: every gate is a single declared test, and the gate counts are printed in each results file.

## Second block (28 Nov, approved by Member A): S5 and E5

**S5 on the sealed `cases_*_v17`** (30 replies × Part 2 speaker + 3 held-out slow voices × 3 seeds; arms fixed in README
S5-1 before any v17 audio; `results/s5_{hi,ta}.md`; F3 not run). **Nothing is confirmed under the per-language rule**
(the Part 2 speaker and at least 2 of 3 slow voices), so **no new path is wired**.

| | Part 2 speaker | Slow voices (hold / 3) | Note |
|---|---|---|---|
| Hindi B: S4X42p (Part 2), StW331pkc (slow) | fails criterion 2 (unplanned pauses +0.13 [+0.06, +0.23]); facts 78 vs 75 single, 81 vs 64 on long messages | **3 / 3** | StW331pkc for slow Hindi voices holds on a third set of unread replies |
| Hindi C1: PP | holds | 1 / 3 (criterion 3 in gu_female, criterion 5 in gu_male) | beats B on no criterion; +2.9 to +4.4 s generation per reply |
| Tamil B: Pj (Part 2), HtW331 (slow) | holds | 1 / 3 (criterion 5: fewer long-message facts) | |
| Tamil C1: B with speed 1.1 (slow) / 0.9 (Part 2) | fails criterion 2 (upper bound +0.156 against +0.15) | **2 / 3** | for slow voices it beats B: unplanned pauses −1.0 to −1.9 per reply, pauses inside facts −0.1 to −0.4, slightly faster generation |

What this supports, as measured effects only:
- For slow **Hindi** voices, StW331pkc now has three clean results.
- For slow **Tamil** voices, HtW331 at `speed=1.1` holds where HtW331 alone does not. It is the best-supported new candidate of this run, but only as a voice-class reading: the declared rule is per language, and under that rule it is not confirmed.

**E5 packs, built in the PS's own form** (Right language / Same person / Natural, plus reason ticks; the fact is typed before
the text is shown; each page is one offline HTML file; keys are kept apart):

| Page | What it holds |
|---|---|
| `outputs/prosody_goal/packs/e5/e5_hi_1.html` | Hindi, Part 2 speaker, 21 clips |
| `outputs/prosody_goal/packs/e5/e5_hi_2.html` | Hindi, slow voice |
| `outputs/prosody_goal/packs/e5/e5_ta_1.html` | Tamil, Part 2 speaker |
| `outputs/prosody_goal/packs/e5/e5_ta_2.html` | Tamil, slow voice |

Each language has 39 clips in all: arms A, B and C1 on the same replies. The keys are in `outputs/prosody_goal/private/key_e5_{hi,ta}.json`. Score with
`python -m eval.experiments.prosody_goal.e5_pack score <answers.json ...> <key>`.

**Waiting for Member A's scores:** the four E5 pages and the P7 pack. **Definition of done:** the report is written and the PS-form
pack is built. **No recommended path is behind a flag**, because nothing passed its confirmation. `select_path` exists, but it is off.
Still not run (outside the second block's scope): A2, A3, R1, the Part 4 judge, the old packs. GPU, second block: about 3.5;
total about 28.5 of 34.

## A2 and A3 (research-only under D3; run on CPU after S5, by Member A's choice)

These are never part of the recommended path: under D3 a waveform edit and a check-then-regenerate chain count as
forbidden. Both were run as measurements only.

- **A2 retimer** (`a2_retime.py`; `results/a2_{hi,ta}.md`): applied to the stored current-handoff clips of the study's
  `served_replicate` runs (held-out slow voices, study set v16), against HtW331 on the same replies.
  - Unplanned pauses per reply, retimed minus HtW331: Hindi −0.51 / −1.19 / −0.67; Tamil −1.84 / −2.24 / −2.21. The
    pause criterion holds in all six voices.
  - **Click criterion fails**: 3–7% of edits reach the clip's 99th-percentile spectral flux (for example, 21 of 307).
  - Facts heard after editing: **not run** (needs the recogniser on GPU).
- **A3 escalation ladder** (`a3_sim.py`; `results/a3_{hi,ta}.md`): simulated from stored runs, with one call followed by
  the plan on a recogniser miss.
  - Part 2 speaker: 20% of replies escalated in Hindi (facts 578 → 647 of 648, against 640 for always-plan) and 38% in
    Tamil (133 → 161 of 162, against 157).
  - Generation cost about 2.3–3.4 s per reply, against 4.4–4.5 s for the plan.
  - Slow voices: 1–22% escalated.
  - Cost: first audio is later than the plan (about 1.4–2.7 s against 0.9–1.2 s), because an escalated reply waits for the whole first call.

Final status of the plan's stages:
- **Done:** S0–S5, E1/E2/E4/E5, A1–A4, P1–P7, L1–L3.
- **Not run:** R1, the Part 4 judge (its code asserts manifest order), D7, and converting the old packs (they are only on Member C's laptop).
- **No path is behind a flag**, because nothing was confirmed on the sealed set.
- **Waiting for scores:** the E5 and P7 packs.

## Next block (29 Nov): probes from the listener findings

Declared in README N-1 before any audio. All four are exploratory: they report measured effects and a listening page
each, and nothing is adopted without a listener (`eval/experiments/prosody_goal/results/n{1,2,3,4}_*.md`).

- **N1 questions.** The voice reads `?` weakly. A question ends 0.6 to 0.9 semitones higher than the same text ending in
  a full stop (Hindi), but still below the clip's median pitch, so there is no rise. In Tamil there is no reliable
  difference. Doubling the `?` does not help. A real question rise needs something other than punctuation.
- **N2 readings.** "Double two" for repeated digits changes nothing measurable (codes were already heard). Writing long
  Tamil numbers as separate words is slightly worse.
- **N3 Tamil plan shape.** Cutting only at full stops loses facts and adds pauses. A 3-word minimum per phrase changes
  too few replies to measure. Pitch resets at joins are large: 3.8 semitones (Part 2 speaker), 9.4 (slow voice).
- **N4 prompt.** The enrollment-only prompt sounds closer to the speaker and hears more Tamil facts, but is flatter in
  Tamil. Whether it keeps the right accent is for the listeners.
- **Measures against ratings.** On the first 40 rated clips the card measures barely track the ratings; in Hindi,
  unmarked pauses and a rushed start point the right way (`results/metrics_vs_ratings.md`).
- **B behind a flag.** `frontend/handoff/delivery.py: choose_arrangement` maps a prompt's speed to B's arrangement for
  that voice type. It is off (`ARRANGEMENT_FLAG = False`) and nothing calls it by default.

Listening pages (one file each): `outputs/prosody_goal/packs/n/n_n1_hi/n_n1_hi.html`, `n_n1_ta`, `n_n2_hi`, `n_n2_ta`,
`n_n3_ta`, `n_n4_hi`, `n_n4_ta` (same pattern). Keys: `outputs/prosody_goal/private/key_n_*.json`.
