# Prosody goal run: short summary

Full report: `docs/reports/prosody_goal.md`. Branch `research/prosody-goal`. Every rule was written before its audio
(`eval/experiments/prosody_goal/README.md`). Two raters (one per language) have scored the Part 2 speaker pages; every other number is a measured effect.

## Current best

**Current best delivery (28 Nov 2026): B, the study's arrangement for each voice type.** For the Part 2 speaker,
the phrase plan (`Pj`, Tamil) or one call per sentence with short held silences (`S4X42p`, Hindi). For slow voices,
`StW331pkc` (Hindi; held on three sets of unread replies) or `HtW331` (Tamil). It is the only arrangement that fixed
dropped words, and both raters liked it best on the sealed replies (natural: Hindi 5 of 7 against 4 of 6 for the
current handoff; Tamil 3 of 7 against 2 of 7). Neither the learned pause plan nor the speed change should be used. One
rater per language, 7 replies, Part 2 speaker only, so treat this as direction, not proof. Nothing is a default:
B is opt-in through `frontend/handoff/` and the study's `infill.py`. Details: `docs/reports/prosody_goal.md`.

## What was done, in order

1. **Setup (S0).** Branched from the study, then rebuilt on the latest `main` at your request. Recovered Member C's
   unpushed work from a cluster snapshot. Checked Part 2 serving: base OmniVoice, no adapter. Wrote fresh reply sets
   v17-v22 and the README rules; a critic attacked the rules and they were tightened.
2. **Study's open line.** Read his unread replication. StW331pkc, the arrangement for slow Hindi voices, held in 3 of 3
   voices, which makes it confirmed twice. Tamil did not replicate.
3. **Scoring (E1/E2).** Built about 40k deliberately damaged clips (inserted pauses, rushed start, flattened pitch,
   ...) to see which automatic measures notice the damage.
   - Admitted: pause at a language switch (AUC 0.81-0.86) and rushed start (0.99).
   - Nothing detects a flat reading.
4. **Learned judges (E4).** Only the team's ridge head is useful, and only as a measure of pause amount. UTMOSv2,
   Audiobox, IndicMOS and a WavLM head fail. Qwen answered "B" in both orders 98% of the time.
5. **Track P, the learned pause predictor.** Aligned about 157 h of native speech with two aligners (a bug in the second
   aligner was found and fixed), filtered for good speech, and trained a 2-layer transformer.
   - P5: passes in Hindi, fails in Tamil.
   - P6, Hindi audio: not decided at 120 replies. No facts lost; stray pauses down 0.3-1.1 per reply in slow voices.
6. **A1 probe.** `speed=` is a lever: slow Tamil voice at 1.1 gives 1.2 fewer stray pauses per reply with no fact lost.
   Punctuation tricks lose facts.
7. **L3, pause tokens via a LoRA adapter.** The adapter is removable bit-exactly, but after 500 steps the tokens barely
   move pauses, so it stopped at its gate.
8. **L1, learned length.** Fails: it cuts pauses but loses facts.
9. **L2, one extra break in long unmarked runs.** Fails its rule because facts were already at ceiling. Stray pauses
   still fell in every voice.
10. **A4 router.** Hindi fails: the slow path was better on 8 of 9 held-out voices. Tamil not testable.
11. **Second block, S5 on the sealed v17 replies.** Nothing confirmed for a whole language.
    - Slow Hindi voices: StW331pkc holds again (third time).
    - Slow Tamil voices: HtW331 with `speed=1.1` holds in 2 of 3 and beats HtW331 alone.
12. **A2/A3 (research-only).**
    - A2, retimer: removes more pauses than HtW331, but some edits click.
    - A3, regenerate on a fact miss: Part 2 speaker facts go 578 to 647 of 648 in Hindi, at about half the plan's time.

**Not run:** R1, the Part 4 judge, D7, and converting the old packs (they are on Member C's laptop). No path is behind a
flag, because nothing was confirmed. GPU used: about 28.5 of 34 h. A watcher hung overnight and cost about 11 hours.

## Listening pages to score (one offline file each; answers export as JSON)

- `/path/to/rime/outputs/prosody_goal/packs/e5/e5_hi_1.html`: Hindi, Part 2 speaker, PS yes/no form
- `/path/to/rime/outputs/prosody_goal/packs/e5/e5_hi_2.html`: Hindi, slow voice
- `/path/to/rime/outputs/prosody_goal/packs/e5/e5_ta_1.html`: Tamil, Part 2 speaker
- `/path/to/rime/outputs/prosody_goal/packs/e5/e5_ta_2.html`: Tamil, slow voice
- `/path/to/rime/outputs/prosody_goal/packs/p7_hi.html`: Hindi A/B, learned pauses against the rule

The keys are in `/path/to/rime/outputs/prosody_goal/private/`. Do not open them before scoring.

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
