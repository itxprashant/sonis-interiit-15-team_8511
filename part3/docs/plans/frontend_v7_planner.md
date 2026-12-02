# Frontend v7: meaning first (planner), 2026-11-19

Goal (user, 19 Nov): adapt the frontend from scratch so it uses all the extra structure we now have: tagger v16 leaves
(TITLE / SHORT / SCORE), v6 attributes (`fem`, `as_number`, `by`), context, and the dev-R catalogue of meanings. The Member B-style
generate-and-repair loop is not part of this goal. It is in the backlog (§5).

## 1. What the baseline gets wrong

Measured on dev-R tune (923 rows, 1,245 planted items) at decode with the meaning verdict (`eval/scoring/devr_meaning.py`). The
regex frontend scores 81.0. Every meaning it misses is a decision about meaning, not a reading problem:

- **Short forms with several senses:** `Dr` (debit, Drive), `St.` (Street), `Dt.` (District), `min` (minimum, minutes). These score 0.
- **A number with a letter suffix:** `25m` minutes is read as metres; `5k` race is read as thousand. Both score 0.
- **Slash scores:** marks `8/10` are read `बटा` (26.9), and cricket `205/5` is read "by" (0).
- **Clock-shaped durations:** `2:15 ghante` is read as a clock, `दो बीस घंटे` (50.0).

The renderer reads each of these correctly once it is given an unambiguous written form. Probes: `25 min` -> पच्चीस मिनट;
`2 hours 15 minutes` -> दो घंटे पंद्रह मिनट / இரண்டு மணி நேரம் பதினைந்து நிமிடங்கள்; `5 km`; `205 पर 5`; `130 by 99`; `debit`.

## 2. Design

`frontend/planner/` (README there): plan -> rewrite -> regex render.

1. **Resolve the meaning per span.** Each decider (D7, D9, D12, D13) scores the meanings it knows from the leaf label, the
   attributes and the context cues. It acts only on a margin of at least 1 and only when the winner is not what the renderer
   already does.
2. **Rewrite the source.** The span is replaced by an unambiguous written form. Labels are rebuilt for it
   (`B-/I-<CLASS>.<lang>`, or a plain word label for a sense word), and per-word transliteration follows `src`.
3. **Render** with the unchanged regex renderer. If the planner made no decision, the output is byte-identical (tested).

Why rewrite the source instead of adding new reader code: the regex renderer's readers are tested and tuned, and AGENTS.md
forbids editing its 31-label markup or the route bridge in place. The planner is a second path in front of them.

## 3. Phases

| phase | content | gate |
|---|---|---|
| P1 (done 19 Nov) | rule deciders D7 D9 D12 D13, `plan` runner frontend, meaning verdict, golden tests | dev-R hold once, eval validation e2e once (B0, L_final) |
| P2 | learned sense resolver: Gemma writes about 200 contexts per (form, meaning) from the catalogue, open model only, and a small classifier on the tagger's MuRIL replaces the cue scores | dev-R hold; it must beat P1 on the forms it covers |
| P3 | further decisions: ORDINAL gender (D3) from the `fem` attribute plus agreement, ID digit-by-digit vs as a number (D6) from `as_number`, Tamil case-ending sandhi | dev-R hold |

## 4. Rules

- Tune only on dev-R `tune`. Read `hold` only at a phase gate. Eval validation is run once per phase; the eval test split is never touched.
- Cue lexicons are general domain words (bank statement, address, match report), never words copied from failing rows.
- The meaning verdict is the tuning metric. Strict and judge v2 are reported next to it, because many Gemma reading lists miss
  valid wordings (Tamil sandhi, `साढ़े`, `सवा`).

## 5. Backlog: actor-critic loop (Member B style)

`~/member_b` built a generator -> renderer -> critic -> repair loop. For us it would work like this: Gemma writes agent replies
around a catalogue meaning, the planner and renderer read them, a judge (Gemma 31B, xgrammar verdict) flags wrong meanings,
and a repair agent proposes a cue or a rule. Every proposal must pass dev-R tune and must not lose a span on the golden tests.
Prerequisites: P2's generated contexts (the same generator), and a held-out generator seed so the loop cannot fit its own critic.
Not started; it needs the user's go-ahead.
