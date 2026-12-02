# dev-S: the sense resolver's test set (frontend v7 P2)

One row per ambiguous short form (Dr, St, Sec, 25m, 2/3, 4:30, 2-1, 5th ...) with its gold sense, for the P2 gate
(`docs/archive/plans/sense_resolver_p2.md`). The resolver, its generator (eval/generator/senses_probe.py), the sheet tool and eval/jobs/senses.sh were removed: branch `docs/audit` @ `b88b2bc`, list in `docs/archive/README.md`. The runtime meanings now come from rules and MuRIL (`frontend/planner/sense_mlm.py`). **v2, frozen 2026-11-22, before any resolver was scored on dev-S.**
Never tune on it: score it at a gate, with the arm fixed in advance.

| file | what |
|---|---|
| `rows.jsonl` | 5,536 rows: `id, family, sense, label, status (gold / contested), slice (gen / natural), writer, pair, text, start, end, surface, cue, domain, script` |
| `counts.md` | rows per family x sense x pair x status |
| `human.jsonl` | the team's blind answers, human gold, scored apart; not in the repo (the collect tool, eval/curation/sense_verify.py, was removed) |
| `handwritten.jsonl` | slot for team-written rows (empty); scored apart when it exists |

**v2 has no sarvam.** v1 (git history) used sarvam-m as a writer and as the blind checker of Qwen's rows; sarvam is a weak
reader (docs/LOGBOOK.md, the 17 Nov judge entry), so v1 was replaced before any resolver was scored on it.
- Writer: Qwen3.8-27B only (eval/generator/senses_probe.py, prompt and value streams `rng_for("senses_probe", ...)`, not the corpus's).
  The 2,048 original qwen rows plus a top-up (`topup_briefs`): every (sense, pair) cell under 25 gold got new briefs scaled by its
  yield, at most 50 (3,912 briefs, 117 cells).
- Label: a fresh blind Qwen call with the tuned reading prompt v1 (dataset_generation/data/senses/prompts.py, chosen on the human
  verification sheets' items) must give the brief's sense -> `gold`; otherwise `contested` (kept, scored apart).
- Natural slice: real sentences from gemma_v1 test splits, read blind by Gemma and Qwen (prompt v1); both must agree for `gold`.
- Dedupe against `eval/data/{clean,handwritten,devr}`. Built by eval/jobs/senses.sh JOB=reread_q, reread_g, topup_q.
- Gold 4,824 (generated 4,685 + natural 139; hi-en 1,780, ta-en 3,044); contested 712. Every sense x pair >= 16 gold
  (thinnest: cricket hi-en 16, station ta-en 18, minimum hi-en 21). No generated row is gold `keep` (unclear -> contested).
- Known weakness: the gold label is Qwen agreeing with Qwen (writer and reader are the same model, different calls). The human sheets
  (`outputs/senses/verify/devs.html`, 456 rows; its build tool was removed) measure how often that is wrong.
