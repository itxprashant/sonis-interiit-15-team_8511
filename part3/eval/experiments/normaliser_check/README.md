# normaliser_check: the final system on a list of reported misreadings

**Question.** For each misreading in the normaliser bug report of 30 Nov (`between 10 AM and 2 PM`, `2 से 5 बजे के बीच`,
`10 mins.`, `Nov`, `डॉ.`, `Rao's`, `seat B3`, `Ms.`, English-only replies, and their Tamil counterparts), is the fault the tagger's
labels or the span renderer's reading?

**What it runs.** The final system end to end (sanitizer, final_v7 tagger, IndicXlit + MuRIL, P1 planner, span renderer) on the
cases listed in `CASES` in `e2e.py`, one reply per case, with a pair hint or the script guess. For each case it records the words,
the tagger's labels and attributes, and the spoken text, so a wrong reading can be put on the tagger (wrong label) or on the
renderer (right label, wrong reading).

```bash
RESEARCH_MANIFEST=<json: {"models": {"xlit": <IndicXlit dir>, "muril": <MuRIL dir>}}> \
  python -m eval.experiments.normaliser_check.e2e --tagger <ckpt_<step>.pt> --out <dir>    # GPU (device cuda)
```

Writes `<dir>/e2e.json` (one row per case) and prints each row as it goes. It is a probe: no gate and no score. The fixes it led to
are in the renderer and the planner (`docs/LOGBOOK.md`, 30 Nov and 1 Dec entries; open cases in `docs/wrong_cases.md`).
