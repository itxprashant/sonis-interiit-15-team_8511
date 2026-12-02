# Agentic rule-renderer builder: subsection for the report's next steps

A self-contained subsection (text + figure) describing the agentic pipeline that builds the per-tag rule renderer for a
new language, written for the Part 3 future-work / next-steps part. The report itself (`main.tex`, `sections/`) is not
changed; include this where wanted with

    \input{agentic_pipeline/agentic-renderer}

- `agentic-renderer.tex`: the subsection (Why, Idea, First result, Next), label `sec:agentic`.
- `fig-agentic.tex`: the figure, label `fig:agentic`, drawn with the report's own TikZ styles from `preamble.tex`
  (orange dashed = next step, not yet in a run).
- `preview.tex`: local preview in the report's layout, not part of the report:
  `latexmk -xelatex -outdir=build/agentic agentic_pipeline/preview.tex` (run from `docs/midterm`).

Numbers come from the blind Tamil-English run `ta_blind2` of the agentic harness (2026-11-12): 25 agent steps, $11.09,
264 active tests, 23 accepted findings; hidden agreement on unseen MONEY spans 94.1% (English readings) and 68.5% (Tamil);
red-team replays of MONEY round 2 (GLM-5.3 0 -> 3 P1 with the Appendix B prompt; DeepSeek 5 P1; 12 distinct together).
