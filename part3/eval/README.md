# eval

The Part 3 eval sets, how they are built (`generator/`), cleaned and reviewed (`curation/`), judged (`scoring/`) and run against every
system (`runner/`). Data in `data/`; `clean/` is the current set. Map: [docs/components/eval.md](../docs/components/eval.md). Running the benchmark on the cluster:
[RUNBOOK.md](RUNBOOK.md). Tests: `pytest eval`.

Opt-in research diagnostics (`experiments/pronunciation_editor/`, `experiments/retrieval_research/`) are not part of the benchmark:
[docs/research/editor/eval_commands.md](../docs/research/editor/eval_commands.md).
