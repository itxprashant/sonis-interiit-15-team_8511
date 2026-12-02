# Maintaining the repo

Rules that keep the structure legible. If a change does not fit them, change the rules here in the same commit.

## Where does new code go?

1. Does it fetch, assemble, clean or generate a dataset? → that component's `data/` (script **and** output location). Eval sets are the exception that proves the rule: they live in `eval/data/` with their generator in `eval/generator/`.
2. Does it score something? → `eval/scoring/` (the judging code) or `eval/runner/` (the benchmark). A component's own check lives in its `tests/`.
3. Is it used by two or more components and has no model, dataset or score of its own? → `shared/`.
4. Is it a one-off run that answers a question (bake-off, ablation, probe)? → `<component>/experiments/<name>/` (see `docs/experiments.md`); promote the winner into the component.
5. Otherwise it belongs to the component that owns the decision: *what a span is* → `tagger/`, *how it is spoken* → `frontend/`, *how we judge it* → `eval/`, *where training text comes from* → `dataset_generation/`.

Import direction is in `docs/architecture.md` and enforced by `shared/tests/test_layering.py`.

## Naming

- Names say what a thing does: `xlit_rerank.py`, `short_forms.py`, `appendix_a.py`; not `utils`, `v2`, `final`, `new`.
- Folder names are import names. A new top-level package must be added to `[tool.setuptools.packages.find] include` in `pyproject.toml`.
- **Never name a folder or module after a PyPI package.** `regex_based` (the old renderer folder) was not called `regex` (removed 2026-11-29) because transformers imports the PyPI `regex`; a folder of that name on `sys.path` breaks it. Run code with `python -m package.module` from the repo root (never `cd` into a package and run a script), and write `from eval...`, never a bare `import eval`.
- A folder name with a size/count in it (`token_gold_425`) records the eval set; renaming it is a data change.

## Data

- Every dataset has one home: `<component>/data/`. Paths are constants in `shared/paths.py`; no `"data/..."` strings in code.
- Tracked: scripts, specs, small frozen sets (`eval/data/clean`, `token_gold_425/gold/`). Ignored: bulk (`tagging_pool/`, raw dumps, `exp.jsonl`). When you add a bulk output, add it to `.gitignore` in the same commit.
- A release of an eval set is frozen once published: `raw/` and `raw_balance/` are never edited; `clean/` is rebuilt by `python -m eval.curation.clean` from them plus reviews, patches and rules, never hand-edited.
- Seeds are **4**. New randomness goes through `shared.rng.rng_for`. JSONL is written with `ensure_ascii=False, sort_keys=True`.
- Run artefacts that are not datasets (model outputs, reports, wavs) go to `outputs/<component>/` (ignored).

## Tests

```
pytest                                          # everything, one command
```
Run it before committing. CI-less repo: the commit is the gate. `shared/tests/` also guards the layout: import direction and
that every path named in the current docs exists.

When you move code, check that the renderer produces the same text on every row of `eval/data/clean` before and after
(`FAKE=1`, then `python -m eval.runner.bench` with `items`, `tag`, `xlit decode`, `run spans decode`, as in `README.md`).

## Docs

- One screen for `AGENTS.md`; the picture in `README.md`; depth in `docs/components/<component>.md`. Code is the source of truth: when a doc and the code disagree, fix the doc in the same change.
- Adding a package, data product, seed, split or CLI → update the owning component README, `docs/components/<component>.md` and the `AGENTS.md` layout in the same commit.
- A finished experiment appends `docs/LOGBOOK.md` (new entry on top; never rewrite old entries). A result that describes the current system goes in `docs/results.md`, keyed to that LOGBOOK heading; when a new run replaces it, change it there. Overviews, component maps and READMEs describe what the code does and point to `docs/results.md` for how well; an experiment's own README keeps its numbers.
- A doc that describes the current system carries no dates and no "open work" list: the LOGBOOK holds when, `docs/wrong_cases.md` holds open misses, `docs/plans/` holds open work.
- Where a doc goes (index: `docs/README.md`): component maps in `docs/components/`, the cluster in `docs/cluster/`, plans in `docs/plans/`, reports in `docs/reports/`, research notes in `docs/research/` (`editor/` for the opt-in editor and retrieval research, `literature/` for sources), the problem statement and evaluation rules in `docs/reference/`. A component map holds the default system; notes and commands for opt-in research go in `docs/research/`, with a one-line pointer from the map.
- When a plan is finished or a doc stops describing the current system, move it to the same subfolder of `docs/archive/` with `git mv`, add a line with the reason to `docs/archive/README.md`, and rewrite the paths that point to it. Keep it out of the archive while current code or a current doc cites it as the design record.
- History files (`LOGBOOK`, `reports/`, `plans/`, `research/`, `archive/`) keep the names of their day. `docs/archive/README.md` maps old paths to new ones.

## Stale code

Delete it; git has it. Signs: hard-coded machine paths (`/home/...`, `/Users/...`), scripts that read files nobody can regenerate, a second copy of a library, generated files committed next to their generator, notebooks without their sources.
When something is removed on purpose, add it to `docs/archive/README.md` with the commit that still has it. The restructure of 2026-11-05 is at tag `pre-restructure`.
