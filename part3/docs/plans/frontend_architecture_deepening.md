# Plan: deepen the frontend runtime and remove redundant work

Status (2026-12-02): done. WP1 and WP2 landed on 1 Dec (`6ad49570`), WP3 on 2 Dec (`frontend/common/scripts.py`, the rule book by provider); spoken text unchanged throughout (`docs/LOGBOOK.md` 1 and 2 Dec; speed: `eval/experiments/frontend_speed/`). Kept in `docs/plans/` as the design record AGENTS.md and that experiment cite. Based on a read-only audit of the active runtime path (`tagger/v7.py`, `frontend/renderer/`, `frontend/planner/`, `frontend/common/`, `frontend/fallback/`, and `eval/runner/`).

This plan covers the top three architectural deepenings from the audit, ordered by payoff and dependency. It also lists the documentation updates required as each work package lands.

## Rationale and ordering

Three problems currently slow down every batch run and increase maintenance cost across `frontend/`:

1. **Work package 1 (WP1): deepen `SpanFrontend` batching and cut redundant passes.** `SpanFrontend.batch` batches only `V7Tagger` and then runs transliteration, sense disambiguation, rule rendering, and fallback one reply at a time. On top of that, `render_tagging` renders every reply twice when fallback is enabled, and `SpanFrontend._render` runs transliteration and the fallback model a second time whenever `SenseRanker` picks a meaning.
2. **Work package 2 (WP2): unify the three MuRIL Masked-LM scorers into one deep module.** `frontend/common/xlit_rerank.py`, `frontend/planner/sense_mlm.py`, and `frontend/fallback/rerank.py` each implement MuRIL loading, tokenization, and pseudo-log-likelihood (PLL) loops independently. Because they do not share an implementation, `SenseRanker.score` projects full `[B, L, 197285]` vocabulary logits for every token position instead of gathering only the masked position before `model.cls`. That wastes roughly 50x compute and memory per call.
3. **Work package 3 (WP3): break the `common` and `renderer` import cycle and stop loading the legacy rulebook at runtime.** Five modules under `frontend/common/` import upward into `frontend/renderer/`. At the same time, `frontend/renderer/pipeline.py` and `frontend/common/reading/tokens.py` import `frontend.common.reading.languages`, which evaluates the discontinued regex Starlark rulebook at import time.

**Execution order.** Land **WP2 first** or alongside **WP1**, then land **WP3**. WP2 gives WP1 a single batched MuRIL scorer that serves both transliteration and short-form sense disambiguation across replies. WP1 delivers the largest end-to-end runtime speedup across live inference, `eval/runner/generate.py`, and the benchmark without changing spoken outputs. WP3 is a pure structural move with no model changes, so landing it last keeps diffs small and easy to bisect against the byte-identity gate.

Every work package must preserve the invariant from `docs/maintaining.md`: spoken text on every row of `eval/data/clean` must stay byte-identical before and after.

---

## WP2: unify the three MuRIL Masked-LM scorers into one deep module

### Problem

Three separate modules own identical MuRIL masked-LM scoring responsibilities, with different performance and maintenance bugs:

- `frontend/common/xlit_rerank.py` (`Transliterator._pll`, lines 77 to 116) sorts sequences by length into `budget=24000` token batches and gathers only the masked hidden state before calling `self.mlm.cls(h)`.
- `frontend/planner/sense_mlm.py` (`SenseRanker.score`, lines 111 to 142) runs fixed batches of 32 and calls `self.model(input_ids=ids, attention_mask=att).logits`, materializing `32 * L * 197285` floats to read a single token position per row. It also maintains its own loader and does not share the piece cache with `Transliterator`.
- `frontend/fallback/rerank.py` (`Reranker.pll`, lines 44 to 77) carries a third copy of the same PLL loop. No runtime frontend module imports it; only `spelling_ranker/train/train.py` (line 116) still uses it.

### Plan

1. **Create one deep scorer module** at `frontend/common/mlm_scorer.py` (`MaskedLMScorer`).
	- Give it a small interface: `MaskedLMScorer.load(name, device)` (or construct from an existing `(tok, model)` pair), plus `score_spans(requests, mode="bidirectional" | "l2r", budget=24000) -> list[float]`.
	- Keep one shared wordpiece cache (`_pieces`), length-sorted token-budget batching, `torch.inference_mode()`, and masked-position hidden-state gather (`model.bert(...) -> h[arange, pos] -> model.cls(h)`) inside this module.
	- Support both masking schemes behind the same seam: bidirectional PLL for `Transliterator` (mask token `q` while keeping other candidate subwords visible) and left-to-right PLL for `SenseRanker` (mask tokens `q..end`, matching Kauf & Ivanova 2023).
2. **Route `Transliterator` through `MaskedLMScorer`.**
	- Replace `Transliterator._pieces`, `Transliterator._pll`, and direct `AutoModelForMaskedLM` loading in `frontend/common/xlit_rerank.py` with a `MaskedLMScorer` instance exposed as `tl.scorer` (keeping `tl.tok` and `tl.mlm` properties if callers read them).
	- Add a batch method on `Transliterator` (`reply_batch(word_lists, need_lists)`) so WP1 can pass all replies' transliteration jobs to `MaskedLMScorer.score_spans` in one length-sorted pass.
3. **Route `SenseRanker` through `MaskedLMScorer`.**
	- Change `SenseRanker` in `frontend/planner/sense_mlm.py` to accept a `MaskedLMScorer` directly (and keep `SenseRanker.load(...)` as a convenience constructor).
	- Remove the `[B, L, vocab]` logits loop from `SenseRanker.score` and call `self.scorer.score_spans(..., mode="l2r")`.
	- Add `pick_batch(items)` so WP1 can score all unresolved short forms across a batch of replies in one GPU call.
4. **Update `spelling_ranker` and remove `frontend/fallback/rerank.py`.**
	- Point `spelling_ranker/train/train.py` (line 116) to `MaskedLMScorer` directly (or a small adapter inside `spelling_ranker/train/`).
	- Delete `frontend/fallback/rerank.py` and record the removal in `docs/archive/README.md`.

### Verification

- Run `pytest frontend/common/tests frontend/planner/tests frontend/renderer/tests`.
- Add a numerical equivalence test in `frontend/common/tests/test_mlm_scorer.py` verifying that `MaskedLMScorer` with `mode="l2r"` matches the previous `SenseRanker.score` output within `1e-4` on sample sentences, and that `mode="bidirectional"` matches `Transliterator._pll`.
- Measure `SenseRanker` latency per form on CPU and GPU before and after; record the delta in `docs/LOGBOOK.md`.

---

## WP1: deepen `SpanFrontend` batching and cut redundant passes

### Problem

Batch inference and evaluation currently lose parallelism and repeat work across four places:

1. **Double rule render on every reply when fallback is enabled.** `frontend/renderer/render.py:render_tagging` (lines 548 to 561) runs a full `probe = Renderer(...); probe.render()` pass to collect `probe.failed`, discards `probe`'s output even when `probe.failed` is empty (most replies), and then builds a second `Renderer` to render the entire reply again.
2. **Up to four renders plus duplicate transliteration and fallback calls when `SenseRanker` fires.** `frontend/renderer/pipeline.py:SpanFrontend._render` (lines 166 to 182) calls `self._read(...)` with `self.reader` attached before `SenseRanker.pick` runs. If `SenseRanker` rewrites a short form, `_render` calls `self._read(...)` a second time. That repeats `xlit_of` (another MuRIL PLL pass) and `self.reader` (another Gemma 4 E4B generation pass on the same failed spans).
3. **Serial per-reply GPU loops in batch paths.** `SpanFrontend.batch` (lines 197 to 202) batches only `_tag(...)` and then loops `_render(...)` one reply at a time. `eval/runner/prep.py:xlit_for` (lines 77 to 85) runs `LiveXlit.for_reply` one reply at a time across 1,698 replies. Inside `LiveXlit.for_reply` (lines 98 to 108), `name_translit` calls `IndicXlit` one name token at a time instead of batching all unique words and name parts together.
4. **Batch size 1 in `eval/runner/generate.py`.** Lines 403 to 408 call `fe(t["text"], t["pair"])` in a loop across the 50 pooled replies instead of calling `fe.batch(...)`, so even `V7Tagger` runs unbatched.

### Plan

1. **Eliminate the wasted probe pass in `frontend/renderer/render.py`.**
	- In `render_tagging`, capture `tagged = probe.render()` from the first `Renderer`.
	- If `reader is None` or `not probe.failed`, return `(tagged, probe.records)` directly without constructing a second `Renderer`.
	- Add a `run_fallback: bool = True` option (or keep `reader=None` during pass 1) so `SpanFrontend` can inspect rule outputs before invoking the fallback model.
2. **Reorder `SpanFrontend` so fallback runs once after sense disambiguation settles.**
	- Run pass 1 with `reader=None` (rules only) so `SenseRanker` checks `left_as_written` without triggering Gemma 4 E4B.
	- Cache the reply's `xlit` dict from pass 1. When `SenseRanker` picks a meaning for word `i`, reuse that `xlit` dict with `words[i] = None` instead of calling `xlit_of` a second time.
	- Re-run rule rendering only on replies where `SenseRanker` produced picks.
	- Run the fallback `reader` once on the final list of failed spans, then splice the escalated readings and re-render only those replies that had failed spans.
3. **Make the xlit seam batch-native.**
	- Add `for_batch(word_lists, label_lists, pairs, keys=None) -> list[dict]` to both `LiveXlit` and `StoredXlit` (with `for_reply` delegating to `for_batch` for a single item).
	- Inside `LiveXlit.for_batch`, collect every unique Roman native word and every unknown name part across the whole batch, run one `tl.candidates(all_words, lang)` call per language (filling `IndicXlit.nbest` at batch 128), and run `tl.reply_batch(...)` through `MaskedLMScorer` in one token-budget pass.
	- Point `eval/runner/prep.py:xlit_for` at `LiveXlit.for_batch`.
4. **Make `SpanFrontend.batch` stage-batched end to end.**
	- Inside `SpanFrontend.batch(raws, pairs, traces=None)`, execute stages in order across the batch:
		1. Sanitize all replies and resolve pairs.
		2. Batch-tag all non-empty replies via `self._tag(...)`.
		3. Batch-transliterate all replies via `self.xlit.for_batch(...)`.
		4. Run planner + pass-1 rule rendering (`reader=None`) across all replies.
		5. If `self.sense` is enabled, batch-score all `left_as_written` short-form candidates across all replies in one `SenseRanker.pick_batch(...)` call, then re-render only replies with picks.
		6. If `self.reader` is enabled, collect final failed spans across replies, run `self.reader` on them, and re-render only replies with fallback readings.
	- Implement `__call__` as a 1-item delegation to `batch` (or shared stage helpers) so single-reply and batch paths cannot drift.
5. **Switch `eval/runner/frontends.py` and `eval/runner/generate.py` to batch calls.**
	- Update `eval/runner/generate.py` (lines 403 to 408) to batch all `ours` tasks through `fe.batch(...)`.
	- Update `SpanRenderer.run` in `eval/runner/frontends.py` (lines 207 to 215) to use a batch rendering method on `SpanFrontend` (`render_items`) so `SenseRanker` batches across the eval set instead of running one reply at a time, while preserving per-reply error isolation and traces.
6. **Optional quick wins inside `tagger/v7.py` and `tagger/crf.py` (same PR or immediate follow-up).**
	- In `tagger/v7.py:predict` (lines 141 to 153), group `jobs` by `fam` and `leaf` so `net.leaf[fam]` and `net.sub[leaf]` run one batched forward per group instead of `V[s:s+1]` per span.
	- In `tagger/crf.py:CRF.decode` (lines 42 to 47), move `score` and `back` to CPU once before backtracking instead of triggering `B * T` CUDA synchronizations.

### Verification

- Run `pytest`.
- Verify single-reply and batch outputs match on every test fixture (`fe(r, p) == fe.batch([r], [p])[0]`), including cases where both `SenseRanker` and `Escalator` fire on the same reply.
- Verify byte-identical output on `eval/data/clean` using the `FAKE=1` benchmark check from `docs/maintaining.md` (`items`, `tag`, `xlit decode`, `run spans decode`, `run spans e2e`) and diffing traces against `HEAD`.
- Verify `fe.meta()` reports the same schema (`settings`, `fallback`, `sense`) and that `fallback.spans_sent` drops on replies where `SenseRanker` previously caused duplicate escalation.

---

## WP3: break the `common` and `renderer` import cycle and stop loading the legacy rulebook

### Problem

Two structural leaks complicate imports inside `frontend/`:

1. **Upward imports from `frontend/common/` into `frontend/renderer/`.** `frontend/renderer/` depends on `frontend/common/`, but five runtime modules in `frontend/common/` import back up into `frontend/renderer/`:
	- `frontend/common/sanitize.py:33` (`from frontend.renderer import scripts`)
	- `frontend/common/names.py:16` (`from frontend.renderer import scripts`)
	- `frontend/common/xlit_rerank.py:22` (`from frontend.renderer import scripts`)
	- `frontend/common/reading/tokens.py:15` (`from frontend.renderer import scripts`)
	- `frontend/common/short_forms.py:17,62` (`from frontend.renderer import scripts` and `from frontend.renderer.engine import engine`)
2. **Eager loading of the discontinued regex Starlark rulebook at runtime.** Two active runtime modules still import `frontend.common.reading.languages`:
	- `frontend/renderer/pipeline.py:31` imports it solely for `pair_of` (`languages.NATIVE`, `languages.DEFAULT_PAIR`, `languages.guess_native`).
	- `frontend/common/reading/tokens.py:14` (imported by `render.py` and `plain.py`) imports it for `languages.CODES` and `languages.script_of_char`, even though line 15 of the same file already imports `frontend.renderer.scripts`.
	Importing `frontend.common.reading.languages` executes `_ALL = tuple(_build(code) for code in rulebook().order)` at module load time, parsing and validating the entire legacy Starlark rulebook (`frontend/common/reading/rules/`).

### Plan

1. **Create one deep language-registry module under `frontend/common/scripts.py`** (or move `frontend/renderer/scripts.py` to `frontend/common/scripts.py`).
	- Own static Unicode script blocks (`SCRIPTS`, `ORDER`, `NATIVE`, `ANY`, `CODES`, `CODES_RE`, `block_of`, `script_of`, `is_native`), `DEFAULT_PAIR`, `of_pair`, `guess_native`, and `pair_of` here with zero dependency on `frontend.renderer` or `frontend.common.reading.languages`.
	- Keep rulebook-backed lookups (`registry`, `sentence_marks`, `mark_class`, `lex_rows`, `lex_alt`, `translit_langs`, `disagreements`) behind one clean provider hook registered by `frontend/renderer/book.py` (or loaded from the active book JSON directly without importing `Engine` or `render.py`).
2. **Switch `frontend/renderer/pipeline.py` and `frontend/common/reading/tokens.py` to `frontend/common/scripts.py`.**
	- Delete `from frontend.common.reading import languages` from both files.
	- In `tokens.py`, replace `languages.CODES` with `scripts.CODES` (or `scripts.registry()`) and `languages.script_of_char` with `scripts.block_of`.
	- In `pipeline.py`, import `pair_of` from `frontend/common/scripts.py`.
3. **Remove `frontend/common/short_forms.py`'s upward import of `frontend.renderer.engine`.**
	- `short_forms.py` calls `_engine().cue("short_cue", ...)` and `_engine().cue("sentence_continuer", ...)` (lines 66 and 113). Read those two lexicons through the rulebook-backed lexicon helper in `frontend/common/scripts.py` (or inject the cue predicate at the seam from `renderer/plain.py` and `renderer/render.py`).
4. **Update callers of `frontend.renderer.scripts` and leave no stale alias.**
	- Rewrite imports across `frontend/renderer/`, `frontend/planner/`, `frontend/common/`, and tests to `frontend.common.scripts`.
	- Delete `frontend/renderer/scripts.py` once all imports move.
5. **Enforce internal layering in `shared/tests/test_layering.py`.**
	- Add a test asserting that runtime files under `frontend/common/` never import `frontend.renderer`, `frontend.planner`, or `frontend.fallback`.
	- Add a runtime smoke test asserting that importing `frontend.renderer.pipeline` and `frontend.renderer.render` does **not** import `frontend.common.reading.languages` or `frontend.common.reading.rulebook` (check `sys.modules`).

### Verification

- Run `pytest` (including `shared/tests/test_layering.py` and `frontend/renderer/tests/`).
- Confirm `python -c "import sys, frontend.renderer.pipeline; assert 'frontend.common.reading.rulebook' not in sys.modules"` passes.
- Confirm `eval/scoring/p3.py` and `frontend/common/reading/tests/test_languages.py` still pass unchanged because `frontend/common/reading/languages/` remains intact for them.
- Run the `FAKE=1` `eval/data/clean` byte-identity diff check.

---

## Short plan for documentation updates

`docs/maintaining.md` requires updating the owning docs in the same commit that adds, moves, or deletes a module, and `shared/tests/test_docs_paths.py` fails if any backtick path in current docs points to a moved or deleted file. Apply the following doc updates alongside each work package:

### After WP2 (`MaskedLMScorer`)

- `docs/components/frontend.md`: add `common/mlm_scorer.py` under Layout (`common/`), update the Transliteration and Short-form meanings notes to reference the shared `MaskedLMScorer`, and remove any mention of `fallback/rerank.py`.
- `docs/components/fallback.md` and `frontend/fallback/README.md`: remove references to `frontend/fallback/rerank.py` if present.
- `docs/archive/README.md`: add one row noting the removal of `frontend/fallback/rerank.py` and its replacement `frontend/common/mlm_scorer.py`.
- `docs/LOGBOOK.md`: append a top entry with before and after `SenseRanker` latency numbers and verification results.

### After WP1 (`SpanFrontend` batching and pass collapse)

- `docs/components/frontend.md`: update the "Span renderer" and "Short-form meanings" sections to describe the single-pass rule render, the post-sense fallback order, and the batch-native `LiveXlit` and `SpanFrontend.batch` flow.
- `eval/runner/README.md`: note that `generate` batches `ours` through `fe.batch` and that `xlit` uses `LiveXlit.for_batch`.
- `docs/LOGBOOK.md`: append a top entry with batch throughput numbers (`xlit`, `spans@e2e`, `generate`), the `eval/data/clean` byte-identity check result, and any drop in duplicate fallback calls.

### After WP3 (`common` and `renderer` cycle removal)

- `docs/architecture.md`: add one bullet under "Import direction" documenting the internal `frontend/` rule (`common` does not import `renderer`, `planner`, or `fallback`) and noting that `common/reading/rulebook` is isolated to scoring and questionnaire code.
- `docs/components/frontend.md`: update Layout to list `common/scripts.py` in place of `renderer/scripts.py`.
- `AGENTS.md`: verify the one-screen Layout table still matches after moving `scripts.py` and adding `mlm_scorer.py`.
- `docs/README.md`: add `plans/frontend_architecture_deepening.md` under "Plans and reports" once work starts, and move it to `docs/archive/` once all three work packages are closed.
- Run `pytest shared/tests/test_docs_paths.py shared/tests/test_layering.py` after every doc update to guarantee zero broken paths.
