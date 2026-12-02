# frontend

How a tagged span is spoken. `renderer/` is the span renderer of the final system (after the final_v7 tagger, `tagger/v7.py`, and the planner); its rule book is in `renderer/rules/`. `planner/` decides the meaning of ambiguous spans (short forms, `5k` races, clock-shaped durations, model numbers, label repairs) before the renderer. `data/` holds every lookup table (one flat folder). `common/` holds shared code, including `common/reading/`, the reading library (tag parsers, verbalisers, rulebook, languages) used by the span renderer and the p3 scorer. `fallback/` is the LLM tail for spans the rules cannot read. `bridge/` is the older voice path (OmniVoice, `TTS_VOICE=omnivoice` only; `bridge/README.md`). Entry point: `frontend.renderer.pipeline.build_frontend` (the stages apart: `frontend.renderer.render.render`). Every environment switch is read in `settings.py`. Removed code (WFST, regex renderer, handoff): `docs/archive/README.md`.

Map: [docs/components/frontend.md](../docs/components/frontend.md). Checks: `pytest frontend`.

Opt-in research prototypes: `frontend/editor/` (numerical grouping and source-referenced editing), `frontend/retrieval/`; see `frontend/experiments/pronunciation_editor/README.md` for the matched augmentation/consistency experiment and its limits.
