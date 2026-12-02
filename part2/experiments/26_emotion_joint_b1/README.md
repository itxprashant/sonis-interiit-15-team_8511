# 26 -- Emotion with "Joint B1" (a team member's emotion TTS): rejected

**In the final pipeline: no** (rejected by the team after listening on 2026-12-01: "not working well").

## What was tried (2026-11-30 / 12-01)
- An emotion tag per sentence from a router: Gemma-4-31B-it served with vLLM, one constrained token A/B/C/D =
  neutral / happy / angry / sad, the package's router prompt unchanged (`code/route_tags.py`).
- Generation with Joint B1 (a team member's OmniVoice-based emotion model, its `generate_from_text(mode="predicted")`)
  per long-text chunk, "tag + predictor" mode; a neutral tag is rendered by plain OmniVoice. Reference = the denoised
  enrollment with its exact transcript. Chunks, pauses and seeds exactly as the final pipeline (seed per chunk = item
  seed + i), then the same alignment + smooth join v4 (`code/b1_gen.py`, `code/assemble_b1.py`).
- Items (`code/make_items.py`, no Bhojpuri): (A) the 40 longest gold listening sentences (hi / ta) x their 4 enrollees =
  160; (B) 36 sentences written for this test (`code/sentences_emotion.json`; hi / ta / en, 3 per emotion per language)
  x 2 dev-set enrollees = 72. The final pipeline was generated for the same items for an A/B listening folder.
- The router code is not part of this submission; `code/` holds the team's driver scripts. The Joint B1 model code and
  its stage-2 export are in folder 31 (`code/joint/`; the export in S3), where emotion was continued on the shipped
  generator.

## Outcome
- Router: tagged the written emotion sentences with their intended emotion and most gold listening items (agent
  replies) as neutral.
- No automatic emotion measure was computed on the outputs. After listening, the team did not keep emotion in the final
  pipeline; the folder was archived.
- Related analysis: folder 27 (tone through an emotional donor). Continuation: folder 31 (an emotion LoRA, conditioner
  and planner trained on top of the shipped generator, starting from this Joint B1).
