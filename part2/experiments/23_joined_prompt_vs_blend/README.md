# 23 -- Prompt for the final OmniVoice call: guidance blend vs joined prompt (cut / uncut), and Seed-VC prompt alone

**In the final pipeline: the CUT JOINED prompt** = processed enrollment part (<= 7.5 s) + 0.3 s + Seed-VC-converted donor
part (<= 7.5 s), each cut at a word with whisper-large-v3 word timestamps; plain OmniVoice generation (32 steps, denoise)
per long-text chunk. Final module: the joined-prompt step of the inference package (`src/inference/`, from
`code/joined_prompt.py`: Words, cut_part, GAP). The guidance blend, the uncut joined prompt and the converted-donor-alone
prompt are not in the final pipeline.

## Background
Round 2 switched from a joined prompt to a blend at decoding time (enrollment alone and converted donor alone as two
prompts, combined as separate classifier-free guidance; the earlier blend-vs-join comparisons are in the round-2 /
codebook experiment folders). On 2026-11-30 the joined prompt was revisited for the final pipeline.

## What was tried (2026-11-30)
1. **Uncut joined prompt** (enrollment + 0.3 s + all converted donor clips): 17-32 s long, over OmniVoice's 20 s prompt
   warning. Not used.
2. **Cut joined prompt** (round-1 recipe, each part <= 7.5 s at a word; a part already <= 7.5 s keeps its transcript, a
   longer one takes Whisper's words up to the cut; the cut falls half-way into the following pause).
   - On the six round-3 models at 25k steps (gold long sentences): joined mean digit recall 0.918 vs guidance 0.904
     (means over the 6 runs; no single run's difference is significant), so the joined prompt reads the long agent
     sentences at least as well.
   - Listening: at 15:35 / 16:05 the team kept the blend; at 23:05, after listening to the step-0 folders, the team chose
     the joined prompt for the final pipeline.
   - v4b measurement (old round-2 weights, denoised enrollment + joined prompt vs the blend system on the original
     enrollment): predicted MOS (UTMOSv2) was higher for Bhojpuri and Tamil, while the automatic speaker-similarity
     measures favoured the blend system. This comparison mixes two changes (denoising + prompt); the two separating
     ablations were not run. The team chose the joined prompt by listening.
3. **Seed-VC prompt alone ("Seed-VC direct")**: the converted donor alone as OmniVoice's prompt, no enrollment, no blend,
   plain silence joins (`code/direct_listen.py`, 3 + 3 longest gold sentences x 4 enrollees). Listening only, no
   measures; not chosen.

## Files
`code/joined_prompt.py` (the cut, as run), `code/stage_c_joined.py` (the joined-prompt generation + scoring used for the
final-pipeline evaluation, as run), `code/direct_listen.py`.
