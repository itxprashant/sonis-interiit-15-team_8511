# 02 — Round-1 training: OmniVoice LoRA + soft prompts on cascade prompts; Seed-VC fine-tunes B-ws vs B-it

**Status: superseded** by the round-2 / round-3 trainings (later experiments) and by the final training code in
`src/training/`. Several pieces survive almost unchanged in the final training code: the data census and clip
selection, Higgs audio tokens, the pair builder, the OmniVoice adapter trainer (shared LoRA + per-language deep soft
prompts) and the Seed-VC trainer. The final Seed-VC is the B-ws arm (whisper-small content encoder), continued from
this round's checkpoint.

## What was tried

| Run | What | Data | Steps / time (1 A100) |
|---|---|---|---|
| A-full | OmniVoice + shared LoRA (r 32) + per-language deep soft prompts (32 tokens x 28 layers); prompts: native / mixed / cross-lingual clips converted into the target speaker's voice, plus real and plain | 1,100 h, 10.2k speakers (IndicVoices, IndicVoices-R, Kathbath, Vaani, IndicTTS-English, Svarah) | 40k x 16k tokens (~2 epochs), 10.8 h |
| A-cp0 (control) | same, but the prompts are the speaker's own real clips only | same | 40k, 10.8 h |
| B-ws | Seed-VC full fine-tune, whisper-small content encoder, cross-utterance references | 1,460 h, 13.7k speakers (adds untranscribed Vaani, LibriTTS-R 5 %) | 40k x 16 clips (~1 pass), ~22 h |
| B-it | same, indic-transcribe-flex content encoder (new 1024->512 input layer) | same | 40k, ~19.6 h |

A-cp0 is the controlled comparison for A-full: same model, data, targets, steps and seed; only the prompt differs
(real clips instead of converted native clips).

Pre-registered bar for A-full vs base OmniVoice (both with `pvc_mix` prompts): CER <= -0.005 with CI upper <= 0;
ECAPA to enrollment >= -0.01; ECAPA to native <= +0.02; MMS-LID P(target) >= 0.

## How it was run

`code/data/` census -> select_clips -> retranscribe -> build_prompts -> tokens -> make_pairs;
`code/omnivoice/train_adapters.py --config code/configs/a_full.json` (and `a_cp0.json`);
`code/seedvc/train_seedvc.py` with `b_ws.yml` / `b_it.yml`; evaluation `code/omnivoice/eval_omni.py`,
`code/seedvc/eval_seedvc.py`; eval set "v4" built by `code/eval/build_evalset.py build`; v4 table
`code/eval/cascade_table.py`; curves `code/train_curves.py`. Config paths are written as `${P2_WORK_DIR}/round1/...`.

Evaluation sets: v3 (120 Hindi / Tamil target items, 3 held-out speakers; only the 60 English-enrollment items are
PS-valid), the Seed-VC conversion set (real held-out recordings converted into other held-out voices, n = 102), and
the PS-conformant v4 set (12 held-out speakers enrolled in hi / ta / en x targets hi / ta / en x 10 sentences = 360
items). The round-1 trained cascade (A-full checkpoint-40000 + B-it) was later also scored on the 720-item v4b set
(v4 + 360 Bhojpuri items) together with the round-2 systems.

## Outcome

A-full did not pass its pre-registered bar on voice similarity; its per-language soft prompts grew strongly in norm, a
likely cause of the voice drift, so round 2 added prompt weight decay. The converted prompts did add nativeness over
real prompts (A-full vs A-cp0, MMS-LID P(target) +0.047 [+0.015, +0.083] on the PS-valid items), which is why every
later training round, including the final one, trains OmniVoice on converted-donor prompts. Seed-VC: B-ws keeps the
words, while B-it removes more of the source voice but loses words (English CER +0.195), so the B-ws line was
continued. **Not in the final pipeline as trained here** (the final models were retrained in later rounds).
