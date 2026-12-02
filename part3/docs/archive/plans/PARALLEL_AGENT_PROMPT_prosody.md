# Research assignment: make normalized Tamil-English and Hindi-English replies sound fluent

**Copy this entire file into the other agent's session.** You are the owner of a
new, parallel Part 3 speech-delivery study. The user reports that when Part 2
reads Part 3's normalized text, the pace and gaps around numbers and facts are
terrible and punctuation is not respected. Find the cause, implement an opt-in
remedy, run matched GPU experiments on the cluster, and document what actually
improves. Start with Tamil-English, then check Hindi-English. Work autonomously
through diagnosis, first audio, a controlled comparison and a listening pack;
do not stop at a literature review or a plan.

## Why this is a separate study

Track 1 Part 3 is the lead. The primary agent is studying **which fact and
reading to choose**: a practical MuRIL tagger with rule readers; a separate
experimental frozen Sarvam-M backbone, trained legal-edit head and role
pointer. The strong text head had **155/192** correct on authored
Tamil constructions versus **131/192** for its initial wide head. The completed
role pointer got **134/192**, gaining identifiers but losing more quantities;
the earlier head stays the text reference. These counts are **not**
audio accuracy. The literal role locator covers **0/361** distinct raw
Tamil-English validation replies; do not build a production prosody system
depending on that locator. You own **how a fixed, correct reading is spoken**.
Start with a deterministic, accepted factual reading; use the same words in
matched audio arms. You do not need to wait for or retrain the primary model.

The Part 3 rubric in the parent `docs/ps.md`, §4.6, gives **3/5** for facts
and names and **2/5** for mixed-language reading. A listener passes a reply
only if language, same speaker, and fluent bilingual delivery all pass; the
rubric explicitly mentions unnatural pauses at switches, misplaced stress and
flat reading. Part 2's separate 0.75-point naturalness CMOS is a different
measure. Do not convert silence statistics, ASR, or an automatic MOS score
into either official score.

## Workspace: work independently

- Parent checkout: `/path/to/parent`. Nested Git
  repo: `/path/to/rime`. Read its
  `AGENTS.md`, `docs/architecture.md`, `docs/maintaining.md`, `docs/cluster.md`.
  The parent has unrelated user changes. Use it as a **read-only reference**.
- Take a separate worktree/branch from the known-good nested commit
  `5ee1280` (or an explicitly recorded later clean baseline). Example from
  the nested repo, first checking `git worktree list` and existing branches:
  `git worktree add -b research/part3-audio-prosody ../../part3-audio-prosody 5ee1280`.
  This creates a worktree outside both active checkouts; never change branches in the primary checkout.
  If an audio worktree already exists, inspect and resume it. Record the exact
  base SHA. Keep audio code, docs and artifacts in your branch/worktree.
- Use a dedicated local output root such as `outputs/prosody_research/` in
  your worktree, an independent ledger/lock, and named runs `prosody_ta_*` /
  `prosody_hi_*`. On the cluster use a separate owned subdirectory under
  `/path/to/workdir/member_a/`, for example
  `member_c_part3_prosody/`. Prior project models, prompts and logs may be
  verified and referenced read-only. The primary ledger in
  `part-3/outputs/retrieval_research/campaign.json`, the `editor_*` jobs
  (including **190687**), branch, checkpoints and collectors belong to the
  primary agent. Do not submit, cancel or resume those jobs; do not write
  their ledger, output roots, review sheets, or checked-out files.
- On your branch maintain your own evidence and append your experiment
  entries to its logbook. At handoff provide the branch, commits and paths
  for integration. No changes to production defaults or other people's jobs.

## Read these sources first

Paths below are relative to the **nested** repo unless marked **parent**. The
primary checkout also contains the older ignored artifacts if your new worktree
does not. Use file digests and stable paths rather than copying whole runs.

| Question | Where to look |
|---|---|
| What was already measured and what remains open? | `docs/research/tamil_audio_delivery_handoff.md`, `docs/research/part3_research_checkpoint_2026_11_18.md`, `docs/frontend.md`, `docs/eval.md`. The 60 earlier MONEY clips were isolated alternatives with **zero listener ratings**. Their immutable inputs, audio and raw ASR are in the primary `outputs/retrieval_research/runs/audio_money_full_01/out/`. |
| What string leaves Part 3? | `frontend/regex_based/pipeline.py` (`Frontend.speak`, `detag`), `frontend/regex_based/render.py`, `frontend/regex_based/route.py`, `eval/runner/frontends.py`. Trace source characters through tagging, expansion, language-tag removal, and whitespace collapse. Keep the original separator before and after facts. |
| What does the benchmark actually synthesize? | `eval/runner/audio.py`, `eval/runner/config.py`, `eval/runner/ref_voices/README.md`, `eval/experiments/retrieval_research/audio_probe.py`. The Part 3 benchmark uses reference voices from FLEURS. Its usual cache key includes pair and text only, so **do not reuse it across changed voices, punctuation handling, seeds, chunking or model settings**. |
| What is the actual Part 2 system? | **Parent** `docs/part2_progress.md` §5, `docs/part2_cascade_architecture.md` §§7–7.10, `docs/part2_cascade_improvements.md`, `p2-cloning.tex`, `OMNIVOICE_EXPERIMENTS.md`. The documented base uses frozen OmniVoice and the prompt-side `pvc_mix` cascade: real enrollment + 0.3 s + converted native reference; check the actual current serving path and whether verify/reseed is enabled. The 0.3 s is in the **prompt**, not a measured output gap. |
| Which scripts and artifacts can reproduce the real speaker? | **Parent** `tools/part2_cascade/cluster/verify_sweep.py` (`prompts_for`, `pvc_prompts.json`), `member_k_pvc.py`, `env.sh`, and the actual Part 2 run manifests. Record prompt audio/transcript and model hashes, enrollment provenance and authorization. Older scripts hard-code a different writable `member_c/` tree: read them, then direct caches/logs/output to **your own** `member_a/` sandbox. |

Older Part 2 work found speaker/prompt-dependent rate changes; globally forcing
the zero-shot duration led to **12 badly garbled outputs** in its `mixdur`
comparison. An earlier OmniVoice experiment measured long-text chunking
**latency**, not its effect on listening quality. Reuse that evidence; do not
assume a globally slower voice, more commas, or more silence is better.

## Research loop and concrete experiments

1. **Reproduce and locate the loss.** Use project-provided failing examples if
   available. Otherwise author fresh development replies, beginning with 4–8
   Tamil-English cases. Each record needs raw input, exact current normalized
   text, protected fact words and source boundaries, intended clause/switch
   boundaries and final punctuation. Include money with decimal and crore,
   a leading-zero ID/phone, date/time, facts mid-clause and at a true boundary,
   a comma/list, a question versus statement, a language switch with no
   expected break, and matched no-fact controls. A decimal point, thousands
   comma, date separator or spelled ID is not an independent clause break.
   Trace each stage **with the same surface**: raw → tagged → detagged →
   generator preprocessing/tokenization → actual internal chunks → waveform.
   An unchanged character string can still be rechunked in the model.
2. **Bind the backend before any claim.** Reconstruct the current Part 2
   voice/prompt mode on an allocated node. Verify the supported OmniVoice
   options against the installed offline version: normalization, duration,
   chunk thresholds, silence joins, style/speed. Log actual effective
   settings and chunks; don’t invent SSML or emit tags the model reads aloud.
   Compare the same authorized speaker and seed within a pair. Keep FLEURS
   as a separately labelled, reproducible control. If the actual Part 2
   prompt cannot be recovered, run FLEURS now, document exactly what is
   missing, and do not call it a reproduction of Part 2.
3. **Freeze a factorial comparison before hearing the new arms.** Use full
   replies, identical spoken fact words and fixed ordering/seed schedules.
   Start with (A) the actual current handoff, (B) punctuation removed from
   *external* boundaries as a negative sensitivity control, (C) only restore
   or canonically place *source* clause punctuation which the trace shows
   is lost/misplaced. Separately cross text policy with **actual default
   chunking vs verified disabled chunking** on a fixed set including texts
   long enough to trigger it. If the baseline already preserves punctuation
   or chunking does not fire, record a real null/control; don't count
   identical effective inputs or duplicate audio as independent wins.
4. **Test one targeted remedy after diagnosis.** Candidates: preserve a
   punctuation/phrase-boundary sidecar alongside normalized words; forbid
   chunks inside protected fact groups; retain a whole clause across a
   script switch; or use a bounded join only at a demonstrated sentence
   boundary. Compare to a strength-matched fixed rule. Preserve the exact
   normalized word/fact sequence, currency, scale, every leading zero,
   order of digit words and nearby nonfact text. Avoid inserting fillers,
   punctuation between each digit, switching voices at a language change,
   or stretching every reply to a single target duration. If the effect
   is in the prompt, run a matched prompt-only experiment instead of
   attributing the change to the frontend.
5. **Learned contribution only when justified.** If a simple remedy works
   on a development pilot, test a lightweight *pause/boundary-strength*
   predictor on **independent, aligned natural training audio**. Input:
   normalized word sequence, source punctuation, protected span boundaries,
   language switch and neighbouring context. Output: a boundary decision
   or duration class outside protected spans, never free-form fact edits.
   Compare no intervention, fixed rule, learned prediction and, where
   available, a reference-timing upper bound on the same backend and
   compute budget. Split by text family and voice, check license and
   alignment coverage, and do not train on held-out speakers or their
   synthesized evaluation outputs. If training data or a trustworthy backend control
   is absent, document that finding rather than labeling a heuristic learned.

## What to measure

- Keep untrimmed raw WAVs. Align words/facts with an **independently checked**
  local aligner; validate code-switch and number boundaries on a small subset
  before trusting it. Report unaligned/low-confidence counts by language and
  condition. Energy/VAD alone can find silence, not which word it belongs to.
  For paired clips report gaps **inside a fact**, before/after facts with and
  without intended punctuation, at ordinary boundaries, at language switches,
  and at actual generator joins; give counts, medians and upper tails. Report
  articulation rate excluding silence separately from total rate. Examine
  stress/pitch or question contours only where voicing and alignment support
  the measurement. Not every comma or question mark should create silence.
- Run ASR as a secondary check, and explicitly test the *heard* digits,
  currency/scale, date/time and omission/repetition errors. Raw transcripts,
  CER and speaker embeddings are diagnostics, not proofs of naturalness or
  factual preservation. Log first-pass versus reseeded outputs, generation
  latency/RTF and long-reply failures. One predeclared seed per item/voice
  for the primary comparison; no cherry-picked takes.
- Prepare a blinded A/B pack with randomized order, whole replies, reference
  text hidden for initial fluency judgments, downloadable audio, a private
  key, and separate questions for fluency, pause timing, speaker continuity
  and what fact was heard. Allow ties and flag unratable clips. Use paired
  per-reply/per-speaker contrasts, give effect sizes and intervals, and
  distinguish pilot from held-out voice/text results. No Hindi/Tamil reviewers
  were available at handoff. If that is unchanged, deliver the pack with
  **zero ratings** and claim only measured acoustic effects. Do not contact
  anyone or publish voices. Do not announce a naturalness improvement from
  an ASR/VAD gain alone.

## The cluster, reproducibility, deliverables

Read the cluster rules above. GPU hours are authorized without the old campaign
cap; still request a measured walltime and use one suitable GPU per initial
job. Use a smoke allocation, then standard per the cluster guide. Compute on
allocated nodes only; no model downloads on the cluster. The exposed SSH setup and
prior audio manifests identify the approved account, environments and offline
assets; never print or copy secrets. Configure **every** cache and log under
your workspace. Check the scheduler before retrying an interrupted submission.
Record code/archive hashes, batch IDs, resources, input/voice/model hashes, seeds,
versions, exact effective text, audio checksums and failures. No use of the
primary agent's sealed 600 natural test spans or official test voices for
development. Use approved development voices/fresh authored cases.

Deliver (a) a Markdown report with a source-traced example and the first stage
that changes it; (b) a runnable opt-in experiment and tests for protected facts
and source punctuation; (c) immutable JSONL/CSV results and paired audio files;
(d) a private blinded listening pack; (e) comparisons for the real Part 2
voice and FLEURS clearly separated, with a credible next action if inconclusive.
Promote nothing by default. Look at primary papers on TTS duration/prosodic
boundary prediction and alignment (e.g. FastSpeech 2, Montreal Forced Aligner)
for method choices, not as evidence for Tamil. Iterate by fixing the largest
reproducible failure, keeping the controls and a log of negative results.

**First milestone:** return the exact branch, verified frontend/backend/voice,
one matched playable Tamil A/B pair plus its trace, and the GPU job/manifest.
Then continue to the predeclared comparison. Do not wait for the primary
agent's Tamil text study.
