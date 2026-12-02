# Frontend speed: before vs after the runtime deepening

**Question.** How long does the shipped text frontend take per reply (raw agent text in, spoken text out; no TTS, no ASR) before and
after the runtime deepening of 1 Dec (`docs/plans/frontend_architecture_deepening.md`: one MuRIL scorer, the renderer's probe reused,
the stage-batched `SpanFrontend`, the standard tag seam)? And does the change keep every spoken text byte-identical on the GPU?

**Inputs.** Every reply of the local sets `eval/data/{clean,devr,handwritten,hard,bhojpuri}/final.jsonl` (4,065) plus the final_v7
tagger's text sets on the cluster, passed as `--extra` (tokens joined by spaces): `synth_dev` (1,361) and `v5dev` (1,877), the tagger's
dev sets; `genfix` (5,815 Gemma-written agent replies) and `mine` (12,745 mined code-mixed sentences, mostly Tamil-English), from its
training pool (`$W/final_v7/data/`, `tagger/experiments/final_v7/`). 25,863 replies. Each reply is one row: `id` (a repeated id gets
`#2`, ...), `pair`, `text`, `source`. Order: shuffled once by `rng_for("frontend_speed", "order")` (seed 4); the last `--warmup`
replies of that order warm both trees up and are not measured. No quality is read here: the texts are compared only with each other.

**Arms.** Two copies of the code, synced to separate folders: *before* = `main` at `73faf419` (the deepening's base once main was
merged in), *after* = `6ad49570` (the deepening merged with it). The first smoke (job 233833) compared `38965528` with the unmerged
branch. `measure.py` starts one worker process per tree (`worker.py`, run with `PYTHONPATH=<tree>`, so each imports its own
`frontend`), both on the same GPU with the same models (`build_frontend` with the bench's `TAGGER_DIR`, `XLIT_DIR`, `MLM`, `ENCODER`,
`FB_LLM`; every `RIME_*` switch at its default). Each reply goes to both workers, one after the other, never at the same time; the
first worker alternates per reply, so clock drift, thermal state and the order inside a pair cancel out.

**What is measured.** `ms`: wall time of `fe(raw, pair)` (sanitize, tagger, transliteration, planner, span renderer, short-form
meanings, the Gemma fallback), `torch.cuda.synchronize()` on both sides, models loaded and warm. Caches stay as a running service keeps
them (rule books, IndicXlit n-best and word-piece caches, the fallback's prompt prefixes). `stages`: the same call split by timing
wrappers around the seams both trees have (`tagger.decode`, `xlit.for_reply` / `for_batch`, `sense.pick`, `reader.decide` / `read`);
they are diagnostics, the comparison is on `ms`. With `--batch N`, each tree then runs `fe.batch` over the whole set in chunks of `N`
(throughput, and whether batch texts equal single-call texts).

**Criterion.** Outputs: every measured reply's text equal between the trees (the after tree must not change outputs). Speed: the paired
per-reply difference (before - after) with a 95% bootstrap CI (10,000 resamples of replies, seed 4) on the mean, the median, p90 and p99,
and the ratio of mean latencies; overall, per pair and per source. A difference whose CI covers 0 is reported as no change.

## Run

```
python -m eval.experiments.frontend_speed.measure --tree before=$W/speed/before/rime --tree after=$W/speed/after/rime \
    --out $W/speed/run1 [--extra $W/final_v7/data/synth_dev.jsonl ...] [--limit N] [--batch 64]
python -m eval.experiments.frontend_speed.compare $W/speed/run1          # -> summary.json, summary.md
submit -v RUN_TAG=run1 eval/experiments/frontend_speed/job.sh             # standard queue, 1 A100 (LIMIT=200 + -q debug for the smoke)
submit -v RUN_TAG=run1,REUSE=1 eval/experiments/frontend_speed/job.sh     # after a failed batch step: keep rows.jsonl, redo the rest
```

A reply that raises is a row with an `error` (its time is not compared); `fe.batch` leaves such replies out (one raising reply would
take its whole batch down; `batch.json` lists them). `--reuse-single` (`REUSE=1`) keeps a finished `rows.jsonl` and runs the batch step
and the checks again.

Output (`--out`): `rows.jsonl` (one line per reply: `id`, `pair`, `source`, `chars`, `words`, per arm `ms`, `stages`, `out`), `meta.json`
(trees, synced shas, GPU, settings, each tree's `fe.meta()`), `batch.json` with `--batch`, then `summary.json` / `summary.md` from
`compare`. JSON is written with `ensure_ascii=False, sort_keys=True`. Test: `pytest eval/experiments/frontend_speed` (FAKE, CPU).

## Sense check

`sense_check.py` runs the frontend (fallback off: it only decides which forms reach the short-form ranker) over every reply and, at every
ranker call, scores the same items three ways: `ref` (a copy of the old full-logits loop), `new` (what ships: MuRIL's head on the masked
rows only, chunks of 32 in order) and `budget` (masked rows, length-sorted batches). Per call: bitwise-equal scores, the largest
difference, whether a pick differs, the closest margin to TAU. `new` must equal `ref` on every pick; `budget` ships only if it is
bitwise-equal too. Output `sense_check.json`; `job.sh` runs it after `compare` (`SENSE_CHECK=0` skips, `SENSE_LIMIT=N` caps).

## Tag check

`tag_check.py` tags every reply (sanitized, as the frontend does) twice with the after tree's final_v7 tagger: with the shipped heads
(`tagger.v7.span_heads`: the leaf and value heads on one span's row at a time, as before 1 Dec, the argmaxes read in one copy) and
with the candidate `batched_heads` (one call per family and per leaf over all its spans). Counts the replies whose `labels`, `attrs`,
`attr_p` or `conf` differ, at `--bs 64` (the bench's tag stage) and `--bs 1` (one `fe(raw)` call); a third, untimed pass runs both on
the same rows of every call and counts raw differences before `predict` rounds `attr_p` to 4 places (`raw`: leaf, value index,
probability bit for bit, largest gap). On the CPU a `Linear` over 50 rows and over 1 row differ by up to 5e-7 (value probabilities by
up to 2e-7), so batching is not exact by construction; the batched heads are not shipped (1 Dec). The check gives the evidence for
that choice. Output `tag_check_bs<bs>.json`; `job.sh` runs both (`TAG_CHECK=0` skips, `TAG_LIMIT` / `TAG_LIMIT1` cap; bs 1 defaults
to 3,000).

## Results (1-2 Dec)

Run 1: job 234866 (single calls) and job 235580 (`REUSE=1`: the batch step and both checks), one A100-SXM4-80GB on node B,
before `73faf419`, after `6ad49570`, the C3 tagger (`TAGGER_DIR`), every `RIME_*` switch at its default at those commits
(`RIME_SENSE` was `pair`; main has since made it `lora`). A/A floor: job 234867, before against itself, the first 5,000
replies of the same order, node C. Tables: `results/run1_summary.md`, `results/aa_summary.md`; checks: `results/checks.json`.
Logged: LOGBOOK 2 Dec "frontend_speed".

- **Outputs: identical.** 25,821 replies timed (25,863 less 40 warm-up and 2 that raise in both trees); 0 spoken texts differ.
  The batch step (`fe.batch`, chunks of 64) gives the same texts in both trees.
- **Speed, one reply at a time.** After is faster by 2.6 ms per reply on the mean [2.5, 2.9] (ratio 1.055 [1.051, 1.059]); the
  median paired gap is 2.3 ms [2.3, 2.3]; p50 26.0 -> 23.4 ms, p90 124.1 -> 121.3 ms, p99 271.8 -> 266.0 ms. Every pair and
  every source is faster (hi-en 2.6 ms, ta-en 2.7 ms; per source 1.0 to 4.6 ms; no CI covers 0).
- **A/A floor.** The same code in both slots reads 0.6 ms [0.5, 0.6] slower in the `before` slot (ratio 1.009). The gap is the
  worker slot, not the code. Taking the floor off, the deepening saves about 2.0 ms per reply (about 4%).
- **Where it comes from** (timing wrappers; diagnostics, each still carries the slot gap): tag 17.82 -> 17.36 ms, xlit 20.83 ->
  20.25 ms, fallback 7.65 -> 7.55 ms, sense 0.03 both. The other ~1.5 ms is outside the timed seams (planner and renderer: the
  probe is now reused). The fallback reader is consulted on 3,179 replies instead of all 25,821.
- **Batch of 64** (throughput; one pass per tree, before then after, not interleaved, so no CI): 34.8 -> 31.9 ms per reply
  (897 -> 825 s for 25,821 replies). In both trees the same 57 replies read differently in a batch than alone: GPU batch
  composition (padding), present before the deepening and unchanged by it.
- **Sense check** (every reply, fallback off): 8 ranker calls, 27 items. The shipped masked-rows path equals the old full-logits
  loop on 26 items bitwise and differs on 1 by at most 0.0028; no pick differs (the closest margin to TAU is 0.61). The
  length-sorted `budget` batching reads the same against `ref` (26 bitwise, 1 within 0.0028, no pick differs); not bitwise, so
  it stays unshipped.
- **Tag check.** The candidate `batched_heads` differ from the shipped heads on 1 reply of 25,863 at bs 64 (`attr_p` rounding;
  labels, attrs and conf never); raw: 1,481 of 21,224 value probabilities differ in bits, by at most 3.6e-7, no leaf or value
  index differs; 32.2 -> 22.6 s for the tagging pass (405 calls, about 24 ms per call of 64, 0.4 ms per reply). At bs 1 (3,000
  replies, one `fe(raw)` each) no reply differs, 49 of 2,509 probabilities differ in bits (at most 1.8e-7), and the time is the
  same (50.9 vs 50.4 s). They stay unshipped: not exact, and the gain is in bulk tagging, not in one reply.
- **Raised in both trees:** `v5dev:v5s:ta-en:006279:1` and `synth_dev:v6s:ta-en:001705:4` (`KeyError: 'ml'`: Gemma wrote rupees
  as Malayalam `രൂപ`, a script with no book). Job 234866 lost its batch step to them; fixed in `33a36fe0` (the
  span's full stop falls back to a plain dot; WC-69 keeps the misreading). Neither tree measured here has the fix.
