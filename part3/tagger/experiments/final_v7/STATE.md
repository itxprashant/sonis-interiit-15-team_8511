# final_v7 STATE (rewrite after every job, result, decision)

Repo `~/projects/rime-v5r` branch `merge/v5-prosody-questionnaire` (never touch `~/projects/rime`: the prosody checkout, its hook and
STATE are a closed run). The cluster login `user@login.example.org`, W=/path/to/workdir/member_a, code dir
`$W/rime_v5r` (`CLUSTER_REMOTE=user@login.example.org CLUSTER_RIME=$W/rime_v5r shared/jobs/sync.sh`; never its smoke/full modes).
Jobs `p9_*` on the account are NOT ours (never jobcancel). Subagents: sonnet / haiku only. Nothing committed yet (commit only when asked).

## Decisions (28 Nov, Member A)
Plan §0 D1-D10; conventions approved: vehicle numbers digit by digit, x/y = "X by Y", '26 = "twenty six", A1 (word-joined range = one
RANGE), A2, B4 (`Dr.` without a name = SHORT).

## Steps (plan §8)
1. conventions: DONE
2. shared/tags_v7.py + tests: DONE
3. eval relabel: DONE for val (1187) / dev-R (1312) / hw (100) -> `eval/data/labels_v7/` (+ stats.md); test = base labels until the
   Gemma + Qwen blind read lands (eval.jsonl in the label jobs). FACT fixes DONE (28 Nov evening):
   - dev-R: `eval/data/devr/fact_fixes.jsonl` (114 = 108 from the relabel + 6 two-digit-year readings for C041 / C242 / D033; 12
     replace), applied by `python -m eval.curation.fact_fixes devr` and by `eval.generator.devr_freeze.load` on any re-freeze.
     104 rows changed (facts / others / normalised only).
   - val: `eval/data/clean/fact_fixes.jsonl` (30) -> 30 patches + 1 class patch (comi:acbd849ff150 2Lakh: MONEY fact -> CARDINAL other)
     appended to `eval/data/clean/patches.jsonl`; clean rebuilt. The rebuild ALSO drops 247 forbidden entries on 134 rows (95 val,
     39 test) that fold-equal an accepted reading: `rule_forbidden_overlap` under the 12 Nov scorer folds (458c549); clean had not been
     rebuilt since 10 Nov. No score can move (the scorer let the accepted reading win).
   - skipped: hw (mid-term history; 16.3 overs reported), 10 fixes whose surface lacks the added word or need a text change.
   Renderer v7 values: 239 tests pass; no-value text changes on 3 dev-R rows only ('27 / '26 years; gold fixed above).
   3.4 rescore DONE on val (eval/experiments/final_v7_rescore/rescore.md: micro span F1 old -> new gold, 14 tags: m_ind 82.9 -> 89.8, L_final 83.2 -> 90.2; weak under new gold: SHORT 78.2 (v16), LETTERS, DATETIME -8; dev-R not rescored: no stored predictions). Test fact fixes: 7 added to clean/fact_fixes.jsonl + patches, clean rebuilt (4 skipped: flagged row / surface needs text change). TODO: wrong_cases (rahul -> ராகில் seen in row tanglish:001e6d1a99ff `Rahul Tewatia ... 9 cr`, both renderers; names.tsv has ராகுல், so it comes from another transliteration path: reproduce first; EMAIL.person mixed script C084). LOGBOOK entry for steps 3-5 so far DONE (28 Nov).
4. training-data lint + second read: lint DONE (outputs/final_v7/lint), sets DONE (outputs/final_v7/sets: read 46,405 / value 102,735 /
   eval 3,118; all on the cluster $W/final_v7/data). Label jobs RUNNING (below).
   Reconcile WRITTEN: `dataset_generation/data/final_v7/reconcile.py` + tests (fixed 28 Nov: the read-set disagreement table was overwritten by later retag sets). Dry run with stored rows as both models'
   labels: 0 rows changed, all kept; ID cap 41,496 -> 15,000 synthetic ID spans drops 22,794 gemma_v5_synth rows; attrs_synth6 rows
   of split dev (1,115) -> synth_dev.jsonl (held out, never trained). Run it locally on the pulled labels:
   `python -m dataset_generation.data.final_v7.reconcile --sets outputs/final_v7/sets --labels outputs/final_v7/labels --out outputs/final_v7/data`
   then Sonnet audit 1k (<= 5%), upload train_v7.jsonl + v5dev.jsonl to $W/final_v7/data/.
5. mine + generate + label: mine DONE (`dataset_generation/data/final_v7/mine.py`; outputs/final_v7/mine: 12,745 rows, ta-en 9,849 /
   hi-en 2,896; sources = pool corpora with a licence minus CuCom + Bhojpuri, + Sangraha ta; PHINC / hinglish_top / cmu_dog NOT used
   (licence not recorded); dedup vs rows_v7 (2,687 already trained), eval decontam (28 dropped); cap 2,500 per shape). Uploaded to
   $W/final_v7/data/mine.jsonl. Label smokes 209890 / 209891 PASS (50/50 ok both; span sets equal 22/50, the misses genuinely
   ambiguous: `7 1/2 sani`, `@handles`, `x` sizes). Full mine label jobs 209998 (gemma) / 209999 (qwen), standard 3h.
   generate: WRITTEN `dataset_generation/data/final_v7/{cells.py, write.py, jobs/gen.sh}` + tests (test_write.py; 25 pass with
   reconcile). 30 cells (15 thin values, FRACTION / TITLE / PHONE / weekday RANGE, 9 minimal pairs, script-vs-language), values by
   code, K=5 per brief, 8000 briefs planned. ORDINAL.date gets no cell (B2: day of month = DATETIME). reconcile `--gen`: Gemma = Qwen
   span sets + every planned slot inside an agreed span of its leaf (+ lang when planned); plan value = stored vote.
   Smoke 210046 (debug, N=20): mechanics PASS (100 raw, plan_miss 2, judge 5:80 4:3 3:3 2:12, kept 83) but (a) every brief was
   hi-en (pair alternated on i, 1 brief per cell) and (b) all 23 devanagari / mixed replies came back romanised. Fixed: pair
   alternates on cell index + i; script texts stronger; new gate `script_ok` (native share fits the brief; drops counted `script`).
   Re-smoke 210218 (N=60, both pairs): 300 written -> 230 -> judge kept 189. Gemma ignores the script asked (half the devanagari
   and a third of the tamil briefs), and LID dropped 19/30 real Tanglish replies (35 Tamil rows in function_words.tsv). Fixed:
   keep the reply, record `script` seen + `script_asked`; drop only a third Indic script (`other_script`; one Telugu word seen);
   Tanglish word list + endings in `lid_ok`. Re-gated offline: 271 kept (plan_miss 23, lid 6, all English-only). Ratio cue no
   longer says "X is to Y" (11 ratio replies spelled it out). Plan misses from Gemma reordering items between messages are dropped.
   Full run 210335 KILLED by me (28 Nov ~21:40; partial output moved to $W/final_v7/gen_old_210335, not used) to apply Member A's
   "keep some romanised rows, not all; regenerate if drops skew the ratio; fix the known errors":
   - plan_any: a reply whose items miss is planned with a sibling message's items (Gemma reorders; recovers 11 of 23 misses on smoke 2)
   - every user prompt ends with the script reminder; script texts say "no Devanagari / Tamil script at all" for romanised
   - balance: topupR = briefs for (cell, pair, script) groups short of the base mix (yield-scaled, <= N/2, script forced; a top-up
     reply counts only if it shows the script asked; tamil_all counts as tamil); keep caps each pair's romanised rows at the base
     share (N=8000 base: hi latin 83% / devanagari 9% / mixed 8%; ta tamil 68% / tanglish 26% / tamil_all 6%).
     gen.sh default STEPS = write+rows+judge + 2 x (topupR+writeR+rows+judge) + keep. judged rows a re-gate dropped are ignored.
   - tests 33 pass (plan_any, cap_roman, topup_briefs added).
   Smoke 210406 PASS (N=60: 300 -> +15 -> +16 top-up briefs; 440 gated, 384 judge>=4, 382 kept; hi latin/deva/mixed 166/25/24, ta tamil/tanglish/mixed 126/37/4).
   **Full run 210493** RUNNING (write ~200 briefs/min). Gen labels QUEUED afterok:210493: gemma 210725-210727 (SHARD i/3), qwen 210728-210732 (SHARD i/5), TASKS=gen:tag+value, 2:30 each; then reconcile --gen.
6. trainer A/B + plots + smoke: 200-step smokes 210689 (A) / 210690 (B) PASS (28 Nov 22:10, debug, TRAIN attrs_v5train_0:3000, DEV attrs_v5dev: 0.10 s/step -> 30k ~55 min; dev A micro 0.22 / B 0.08 at step 200, ckpt + plots ok). Earlier: code written; debug smokes 209787 (A) / 209788 (B) PASS mechanics (40 steps, ckpt + dev + plots, no
   errors). Plan §5 asks a 200-step smoke: redo both on the reconciled data (STEPS=200 without SMOKE, TRAIN=..:3000) before the 6 runs.
   Checkpoints ~1 GB each, keep all (15 x 6 = ~90 GB, /flash has room).
   200-step smokes on the reconciled pre-gen data 211279 (A) / 211280 (B) PASS mechanics (29 Nov 09:22; TRAIN data_pre/train_v7:3000
   = 92% gemma_v5_synth, DEV v5dev): dev A micro 0.014 / B 0.0. Lower than the old smokes but a different slice and dev; span leaf
   shares of that slice, all of train and dev agree; no label-format fault found.
   GEN LABELS COMPLETE (29 Nov): Qwen s4of5 had stale rows sharing ids (earlier run) -> 5,815 skipped; relabelled by genfix jobs
   211264-211266 (3 shards, ~21 min). gen.jsonl has 444 duplicate ids (top-up brief ids collide across script groups; write.py
   bug NOT fixed): outputs/final_v7/scripts/prep_gen.py renames an id held by >1 row to `id~sha1(text)[:6]` (922 rows) and keeps labels only for
   matching (id, text) -> outputs/final_v7/gen_v7/gen.jsonl + labels/gen.{gemma,qwen}.jsonl, 0 missing both.
   FINAL RECONCILE (--mine --gen): train_v7 127,947 rows (v7gen 16,589; *_v7mine 4,960; gemma_v5_synth 53,355), v5dev 1,877,
   synth_dev 1,361, dropped 67,343. gen: kept 17,092 / models_disagree 18,257 / plan_disagree 1,223 / plan_lang 71. Pre-gen copy:
   outputs/final_v7/data_pre_gen/. Uploaded to $W/final_v7/data/ (sha256 checked; train_* matches train_v7.jsonl only).
   GEN AUDIT (4 Sonnet, 500 v7g rows, outputs/final_v7/audit_gen/out{1..4}.jsonl): 135 error rows, but 138 of 165 errors are
   number-span lang by rule 3 (neighbour count), which fixes.py deliberately does not apply (it flipped 216 accepted rows in
   audit1k). Without rule-3 lang: 23/500 = 4.6% error rows, 16 audible (3.2%) -> PASS. Small clusters left: ORDINAL fem/obl left
   default (6), month outside its DATETIME span (4). Rule 3 vs labels on number spans (outputs/final_v7/langfix/rule3.py):
   gemma_synth 32%, v7gen 29%, real 13% disagree; test gold 93/809 (eval.curation.lang_rule) -> an open decision for Member A.
7. 6 runs x 30k: SUBMITTED 29 Nov (standard, 2:30): A_s4 211363, A_s5 211364, A_s6 211365, B_s4 211366, B_s5 211367, B_s6 211368
   -> $W/final_v7/runs/{A,B}_s{4,5,6}.
   DONE 29 Nov 10:40 (47-53 min each). v5dev at 30k: macro 0.964-0.967, micro 0.955-0.958, span 0.977-0.979, plain lang 0.990 (A = B).
9. PICK (29 Nov, jobs/pick.sh; 211426 A / 211427 B, 5 min each; out $W/final_v7/pick_{A,B}/<run>_{tune,hold}): best v5dev ckpt per run
   A_s4 30k, A_s5 28k, A_s6 18k, B_s4 30k, B_s5 26k, B_s6 10k. dev-R spans@e2e facts, pooled tune+hold (2,148 facts):
   A 92.46 / 92.37 / 91.99 (mean 92.27); B 92.32 / 91.90 / 91.90 (mean 92.04); B - A = -0.23 >= -0.3 -> **B kept**, best seed **B_s4**.
   (tune alone: B - A = -0.33, would pick A; "dev-R" read as the whole set.) Old m_ind + spans on dev-R tune: 89.5 -> ~92.
   Validation (report only, 211438, $W/final_v7/val): spans@e2e facts B_s4 95.1, A_s4 95.3 (old m_ind 94.5, before the 30 val fact fixes).
   Renderer crash on validation sangraha_ta:0deaea7ed884 (a bare `(` tagged as its own DATETIME span; a link read nothing) FIXED in
   render.py read_span (empty reading -> baseline), test frontend/renderer/tests/test_render_robust.py.
   Bench needs the rulebook / renderer-book caches on the cluster (no starlark in the eval env): built locally, copied to $W/rime_v5r/outputs/.
   TEST, read once (29 Nov, 211463, $W/final_v7/test/B_s4_test; pulled to ~/projects/cluster_pull/final_v7/test): clean/test 511 replies,
   spans@e2e facts 95.4 (hi-en 97.0, ta-en 93.6), reply 94.6 (93.1-96.0), others 87.5, names 91.2, 0 errors. Test gold: REVIEW.md
   ambiguities at the default calls (Member A accepted them, 29 Nov); spoken-form fixes: 7 of 11 were already in clean/fact_fixes.jsonl, the
   sangraha row is dropped by a patch, the 3 trap fixes (₹38K + /month, பி.ப + 4 மணி) need nothing: the neighbour is its own `other`.
   WIRED IN (29 Nov): tagger/v7.py (V7Tagger, load_tagger; = trainer decode, tests/test_runtime.py), frontend/renderer/pipeline.py
   (build_frontend -> SpanFrontend), bench `tag` stage loads a .pt TAGGER_DIR (+ attrs / attr_p), holy.sh defaults B_s4 + spans, no
   FB_ADAPTER default. Check jobs/wire_check.sh (211485, validation): labels / attrs / attr_p 0 of 1,187 differ; build_frontend text
   = spans@e2e on 1,186 (the 1 = the row that crashed before the render.py fix).
   Not run: the holy audio bench (TTS -> ASR) with B_s4 (plan §7.3): `eval/jobs/run.sh full` (holy.sh now defaults to B_s4).
8. renderer readers: DONE (uncommitted, frontend/renderer/*)
9. pick, test once, wire in: DONE (29 Nov; audio bench not run)

## Test gold audit (28 Nov late, Member A: holy eval must be clean; plan §3.3 amended)
6 Sonnet readers over all 519 test rows (m_ind's 15 leaves + v7 values) + a second Sonnet on the 60 rows where reader 1 disagreed
with both Gemma and Qwen (42 reader1 / 13 models / 2 fix / 3 ambiguous). Uniform: UPI ID = two LETTERS (B16); multi-word short
form = one SHORT span (set by me, Member A may overrule). Installed `eval/data/labels_v7/test.decisions.jsonl` (519, 0 invalid), built.
REVIEW.md (38 tag + 13 lang ambiguities, 17 row flags): defaults accepted by Member A (29 Nov). CuCom: allowed (predates the PS).
Spoken-form fixes: done (see step 9). lang normaliser
`eval/curation/lang_rule.py` written, parked (not run).

## The cluster jobs
- 209591 / 209592 label smokes (debug, LIMIT=50) DONE: Gemma eval 14/50 `bad` (mixed-lang span `08:55PM बजे`) -> fixed by
  `label.resolve_langs` (C3: native script in span -> native; counted in `lang_fixed`). Qwen all ok. Qwen leans to `SCORE.default`
  (6/6 SCORE disagreements on the smoke; Gemma right on 4) -> partial labels; report per-leaf value agreement.
- 209712 / 209713 (SEQS 256) KILLED by me after 20 min with 0 rows: KV cache full, decode ~1-2 tok/s per sequence (~1 row/s
  vs ~3 at 50 seqs in the smoke), and ex.map's in-order writes held every finished row. Fixed: label.py writes rows as they
  complete (as_completed, flush every 100), label.sh SEQS default 64.
- 209989 / 209990 (serial eval+read+value) KILLED by me 21:13 after eval was ~2/3 done: at Gemma ~3.3 rows/s and Qwen ~1.7 rows/s
  the 150k rows needed ~10 h (Gemma) / ~20 h (Qwen) serially. Replaced by sharded jobs (label.sh `SHARD=i/n` -> `<SET>.<model>.s<i>of<n>.jsonl`;
  same GPU-h, parallel). Limits: max 10 running and ~8 queued per user.
  - eval (resume the unsharded files): 210221 gemma, 210222 qwen (1h)
  - gemma read 0/2 210223, 1/2 210225 (3h); gemma value 0/2 210224, 1/2 210226 (6h)
  - qwen read 0/4 210227, 1/4 210229, 3/4 210233 (3h); qwen value 0/4 210228, 1/4 210230 (6h)
  - qwen read 2/4 210253 (3h); qwen value 2/4 210254 DONE (25,684), 3/4 210255 DONE (value set complete both models; pulled to outputs/final_v7/labels with mine.gemma)
  - reconcile reads the shards itself (`labels_of`: unsharded file first, then `.s<i>of<n>` files).
- 209890 / 209891 mine label smokes DONE (pass). 209998 gemma mine DONE (12,745) / 209999 qwen mine running (TASKS=mine:tag+value).
- 210046 / 210218 gen smokes DONE (step 5). 210335 full generation KILLED (balance rework). 210406 top-up smoke PASS. **210493 full generation** RUNNING (started ~23:40, 6h). 210255 qwen value 3/4 running.

## Subagents
(none)
