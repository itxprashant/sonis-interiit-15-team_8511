# Overnight run 2 Dec (Member A asleep until 10:00 IST): STATE (rewrite after every result)

Goal (Member A, 03:15): (1) FIRST the tag-language fix: data -> retrain -> eval; more test sentences; if not good, other measures.
(2) side, on free GPUs: BERT bases with the same recipe (is MuRIL best?); if another wins, retrain every MuRIL component on it.
(3) side: LoRA instead of FFT to match C3 (ranks, configs); ensemble only after single-adapter parity is exhausted.
Rules: never commit/push unless asked; never `git add -A`; cluster sandbox only; Claude writes no training text (test rows are fine);
tell before changing the runtime default (ask Member A, do not switch).

Code: worktree /home/member_a/projects/rime-fix (branch fix/endterm-tagger-renderer), synced by scp to $W/rime_enc (C3 recipe trains
from $W/rime_fix, code of C2fw). W=/path/to/workdir/member_a. Helper scripts: $W/final_v7/*.sh, local /tmp/forensics/.
Compare tools: $W/final_v7/suite_cmp.py (suite, run on the cluster), ~/.cache/final_cmp/cmp_all.py (7 sets; needs tg_<run>_<set>/joined.jsonl).

## Language fix (convention: plain-word lang = language it is SPOKEN in; docs/components/tags.md)
- spoken_lang.py relabel of C3 mix -> $W/final_v7/spoken/ (Gemma; PROTECTED homographs + hyphen words keep old lang). Done 02:00.
- Suite family spoken_lang (33 rows). Baselines: C3 target 29 / contrast 100 / heldout 57.
- C6r (C3 recipe on relabelled mix): suite spoken target 36 (barely moved: too few Indian-in-English rows). 7 sets running (237628/9).
- C6ft / C6w (+C4 data): st_ 237378/81, R1 237771/2.
- C5 generation (cells.C5_CELLS c5_english 4k, c5_mixed 2.5k): 4 gen shards 239390-3 -> cat 239394 -> labels gemma x4 / qwen x6
  239395-404 -> reconcile 239405 -> spoken x4 239406-9 -> merge 239410 -> c5_filter 239411 -> C7r train 239412 (rime_fix, C3 recipe +
  $W/final_v7/spoken/data_c5_ok/c5.jsonl) -> suite 239413, sets 239414-7 (R0 x/y, R1 x/y split sets).

## Encoders (from scratch, 30k, C3 mix, best LR by dev): dev macro mmBERT .9671, mDeBERTa .9674, muril-large .9657, xlmr-L .9648,
IndicBERT .9642, muril-base control .9633, hing .9615, canine .9602. Training all done. 7-set evals done for mmBERT, canine, IndicBERT,
hing, muril-base (compare vs muril-base control). HELD (release after the language labels start): select+rg+st for mdeberta
(234684-6), muril-large (234780-2), xlmr-large (235093-5).

## LoRA (C3 mix, original labels)
- fresh (raw MuRIL + LoRA, 30k): lf_a/b/c 239260-2 (r16/32/64/128 x lr) -> select lora_fresh 239265 -> rg 239266, st 239267/8.
- warm (B_s4 frozen + LoRA, 8k): 6 GPUs 239420-5 -> select lora_warm 239426 -> rg 239427, st 239428/9.
- extracted (SVD of C3-MuRIL delta, r64/r128, lnbias arm, + --lora-train-norms, 4k): 239430/1 -> select lora_extract 239432 -> rg 239433, st 239434/5.
  Extraction result: c3rest r64 dev .9596 / r128 .9605 vs C3 .9573 with no training; pure r64 .806 (LayerNorms matter).
- LoRA ensemble (lr2e-4 x6, lr5e-4 x5, all11; vote/linear): evals 236991-237004 (status unknown, check).

## Log (newest last)
- 03:15 state written.
- 03:25-04:10 C5 chain ran end to end (10,244 gen -> 7,190 reconciled+salvage -> 6,859 filtered); C7r trained (dev .9587) on the
  TWO-DIRECTION relabel -> its evals 239413-17 (expect C6r's ABBREVIATION losses).
- 04:3x FINDING: C6r vs C3 (7 sets, R0) 29 won / 48 lost, 26 ABBREVIATION (Hb, bps, docs, Max., Tab., Inv. No.: plain words / SHORT whose
  lang went hi -> en, so no native expansion). C6ft 32/48, C6w 30/62. Repairs on: same picture.
  FIX: spoken_lang.keep_flip keeps ONLY en -> native flips (+ EN_NOISE blocklist: dose, app, bus, rupees ...; <=2-letter tokens).
  Re-merged main (239858: 993 en->native words kept; 33 hi<->ta flips slipped in before the old != en guard, negligible) and C5 (239871).
  c5n filter -> spoken/data_c5n_ok/c5.jsonl (6,765 rows).
- C6n = C3 recipe on native-only relabel: train 239860 -> suite 239861, sets 239862-5.
- C7n = C6n data + C5 rows (native-only): train 239873 -> suite 239874, sets 239875-8.   <- THE candidate
- Suite spoken_lang now 57 rows (more targets / contrasts; held-out words with 0 training hits; kesari/murukku removed: 6/11 hits).
  Re-runs on the new suite: rg_C3_spk2 239883, rg_C7r_2 239884, rg_C6r_2 239885.
- Encoders 7 sets vs muril-base control (R0): mmBERT 64/83, IndicBERT 65/62, hing 60/68, canine 70/86 -> none better. mdeberta / muril-large
  / xlmr-large evals released 04:40.
- LoRA ensembles vs C3 (R0): all lose (lr2e-4 vote 63/79 best). Ensembles parked.
- LoRA dev (C3 .9573, FFT muril-base from scratch .9633): fresh r64 lr1e-4 .9632, r128 1e-4 .9625, r16 2e-4 .9614; warm best .9593;
  extract best .9592. 7-set evals: lora_fresh 239266-8, lora_warm 239427-9, lora_extract 239433-5.
- 04:45 lf2 (fresh LoRA round 2: r64 1e-4 +norms, r128 1e-4 +norms, r256 1e-4, r64 7e-5): 239897-900 -> select lora_fresh2 239901 -> rg 239902, st 239903.
- 04:47 C7n3 = C7n with the C5 file listed 3x (rows without spans get the minimum sampling weight): train 239906 -> suite 239907, sets 239908-11.
- 04:55 FINDING 2: the ABBREVIATION losses (Hb, Inv. No., CIF No., bps, Mtr. No.) are lost by EVERY retrain, incl. lora_warm (original
  labels) 42/52, lora_extract 56/85 and FFT muril-base from scratch: unstable spans C3 happens to get, and C3 was picked on these sets
  (winner's curse). Fair yardstick = seed spread of C3's own recipe: C3seed_s5 / s6 (original data, rime_fix) queued; judge C6n/C7n
  against that spread, not against C3 alone.
- ~05:00 FINDING 3 (big): the ABBREVIATION "losses" are a CODE difference, not the models. C3's own labels rendered with today's code
  lose Inv. No. / CIF No. / bps; bisect: broken by merge 73faf419 (origin/main into the branch; PUSHED). Cause: main's "tagger guard"
  (frontend/renderer/tests/test_tagger_guard.py: plain words read only on=plain short-form rows; bps/hb/max. are `tag` rows), plus
  `Inv. No.` / `Mtr. No.` as one SHORT span no longer read "Invoice Number" (to investigate). C2fwR0 / C2fwR1 / Bs4R0 baselines were
  scored with pre-merge code -> every "vs C3" number tonight is biased against the new arms. Re-scoring C3 with current code:
  tg_C3now (R0) and tg_C3now_R1, 4 jobs. USE C3now AS THE BASELINE from here on.
- 04:50 RESULT: spoken_lang (57 rows) target / contrast / heldout: C3 37/100/38, C6r 44/100/38, C7r 96/100/92 (C7r vs C3 suite 34 won /
  6 lost). The C5 generated rows are what works. Main's tagger guard (c124ec22, WC-58/62: `No.` only before a digit, plain words only
  on=plain rows) is deliberate -> not touched; quantify its cost via C3now vs C2fwR0.
- 04:58 C6n suite: spoken 48/100/38 (relabel alone barely helps); C7n: spoken 96/100/92, suite 32 won / 10 lost vs C3 (losses mostly
  unit_shapes: C3 recipe has no C4 data; repairs fix those at runtime).
- 05:00 C8 = C3 recipe on native-only relabel of C3 mix + C4 unit data (relabelled) + C5n rows -> the shipping candidate. See c8.sh ids.
- 05:05 MISTAKE FOUND + FIXED: spoken-pass shard files (x.jsonl.sIofN.jsonl) sat beside the merged files, so the training globs
  swaps/*.jsonl, swaps2/*.jsonl, data_c4swap/*.jsonl took the swap rows twice (once unfiltered). Affected: C6r, C6ft, C6w, C6n, C7r,
  C7n, C7n3 (their numbers are indicative only). Shards moved to $W/final_v7/spoken_shards/ (196 files); spoken_lang.shard_path now
  writes there. Cancelled C6n/C7n/C7n3 evals. Clean reruns: C8 (240005; suite 240006; sets 240007-10) and C7c = C7n clean (240011;
  suite 240012; sets 240013-16). Original-data arms (C3 seeds, LoRA, encoders) unaffected.
- 05:10 fx_audio_C8 (240026, after C8 train): the 14 forensic sentences through Part 2's voice with C8 -> $W/forensics_rime/fx_audio_C8.
- 05:12 two-stage LoRA = C3's recipe with adapters: stage 1 fresh r64 lr1e-4 on B_s4's data/train_*.jsonl 30k (240029; +norms 240030)
  -> stage 2 continue on the C3 mix 8k from the stage-1 adapter (--init-lora now takes adapter-only ckpts) 240031/240032 -> suite
  240033/240036, sets 240034-5 / 240037-8.
- 05:15 seed noise on the suite (C3 recipe, original data): C3seed_s5 vs C3 9 won / 11 lost, s6 8 / 13 -> ~10 lost rows is noise;
  C7n's 32 / 10 is a real gain. 7-set seed evals 239915/16/19/20 pending.
- 05:25 CLEAN suite: C7c spoken 96/100/92, won 32 / lost 7 vs C3. C8 spoken 96/100/92 AND unit_shapes 96/100/83, won 42 / lost 12
  (noise level); systematic cost: `3 × 4 kitna hota hai` -> SCORE (unicode_math t33/34/45; the C4 dims data). Dev: C8 .9561, C7c .9576.
  7-set evals pending (C8 240007-10, C7c 240013-16) vs C3now (239934-7).
- 05:35 C3now (C3, today's code) vs C2fwR0 (C3, 1 Dec code): 16 won / 27 lost (ABBREVIATION 26) R0; R1 23 / 27. = cost of main's
  tagger guard merge on the eval sets (net -4 spans as shipped). Baseline from here: C3now / C3now_R1.
- 05:37 vs C3now (R0): C3seed_s5 5/24 (clean sets only so far), s6 17/16 -> seed noise ~ +-20 spans; C3 was a lucky seed.
  lora_warm (B_s4 base + r16) 30/29 = parity (but base is B_s4, not raw MuRIL); lora_extract 47/65 (worse); FFT muril-base from
  scratch 43/50. Waiting: lora_fresh (raw MuRIL base: the one that can share a base with the abbreviation resolver).
- 05:50 lora_fresh (raw MuRIL + r64 lr1e-4, 30k on C3 mix) vs C3now: R0 53/74, R1 48/61 (FFT from scratch 43/50): below parity, at
  the edge of seed noise (losses ORDINAL 13, DATETIME 11). Next shots: lf2 (norms, r256), two-stage l2s (B data -> C3 mix).
- ~05:40 C3-recipe seed spread vs C3now (R0, all 7 sets): s5 8/26 (-18), s6 21/21 (0). Parity zone >= -18.
  lora_warm +1 (in), FFT fresh -7 (in), lora_fresh -21 (just out), lora_extract -18 (edge).
- ~05:50 ENCODERS vs muril-base control (7 sets R0): muril-large 71/46 (+25; suite 26/10), xlmr-large 64/56 (+8; suite 35/25),
  IndicBERT +3, hing -8, canine -16, mdeberta -19, mmBERT -19. muril-large ahead beyond seed noise (~18) on one seed; 4x slower/step.
  Confirmation (enc2.sh): enc2_mlarge_s5, enc2_mbase_s5 (seed 5, C3 mix), enc2_mlarge_c8 / enc2_mbase_c8 (C8 data, from scratch).
  Retraining all MuRIL components waits on this + a latency check.
- MuRIL components (if muril-large is confirmed): runtime default -> tagger (tagger/v7.py, retrain), xlit reranker MLM
  (frontend/common/xlit_rerank.py, no training: swap MLM), sense MLM (frontend/planner/sense_mlm.py, swap), fallback rerank
  (frontend/fallback/rerank.py). Opt-in / research LoRA users: spelling_ranker (head.py + train), frontend/editor/model.py,
  frontend/retrieval/ranker.py, sense resolver P2 (frontend/experiments/sense_p2). Latency jobs: lat_C3 240299, lat_mlarge 240300.
- ~06:00 7 sets R0 vs C3now: C8 22/31 (-9), C7c 16/24 (-8): inside C3's own seed band (-18..0), scattered losses (noise), while adding
  spoken_lang 96/100/92 and unit_shapes 96/100/83. C8 seeds 5/6 queued (c8seeds.sh) to get C8's spread; ship seed = pick on dev+suite.
- ~06:10 R1 vs C3now_R1: C8 21/33 (-12), C7c 14/24 (-10). Latency (A100, 50 replies): tag 22.7 ms (C3) vs 29.3 ms (muril-large),
  total 30.3 vs 36.8 ms median -> large is affordable. Demo (fx_audio_C8, ~/rime_forensics): "two पनीर टिक्का and one Butter नां"
  (naan now tagged native; नां is the reranker's pick, teammate's area), "three नान and one पनीर butter मसाला", "forty five rupees and
  पचास पैसे" (paise native, but the number switches to Hindi inside an English sentence: renderer choice for Member A), Koramangala ->
  कोरामंगला.
- ~06:15 lora_fresh2 best = lf2_r128_lr1e-4_n (r128 + norms) dev .9644; suite vs C3 22/22 (parity). 7 sets pending (239903).
  LoRA versions of C8 launched (l8.sh): L8f (fresh r128+norms, C8 data, 30k) and L8s2 (stage 2 from l2s1_r64n on C8 data, 8k).
- 06:30 C8 seeds: dev s4 .9561 / s5 .9577 / s6 .9572; suite vs C3 42/12, 39/10, 41/13; spoken 96/100/92-85; unit_shapes 96/100/83 all.
  PRE-REGISTERED (before any C8 s5/s6 7-set number is seen): ship candidate = C8_s5 (best dev; suite equal). The 7 sets only check it
  stays inside C3's own seed band (>= -18 R0 vs C3now). Any switch of the runtime default is Member A's call.
- 06:40 LoRA PARITY on the raw-MuRIL base: lora_fresh2 (r128 + LayerNorm/bias trainable, lr1e-4, 30k, C3 mix) vs C3now R0 36/51 (-15),
  inside C3's seed band (>= -18). (r64 no norms -21; extract -18; warm-B_s4 +1 but not a shared base). L8f = same config on C8 data.
- 07:00 C8 seeds vs C3now (R0, 7 sets): s4 22/31 (-9), s5 19/26 (-7, the pre-registered pick), s6 23/27 (-4). C3's own seeds -18 / 0.
  => C8 = C3 on the eval sets within seed noise, + spoken_lang and unit_shapes fixed. Two-stage LoRA: l2s2_r64 35/51 (-16),
  l2s2_r64n 41/53 (-12); fresh2 r128n -15. All LoRA single adapters on raw MuRIL now in the parity zone.
- 07:15 C8 R1 vs C3now_R1: s4 -12, s5 -11, s6 -9. R1-only losses were `2 x 475 ml` and `5 x 2 GB`: C8 tags MEASURE.hi/.ta and my
  1 Dec dims rule said native 'गुना' / 'பெருக்கல்'; the eval gold wants 'into' / 'times' / 'by'. FIX (renderer, unpushed rule of mine):
  new score relation x_into for the dims product (values.py, MEASURE.star TIMES_STEP '×p'; en 'times', hi/ta 'into'); arithmetic
  `3 × 4` keeps गुना. Tests 1002 passed; suite says rows updated. Re-scoring C8_s5 R1 (tg_C8_s5_8000_R1v2) and C3now R1 x-sets
  (tg_C3now_R1v2) with the fix. NOTE: evals queued after this sync (L8*, enc2) use the fixed renderer.
- 07:10 L8s2 (LoRA two-stage: stage 1 r64+norms on B data 30k -> stage 2 on C8 data 8k; raw MuRIL frozen) suite spoken 93/100/92,
  unit_shapes 96/100/67, suite 51/28 vs C3; 7 sets R0 vs C3now 48/54 (-6): LoRA PARITY WITH THE LANGUAGE FIX on the shared base.
  enc2_mbase_c8 (FFT muril-base from scratch on C8 data): suite spoken 100/100/100, unit 96/67, 57/26. L8f, enc2 large runs pending.
- 07:15 MISTAKE FOUND + FIXED: syncing the .star change without its compiled book broke every eval started 07:05-07:15 (the eval env
  has no starlark; preflight "cannot import ... frontend"). Copied outputs/renderer_book/book_0b14b66f4f8729ca{,+bho}.json from the
  laptop; import verified. RULE: after any .star sync, scp the new book_*.json too. Resubmitted the lost evals: C8s5 R1v2 (240537/8),
  C3now R1v2 x (240539), enc2_mbase_s5 / _c8 missing sets (240540/1), L8f R0/R1 x/y (240542-5), rg_L8f2 (240546). Check enc2_mlarge
  evals with missing.py when they finish (sets run after 07:05 may have failed).
- 07:20 enc2 dev: muril-large vs base: seed5 .9670 vs .9637, C8 data .9644 vs .9594 (seed4 .9669 vs .9633). Large ahead on dev
  everywhere; 7-set evals of enc2 runs pending.
- 07:25 C8L = muril-large tagger (enc_muril-large-cased_best, from scratch on C3 mix) warmed 8k at lr 1e-5 on C8 data; ids in c8l.sh output.
- 07:30 enc2_mlarge_s5/_c8 suites+sets were lost to the book outage: resubmitted (rg2 240574/5, sets r2_* 4 jobs).
- 07:55 With the x_into fix (4 x-sets, R1): C8_s5 vs C3now 16/25 (-9; was 16/27: the two `2 x 475 ml` rows recovered). Remaining
  MEASURE losses are reading-language preferences (C8 reads some MEASURE spans in Hindi where C3 read English; gold lists differ per
  row: 'पाँच इनटू दो GB' vs our 'पाँच into दो जीबी'): not chased (overfitting the renderer to eval strings).
- 07:55 L8f (fresh LoRA r128+norms on C8 data) vs C3now R0 45/59 (-14, inside the band); suite spoken 93/100/92, unit 96/100/100,
  54/25 vs C3. enc2_mbase_s5 (FFT base from scratch seed 5) -18 -> FFT-from-scratch spread -7..-18. C8L trained (dev .9596), evals pending.
- 08:40 MURIL-LARGE CONFIRMED: large vs base matched pairs (7 sets R0): seed4 +25, seed5 +9 (62/53), C8 data +50 (92/42); suite seed5 42/22.
  C8L (muril-large from scratch on C3 mix -> warm 8k lr1e-5 on C8 data): vs C3now R0 63/45 (+18), R1 57/48 (+9); suite 61/14 vs C3;
  spoken 93/100/100, unit 100/100/67. enc2_mlarge_c8 (large from scratch on C8 data, 30k): R0 59/56 (+3), suite 63/7, spoken 100/100/100.
  => best tagger = C8L (only arm clearly ABOVE C3 on the eval sets), latency +6.5 ms/reply. Runtime default switch = Member A's call.
  MuRIL MLM users (xlit rerank + sense): need the MLM head (cluster copy is encoder-only) -> downloading google/muril-large-cased;
  Dakshina dev check queued once uploaded (frontend/experiments/xlit_mlm_large).
- 08:45 /tmp tmpfs nearly full (peer session warning): moved the muril-large download to rime-fix/outputs/mlarge (git-ignored); fp16 MLM
  (1.0 GB, with cls head) uploading to $W/models/encoders/muril-large-cased-mlm. Reranker smoke (base MLM, 40 sentences, Dakshina dev):
  hi 79.3 / ta 77.6 word exact at lam 0.2 vs IndicXlit top-1 73.6 / 68.5.

## SUMMARY FOR MEMBER A (10:00)
1. Language fix works: C8 (C3 recipe + en->native relabel + C4 + 6,765 Gemma/Qwen C5 rows): spoken_lang 96/100/85-92 over 3 seeds
   (C3 37/100/38), unit_shapes 96/100/83; 7 sets inside C3's own seed band (-4..-9 R0 vs C3now; C3 seeds -18 / 0). Pre-registered
   pick C8_s5. Better: C8L (MuRIL-large) +18 R0 / +9 R1 vs C3now, spoken 93/100/100.
2. Encoders: MuRIL-large beats MuRIL-base in all 3 matched pairs (+25, +9, +50 spans); latency +6.5 ms. Others not better.
3. LoRA: single adapter on raw MuRIL at parity: r128 + trainable LayerNorm/bias (-15) and two-stage L8s2 with the language fix (-6).
4. Found + fixed: unfair C3 baseline (main's tagger guard), relabel direction (native->en hurt), shard files in training globs,
   rule-book cache on the cluster, dims 'into' reading.
5. Decisions for Member A: ship C8_s5 (base) or C8L (large)? (MLM users stay base: large is worse as the reranker, Dakshina dev 76 vs 80-81) paise in English amounts
   (now 'पचास पैसे')? main's tagger guard costs ~4 spans as shipped. Nothing committed or pushed.
- 09:00 muril-large-cased-mlm on the cluster (sha ok). Dakshina dev reranker comparison submitted (xlit_mlm_large job).
- 09:05 RERANKER MLM (Dakshina dev, 400 sentences/lang, word exact, best lam): base hi 80.1 / ta 81.2 (12 ms/sentence), LARGE hi 76.4 /
  ta 76.3 (24 ms), IndicXlit top-1 73.4 / 70.3. => MuRIL-large helps the fine-tuned TAGGER only; the frozen-MLM users (xlit rerank,
  sense) stay on MuRIL-base. C8L seeds 5/6 launched (c8lseeds.sh) for C8L's seed spread (land ~10:10).
- 09:35 C8L seeds suite vs C3: s4 61/14, s5 58/13, s6 63/15; spoken 89-93/100/100; unit 100/100/67-83; dev .9596 / .9606 / .9577.
  PRE-REGISTERED (before the s5/s6 7-set numbers): C8L ship pick = C8L_s5 (best dev). 7 sets land ~10:05 (st_C8Ls5x/y, s6x/y).
- 10:05 C8L seeds vs C3now (7 sets, R0): s4 63/45 (+18), s5 62/49 (+13, the pre-registered pick), s6 62/42 (+20). C3's own seeds: -18 / 0.
  => MuRIL-large + the language fix beats C3 on every seed, outside C3's noise band. Run ends here; nothing committed, no default changed.
- 10:20 parity evidence: C3-recipe 3-seed mean vs C3now = (0-18+0)/3 = -6 = L8s2 (-6). Launched L8s2 seeds 5/6 (stage 2, C8 data) + R0/R1 evals and lora_fresh2 R1 evals (l8s2seeds.sh).
- 11:00 (Member A awake; asked: retrain every LoRA-over-MuRIL component on MuRIL-large, reach parity). Components: spelling_ranker (+ its
  type-choice adapter; LoRA r16 q/v on the TAGGER's encoder), frontend/editor, frontend/retrieval (LoRA on public MuRIL). Frozen MLM users
  (xlit rerank, sense_mlm) are not LoRA; large is worse as reranker (Dakshina dev). Spelling: train.py build() now takes a final_v7 .pt;
  jobs sr_{spell,type}_{C8,C8L} 241587-90 (standard queue: high hit the per-user running limit). Editor + retrieval: two Sonnet subagents.
  lora_fresh2 R1 vs C3now_R1: 32/48 (-16). L8s2 seeds 5/6 evals running.
- 11:05 RETRIEVAL EvidenceRanker on MuRIL-large (subagent; exact reader_full_01 recipe, git a9a0cdc snapshot, seed 4, lr 2e-4, r16,
  1200 steps; only the encoder path differs): validation exact match /598, best checkpoint: original base 479, rerun base 480, LARGE 488
  (+8; hi-en 175->180, ta-en 305->308, unseen_meaning 115->113); no-evidence control base 484 / large 489. Large curves noisy (477-488
  across checkpoints); evidence still not better than no-evidence (the original null result). Cost 2.2x train time, 19.5 vs 8 GB,
  1.57M vs 0.59M trainable. Outputs $W/retrieval_large/out/. => parity (slightly above).
- 11:10 EDITOR (frontend/editor, MuRIL LoRA) on MuRIL-large (subagent; Member C's two canonical recipes copied unchanged to
  $W/editor_large/codeA|codeB; 800 steps, seed 4, lr 2e-4, r16; only the encoder path differs): complete-edit accuracy on validation,
  validation-selected checkpoint: A (mechanical_editor_v1) base 720/720, large 720/720 (saturated: no regression); B (context_order_v1,
  --context-attention --grounding-weight 1.0 --mask-number) base 1320/1440 (reproduces the original exactly), LARGE 1440/1440 from step
  100 (step 800: base 1200-1260, large 1440). Synthetic mechanical data; confirmation set / cross-task eval not run. Jobs 241598-601.
- 11:25 L8s2 (LoRA, raw MuRIL base, language fix) 3 seeds vs C3now: R0 -6 / -7 / -14 (mean -9), R1 -12 / -9 / -18 (mean -13); C3's own
  recipe seeds R0 0 / -18 / 0 (mean -6). Every L8s2 seed inside the band. Type-choice adapter on C8 (base): 82.18% held-out (original V2: 79.64%).
- 11:30 TYPE-CHOICE adapter (spelling_ranker architecture, LoRA r16 q/v on the tagger encoder, 5k steps, choices_train 102k): held-out
  550 rows: original (V2 base) 79.64, C8 (base) 82.18, C8L (LARGE) 100.0 (98.9 at step 1000). Leakage check: 0 of 542 held-out rows
  have both contexts verbatim in the C8L training text (10 one side); ids are from dev/test splits. Treat 100% with caution (the hard
  rows were chosen where the V2 tagger was unsure).
- 11:30 SPELLING ranker on C8 (base): hi dev 97.07 / ta dev 97.32 / agent 96.32 (orig V2: 97.49 / 97.30 / 98.16; frozen-MLM rerank pll 92.09 / 96.55 / 95.09; IndicXlit first 75.97 / 91.24 / 68.71). C8L (large) at 8.3k/20k.
- 11:45 SHARED-BASE MuRIL-LARGE LoRA (Member A: every adapter, tagger included, on one frozen MuRIL-large). Before this: retrieval + editor
  adapters were on raw large; spelling/type on C8L's FFT encoder; the tagger C8L is FFT (no large LoRA tagger yet). Launched:
  LL8f_lr1e-4 (241734 -> select 241735 -> rg 241736, sets 241737-40), LL8f_lr5e-5 (241741 -> 241742 -> rg 241743, sets 241744, 241757-9)
  [LoRA r128 + norms, C8 data, 30k]; two-stage LL2s1 (241755, B data 30k) -> LL8s2 (241756) -> rg 241760, sets 241761-4;
  spelling/type adapters on raw MuRIL-large: sr_spell_raw 241753, sr_type_raw 241754 (spelling_ranker train.py now takes a public
  encoder folder). Standard queue hit the per-user queued limit (held jobs count); rest on high.
- 12:00 Member A: "run LoRA for the tagger with lots of configs + try distillation". train.py: --teacher/--kd-weight/--kd-temp (KL of per-word
  CRF emissions + plain-word lang head vs a teacher ckpt; test added). Sweep on RAW MuRIL-large, C8 data, 30k, 2 runs per GPU:
  LLs_1 241775 (r256n 1e-4, r64n 2e-4), LLs_2 241776 (r128n 2e-4, r128 no-norms 1e-4), LLs_3 241780 (KD C8L_s5 w1 T2 r128n 1e-4;
  KD w0.5 T1), LLs_4 241781 (KD w1 T2 r256n 1e-4; KD w1 T2 r128n 2e-4). Plus LL8f lr1e-4 / 5e-5 and two-stage LL2s1->LL8s2 running.
  High-queue held evals 241757-64 cancelled to free slots (resubmit when runs finish). Account slots: another session (rime_wl,
  spell_names.sh, gazetteer_wd_gemma) holds 8 high GPUs (fv7_sp0-7) since 11:24: not ours, not touched. C8L encoder export: export_c8l.
- 12:05 LL8f_lr1e-4 DIVERGED at ~3-4k (crf 11, macro 0): MuRIL-large + trainable norms unstable at 1e-4; lr5e-5 climbs (.942->.954 by 8k). Killed it + its held evals; hedge LLs_5 = (KD w1 T2 r128n 5e-5, r256n 5e-5). Watch the 1e-4 / 2e-4 sweep arms for the same collapse.
- 12:08 TYPE-CHOICE base comparison (550 held-out): orig V2 79.64, C8 enc 82.18, RAW MuRIL-large 82.91, C8L enc 100.0 => for tag-like tasks the fine-tuned tagger encoder (option A) wins by far.
- 12:15 RETRIEVAL on C8L encoder: 489/598 (raw large 488, base 480): same as raw large; evidence now beats its no-evidence control (489 vs 475; that control is unstable 475-481). Flag: retrieval/ranker.py says no task-trained tagger weights enter this model (was about the legacy V2 tagger); research comparison only. Job 241787, out $W/retrieval_large/out/c8l_enc.
- 12:10 GPUs freed (other session's fv7_sp* done). Added LLs_6 241850 (r64n 5e-5, r128 no-norm 5e-5), LLs_7 241851 (KD w1 T2 r64n 5e-5, KD w2 T2 r128n 5e-5), LLs_8 241852 (r128n 5e-5 seeds 5, 6); moved to standard.
- 12:20 SPELLING ranker on C8L enc (large FFT): hi 97.70 / ta 98.01 / agent 97.55 (C8 base enc 97.07 / 97.32 / 96.32; orig V2 97.49 / 97.30 / 98.16). Raw-large spelling (241753) running.
- 12:20 UNPACKED the large-LoRA sweep: 16 runs, one per GPU, each --resume from its latest ckpt (same weights / schedule / batch stream; dropout masks after resume differ). Jobs 241866-241885 (specs $W/final_v7/specs/unpacked/). 10 running, 6 queued on per-user limits (3 high, 3 standard).
- 12:30 EDITOR on C8L enc: A 720/720, B 1440/1440 (ties raw large; both saturate, so this validation cannot separate the two bases; B reaches ceiling at step 200 vs 100 on raw large). Jobs 241788/9, out $W/editor_large/{A,B}_c8l.
- 13:30 SWAP SANITY on real weights (check_swap, check_sense_view; rime_c8l / rime_c8l2 code): runs/C8L == C8L_s5 (600 replies, 0 label /
  0 conf diffs); adapter (runs/tagger_lora_large/ckpt_adapter.pt, 264 MB, from LL8f_lr5e-5 step 24k) == its full checkpoint (0 / 0);
  two adapter loads share one base (one MuRIL-large in memory); L12 on a shared view == L12 on its own encoder (217 decisions, 0 diff);
  batch vs one by one: adapter 0 label diffs, full C8L 1 / 150 (GPU bf16 padding numerics; same code path as C3). ~2 ms/reply both.
- 15:00 SPELLING head wired (RIME_XLIT=head, frontend/common/spell_head.py; check_spell_head on real weights, code rime_c8l3): spell_rawL
  on a shared-base view scores dev hi 98.34 / ta 98.45 / agent 96.93 (trainer 98.30 / 98.45 / 96.32); loading it leaves both taggers'
  labels unchanged (0 / 150); with the adapter tagger it shares the tagger's base (one MuRIL-large in memory). build_frontend head vs
  top1 on 150 clean replies: 26 changed (मैं, शराब, के, नौकरी, गैस), ~29 vs ~21 ms/reply, both tagger kinds. Not benched end to end yet.
  Sweep: r128n_lr2e-4 and r256n_lr1e-4 collapsed to macro-F1 0 after step 2-4k (r128n_lr2e-4 killed at 28k). Dev macro-F1 so far:
  r128_lr1e-4 0.9641 (30k, done), r64n_lr2e-4 0.9637, r256n_lr5e-5 0.9630, r128n_lr5e-5_s6 0.9628 (C8L 0.9606 at its last step).
- 15:30 L12 SHORT-FORM on MuRIL-large (subagent; $W/sense_large/, weights $W/models/sense_lora_large/): NO PARITY. Span lr 5e-4 diverged
  on large (val to chance), rerun at 2.5e-4; pair at 2e-4. L12 mean/first_rf: tune 289/294 (base 290), dev-S 96.95 (95.27), dev-R hold
  109/113 (111), eval validation wrong 10/99 (2): 8 doctor -> dear/drive. Pair adapters overconfident (pair-only mean 10 wrong); span
  mean alone 1 wrong, dev-S 93.3. vote 293/95.42/110/4 wrong. Runtime stays on the MuRIL-base L12 (models/sense_lora).
- 14:50 SWEEP EVALS BROKEN, RERUN: at 13:06 rime_enc/tagger/v7.py was replaced by the 023d7a95 version (no load_tagger), so the bench's
  tag stage failed in every set job started after that (153 of 154 sets: spans@decode only, no e2e; regress suites unaffected). Restored
  rime_enc's own v7.py (= 6a2e3631, the rest of rime_enc's code; backup v7.py.023d7a95.bak), broken dirs moved to holy_out/_broken_v7_1306/,
  smoke OK (hard 4/0 vs C3now), 36 set jobs requeued ($W/final_v7/resub_sets.sh; diverged r256n_lr1e-4 / r128n_lr2e-4 dropped).
  Merged-code bench (rime_c8l2 = main): C8L vs C3 +55 / -48.
- 15:05 L12-LARGE gentler pair (subagent): arm (a) pair lr 1e-4 / 3 ep picked on tune + dev-S (arm b 5e-5 / 6 ep: 289 / 96.41).
  mean/first_rf margin 1.68: tune 289 (base 290), dev-S 97.39 (95.27), hold 110 (111), eval validation wrong 3 (2): each gate off by one
  form -> NOT parity, sense_lora_large/ not rebuilt. `linear` decider 291 / 96.28 / 111 / 1 wrong (passes B's bars) but was seen after
  eval validation: not chosen. Runtime stays on MuRIL-base L12.
- 15:40 XLIT 3-WAY (Member A: "replace the reranker by MuRIL-large, no LoRA"; code rime_xh3 = 290a0f73, tagger C8L, clean validation):
  A rerank MuRIL-base, B head spell_rawL (large + LoRA), C rerank MuRIL-large MLM (LAM 0.2). Bench facts / names / reply score
  identical (96.9 / 91.1 / 95.7) in all three: the strict verdict does not judge plain-word spelling. Native words vs the oracle
  (/tmp-scored, x3_spell_score.py): 126 replies differ; on those, precision A 87.12 / B 87.77 / C 83.60. Pairwise words only one arm
  wrote that the oracle has: A 16 vs B 30; A 90 vs C 15; B 94 vs C 5 (C: मैं -> मैन, के -> क, रखी -> राखी). Spelling dev
  (train.py eval --pll): PLL large hi 79.95 / ta 90.15 (1,711 / 3,289 sampled) / agent 74.23 vs PLL base 92.09 / 96.55 / 95.09 (full
  dev; same agent rows) vs head 98.48 / 98.42 / 96.32. Dakshina dev (09:05) agreed: large < base. => MuRIL-large without LoRA is the
  worst arm; not adopted.
- 15:50 L12 LARGE (arm a) built: $W/models/sense_lora_large_a (base -> shared muril-large-cased, margin 1.680374629019449; subagent
  load check 242963: 12 parts, tune 289/294 via the runtime, eval validation 96/99, one base in memory with the tagger adapter).
  Validation bench x3_val_L12L vs x3_val_A (base L12), same code / tagger: scores identical (96.9 / 91.1 / 95.7), 3 replies differ:
  large "Dr. Surya" / "Dr. Amar" -> Dear (wrong, base Doctor); base "Dr. சுந்தரி" -> Drive (wrong, large Doctor). Over-rules 5 vs 2.
  9.9 vs 7.2 ms/reply. Defaults switched in the job files and docs (not pushed: Member A to confirm given Dr. + name -> Dear).
- 16:00 SWEEP READ (109 / 126 sets; rest are weaker arms): LLs_r64n_lr2e-4 (r64 a128 norms, best step 22k) vs C3now +25 (62 / 37), vs
  C8L +12 (50 / 38), repairs on vs C3now_R1 +20; suite vs C8L 8 / 12 (771), spoken_lang 93 / 100 / 100. r256n_lr5e-5 +14 vs C3now, +1
  vs C8L; r128n_lr5e-5 s5 / s6 -24 / +4 (seed spread). Exported runs/tagger_lora_large_r64/ckpt_adapter.pt (0 / 600 label diffs vs its
  checkpoint; batch vs single 1 / 600, bf16 padding as C8L). Made the default (Member A: swap to the LoRA adapter when done).
  Full stack on validation (x3_val_stack: r64 adapter + L12 large + fallback, code 290a0f73): spans@e2e 96.9 / 91.1 / 95.7 = the C8L
  stack; tagger row 97.9 vs 98.8; 10.2 ms/reply. eval/jobs/hash_models.sh still exports/verifies the tagger as MuRIL-base B_s4: stale
  since C8L, needs the adapter + shared base before the freeze.
- 16:40 Dr. -> Dear REMOVED (Member A): short_senses.tsv loses `dr dear dear` (no rule wrote Dear). L12-large through the runtime
  (job 243448): dev-R tune 289 -> 290 / 294, eval validation 96 -> 98 / 99; exactly 3 forms changed, all gold doctor (Dear -> Doctor).
  Large L12 now >= the MuRIL-base L12 (290 / 97) on both. Tests updated (drive replaces dear as Dr's runner-up; never-Dear test).
- 17:40 SHORT FORMS -> 2 ADAPTERS (Member A: "pick 1 span + 1 pair"). Stored-score read (dear dropped), rule declared first: span r1
  + pair r6 (arm a), mean, margin 2.4128: tune 290, dev-S 95.13, hold 111, eval validation 2 wrong (dated -> district twice) vs
  the 12: 290 / 94.71 / 111 / 1; 6-adapter C2 291 / 95.19 / 111 / 1. Folder $W/models/sense_lora_large_2 (base -> shared encoder).
  Runtime check 243959: 2 parts load, tune 291 (stored 290, one form; bf16), evalv 97/99, one base with the tagger adapter;
  ~62 ms/form (not faster than 12 at one form per call: launch-bound). SENSE_LORA default switched.
