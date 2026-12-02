# Escalation layer + LoRA reader: full context (as of 2026-11-04, 17:45 UTC)

Everything about the "safety net over our model": what it is, what we tried, what failed, what worked, what is running
right now, and what is open. Code lives on branch `member_b/eval-v2` in the worktree `/home/ubuntu/member_b/interiit/rime-wt`
(UNCOMMITTED; Member J has not asked for a commit). Earlier history of the whole project is in `HANDOFF.md`.

---------------------------------------------------------------------------------------------------------------------
## 1. The idea

Pipeline today: MuRIL+CRF tagger (V2) marks spans and their reading language -> rule renderer (p3lib, App. B
conventions) reads them -> TTS. The renderer reads ~99% of spans right, but it is a pile of regexes: an unseen format
("500/-", "4.5k", "90-வது", "T-20") either fails to parse or, worse, parses wrongly with confidence.

The escalation layer catches the tail instead of adding more regexes:

1. **Confidence** = CRF marginal (forward-backward) of the V2 tagger per word; per-class threshold tau from Youden's J on
   the 17.8k V2 test predictions (`normaliser/escalate/thresholds.tsv`).
2. **Escalate** a span when: its type confidence < tau (`conf`), the rules could not parse it (`parse`), it is a dotted
   short form the tables don't know (`abbr`), or a low-confidence plain word that looks like a number/short form
   (`plain`). Never PHONE / ID / EMAIL / NAME.
3. **Read** it with a small LLM (Gemma 4 E4B-it) under an **xgrammar grammar** that only allows spoken words in the
   right script (per-tag open grammars: script classes + the renderer's number/unit vocabulary; MAX 16 words; letters
   never mix with words), k=5 samples at temperature 0.7, prompt = rules + few-shots + the span marked in a 10-word
   context window.
4. **Rerank** the k candidates with MuRIL pseudo-log-likelihood in the sentence context (LAM 0.2), after dropping
   candidates that leak digits/symbols or repeat context words.

Rate: 0.85% of spans escalate (2,943 of ~350k words in the 17.8k test replies): conf 2447, parse 254, plain 238, abbr 4.
Member A's WFST is NOT used here; xgrammar plays its role.

Pitch: rules for the 99% that is predictable, a learned, grammar-constrained reader for the tail; every output
traceable to a span and a reason.

---------------------------------------------------------------------------------------------------------------------
## 2. Code map

| path | what |
|---|---|
| `normaliser/escalate/escalator.py` | decide() (which spans, which reason), read() (propose -> filter -> rerank), Tamil suffix split, context-leak filter |
| `normaliser/escalate/propose.py` | HFProposer (batched, per-row grammars, per-pair prompt-prefix KV cache, OOM halving, optional LoRA adapter, n_shots), VLLMProposer, FakeProposer |
| `normaliser/escalate/grammar.py` | per-tag EBNF builders (`build(tag, lang, pair)`), `leaks()` |
| `normaliser/escalate/prompt.py` | SYSTEM rules (10), 28 few-shots, `messages(words, start, end, pair, tag, lang, n_shots)` |
| `normaliser/escalate/rerank.py` | MuRIL PLL reranker |
| `normaliser/escalate/thresholds.tsv` | per-class tau |
| `frontend_pipeline/eval/escalation/thresholds.py`, `tail_dump.py` | compute tau; dump the real escalations (`outputs/escalation/tail.jsonl`) |
| `frontend_pipeline/eval/escalation/proposer_eval.py` | the Kaggle eval: 150 eval_v2 facts, tight vs generic grammar, k samples, progress + partial checkpoint |
| `frontend_pipeline/eval/escalation/kaggle/{run.py,push.sh,kernel-metadata.json}` | Kaggle smoke kernel `<owner>/p3-escalate-smoke` (code arrives as private dataset `rime-escalate-src`) |
| `frontend_pipeline/eval/escalation/lora/build_data.py` | LoRA data: train/val/test sets, sentence-disjoint |
| `frontend_pipeline/eval/escalation/lora/train.py` | LoRA fine-tune (peft r16, answer-only loss, early stopping, curve.json) |
| `frontend_pipeline/eval/escalation/lora/evaluate.py` | run base or adapter over the test sets; accuracy by set/pair/tag/lang/unseen |
| `frontend_pipeline/eval/escalation/lora/report.py` | side-by-side report.md (base vs LoRA + loss curve) |
| (removed 2026-11-29) | SageMaker job launcher |
| `frontend_pipeline/eval/escalation/lora/jobs/esc_lora.sh` | The cluster job (same recipe) |
| `frontend_pipeline/adapter.py` | `to_render(..., report=)` hook that reports spans the rules could not read |
| `outputs/escalation/lora_data/` | the built dataset (24 MB) |

---------------------------------------------------------------------------------------------------------------------
## 3. Timeline: what we tried, what failed, what worked

### Kaggle smoke runs (2x T4, Gemma 4 E4B-it bf16, 150 eval_v2 facts + 60 real tail spans)

| run | result | lesson |
|---|---|---|
| v4 (first full run) | 2-6% accuracy | **FAILED**: xgrammar masked Gemma 4's turn-end token `<turn|>` (id 106), so the model never stopped and filled the 16-word budget with the rest of the sentence. Prefix-rescored it was 81% rerank / 88% oracle. Fix: stop ids from generation_config ([1, 50, 106]). |
| v5, v6 | never finished | stale sessions hit the 2-GPU-session cap; Kaggle has no per-version cancel, only whole-kernel delete. |
| v1 (recreated kernel, full fix set) | tight 90.0 rerank / 91.3 oracle / 94.0 prefix; generic 70.7 | **WORKED**. 34 s/span, 3.5 h. Zero leaks, zero empties. |
| v2 (batched + prefix cache) | 89.3 / 90.7, 30.7 s/span | correct but **no speed-up on T4**: T4 has no bf16, so compute is emulated and batching cannot help. The same code does 0.86 s/span on an L40S. |

Our-side bugs found by reading the v4/v1 misses (the user's instruction: "they are likely some mistake from our side"):
- Gold/scorer: eval gold typed 5G as "पाँच ग्राम", ordinals 2-வது / 90-வது as plain numbers, scorer rejected "सौ रुपये"
  (only "एक सौ रुपये"), 50' (football minute). Fixed in the LoRA evaluator (`widen()`); eval gold itself untouched.
- Prompt: the marker alone let the model start reading at an *earlier* number of the reply; the whole reply as context
  made it *answer* the reply ("3 baje ... ek ghanta pehle reminder" -> "दो बजे"). Fix: "Span:" line first, 10-word
  window, 10 explicit rules (lakh/crore, k, dd/mm, ordinals, money, units, letters+numbers, short forms), 28 few-shots
  each targeting an observed failure (14 used, same pair first).
- **Contamination**: 6 of those few-shots reuse eval_v2 replies. The LoRA evaluator drops them; proposer_eval does not.
- `plain` rule escalated every sentence-final "bro." as a dotted short form (215 of 534). Fixed (vowelless core / digit
  next / Capital+lowercase-next). PLAIN tau 0.959.
- LETTERS grammar blocked Devanagari letter names ("जी एस टी"). Rewritten.
- **Production conf path never passed the tagger's type to the prompt** (generic prompt = 70.7 vs tight 90). Fixed:
  `hint` / `lang_hint` reach the prompt while the grammar stays open.
- Tamil case suffix glued to an English time ("11:30-க்கு", "7 am-க்குள்ள") was read as "eleven thirty ku". Now split
  off before reading and appended after (`split_suffix`), as the renderer does.
- One real leak in the tail ("52 mm (2.0 in)" -> whole Tamil sentence; MuRIL PLL likes fluent long text). Added
  `context_leak()` (>= 2 context words or far too long) before rerank.
- The eval printed nothing for 3 hours (Kaggle API shows no log while running). Now progress + ETA every 16 spans and a
  `.partial.jsonl` checkpoint.

Remaining genuine model misses on v1 (5 of 150): "INR" expanded literally, "7 baje" -> "सुबह सात बजे" (invented word),
2.5 crore as "दो दशमलव पाँच" (not "ढाई"), "14.5 L" without rupees, "312-ல" digit by digit. Tail (60 real escalations):
~50 good, often where the rules produce garbage ("50+" -> "पचास से अधिक", "10th, 12th" -> "दसवीं बारहवीं", "7-5-- 1991"
-> "सात मई उन्नीस सौ इक्यानवे"); bad: Tamil nonsense twice ("9" -> "நொது"), "750+" lost पचास, hashtag dropped.

Grammar design decisions (verified with 40 probes against the real tokenizer): per-tag OPEN grammars (script + renderer
vocabulary as alternatives), not closed templates. Closed vocab covers 99% of en/hi amounts but 16% of Tamil amounts
(agglutinative) and parse-failure spans need unit words. hi/ta readings may contain lowercase Latin (romanised,
transliterated downstream).

### LoRA fine-tune (Member J, 2026-11-04 evening: "train it and test it, make sure there is NO overfitting")

Data (`build_data.py`, 24 MB):
- train 24,027 spans = 10,044 gold template fills (`item_to_case`, canonical readings; templates split by
  `tpl_split(markup)` md5 so test templates are never seen filled) + 13,983 rule-rendered spans from the tagger's TRAIN
  split of gemma_v1 (confident parses only). Hindi 12.8k / English 9.4k / Tamil 1.8k.
  Tags: DATETIME 7006, CARDINAL 6699, MONEY 5749, MEASURE 4144, RANGE 416, **ORDINAL 13, LETTERS/ABBR/plain 0**.
- val 516 (dev templates).
- tests, all sentence-disjoint from train by hash: eval_v2 904 facts (6 few-shot replies dropped), scorer_val 818
  spans with HUMAN accepted readings (NeMo/Svara/Proteno; 311 Tamil; the only data not written by us), synth 365 (test
  templates), tail 120 real escalations (no gold; readings printed). Each test row carries `seen_surface`; the
  "unseen_surface" slice is the generalisation number.
Recipe: Gemma 4 E4B-it, LoRA r16/alpha32 on q/k/v/o/gate/up/down of the text tower only, lr 1e-4 cosine, bs 16,
answer-token loss, eval every 100 steps, early stop patience 2, best-val adapter. Prompt for the LoRA = SYSTEM rules +
query, NO few-shots (780 tokens vs ~1,650; inference 0.41 vs 0.66 s/span).

| attempt | outcome |
|---|---|
| SageMaker ml.g6e.xlarge | waited 80 min for capacity, never started -> stopped |
| SageMaker race (xlarge/2xlarge/4xlarge/8xlarge) | 8xlarge started; **train FAILED**: `attn_implementation="sdpa"` rejected by Gemma 4's audio tower. The job continued to the base eval: **base 14-shot on 904 eval_v2 facts = 93.6 rerank / 94.8 oracle / 89.3 unseen, 0.86 s/span**; then **OOM** on scorer_val at 16 spans x 5 samples. |
| SageMaker relaunch (fixed loader; 8xlarge/2xlarge/4xlarge) | still Pending for capacity since 15:50 UTC; carry pre-OOM-fix code (training fine, LoRA eval would OOM on scorer_val). Backup only. |
| The cluster smoke 151124 (debug) | FAILED: wrong model path (E4B is in shared `workdir/models/gemma-4-e4b-it`, not `member_b/models`) |
| The cluster smoke 151146 (debug, 200 rows) | **WORKED** end to end: 26 steps, 2.7 min; LoRA 97.5 vs base 90.0 on 40 eval_v2 items (unseen 95.5 vs 81.8); synth 87.5; scorer_val 42.5. 4.6 s/step at bs16 x 780 tokens. |
| The cluster full 151155 (standard, GRAD_CKPT=0, 2 epochs -> 1) | FAILED in 3 min: OOM without gradient checkpointing (80 GB is not enough for 16 x 780 tokens x 262k-vocab logits). Billed for the requested 4 h (~16 credits). My mistake. |
| **The cluster full 151162** (standard, GRAD_CKPT=1, 1 epoch, walltime 4 h) | **RUNNING** since 16:34 UTC on gpuNNN; at 17:36 half an epoch, train loss 0.020, val loss falling 0.104 -> 0.027 (no memorisation so far). ETA: training ~18:40, report ~19:10 UTC. |

Fixes made along the way: batched generation with one grammar per row (xgrammar takes a list; HF expands prompts k
times in order); per-pair prompt-prefix KV cache ([prefix][pads][query], positions from the attention mask; verified
identical greedy output on Gemma 3 270M with its 512-token sliding window); OOM -> halve the batch and retry; LoRA
targets restricted to `language_model` modules; `warmup_ratio` -> `warmup_steps` (transformers 5.x).

How to read the LoRA gain honestly: the base's eval_v2 misses are CONVENTION mismatches ("तीसरी अक्टूबर" vs "तीन
अक्टूबर", "1.75 L" as decimals instead of "पौने दो लाख"). The training readings come from our own renderer, which also
defines the scorer's accepted set, so the LoRA learns the house style the scorer rewards. eval_v2 is sentence-disjoint
but distribution-close to the templates. scorer_val is the real external test; the smoke LoRA got 42.5 there (misses
are Devanagari-digit years with a case word, "१९९० का"). Judge the full run on: eval_v2 all + unseen, scorer_val,
val-loss curve, and the tail side by side.

### Other things settled today
- Rulebook opinion: six accreted layers, ~2,950 lines, 130 regexes, 50 case tests. Output quality fine (real misses
  ~0.7%), structure is the overfit risk. Decision: freeze it after PR #5; route what it cannot parse to escalation.
- PR #5 (`member_b/scorer-tamil` -> `member_b/eval-v2`, Tamil-aware scorer + UPI renderer fix) touches `adapter.py` in
  different hunks from our `report` hook; merge is clean.
- Proposed small change (not built yet): a **round-trip check** on every rule reading (spoken words -> digits must
  equal the span's digits; mismatch -> escalate). Catches confident misparses like "500/-".
- Encoder-as-reader (MuRIL) rejected: an encoder cannot generate readings; the LoRA'd E4B at 0-shot under grammar IS the
  "trained model with constrained output".

---------------------------------------------------------------------------------------------------------------------
## 4. Infrastructure facts (hard-won)

- **Kaggle**: CLI at `/home/ubuntu/.venvs/tools/bin/kaggle`; API shows NO log/output while a kernel runs (web UI only);
  `kaggle kernels output owner/kernel/<version>` fetches a specific version; 2 GPU sessions max, no cancel, whole-kernel
  delete only; T4 has no bf16 (Gemma in bf16 runs emulated: 30 s/span, batching useless). 30 GPU-h/week.
- **SageMaker (a second account)**: account details redacted, image (redacted) (torch 2.13, transformers 5.17 -> upgrade in a layered venv), bucket
  (bucket redacted). g6e capacity is scarce: launch several sizes and stop the losers (Pending is
  free). HF_TOKEN for gated Gemma comes from the HF CLI login, never printed.
- **The cluster**: this server can now ssh as `user@login.example.org` (new account; the old `user` is busy).
  Same workdir `/path/to/workdir/member_b` is writable. Python: `/path/to/anaconda3/envs/main/bin/python`
  (torch 2.11, transformers 5.16, peft, xgrammar, rapidfuzz). `submit/jobstatus` need `bash -lc`. No internet on compute.
  Billed on REQUESTED walltime: size on the free `debug` queue first (that is what saved us twice and what I skipped
  once at a cost of ~16 credits). The permission classifier here blocks `jobcancel` and `rm -rf` over ssh.
  Bundle: `member_b/esc_lora_bundle/{rime,data,wheels,logs,out,out_smoke}`.
- Gemma 4 facts: multimodal checkpoint (audio/vision towers reject sdpa; load with the proposer's `_load_causal`);
  stop ids [1, 50, 106]; vocab 262,144; 42 layers, 2 KV heads (KV cache is tiny); sliding window 512 on 35 layers.

---------------------------------------------------------------------------------------------------------------------
## 5. Open items, in order

1. Read the cluster 151162's `out/report.md` (base vs LoRA on eval_v2 / unseen / scorer_val / synth / tail + loss curve).
   Decide: LoRA as the escalation reader (and how to route: LoRA for read-type hints, base few-shot for LETTERS/plain
   until the data covers them) or stay with few-shot.
2. Better training data (Member J: "later"): ordinals, letters/acronyms, short forms, plain words from the renderer's own
   readers; more Tamil (7% now); fix the gold typing issues in eval_v2 or keep `widen()`.
3. Round-trip verifier on rule readings -> escalate on mismatch.
4. `esc` stage in `eval_v2.sh` on the cluster with the chosen reader (vLLM, A100: expect tens of ms per span).
5. Commit the escalation work to `member_b/eval-v2` when Member J says so (message prepared: "Escalation layer: CRF marginals,
   per-class thresholds, xgrammar grammars, Gemma 4 proposer + MuRIL rerank, esc bench stage"); rebase on PR #5.
6. Docs/LOGBOOK: `docs/` still describes the pre-prompt-v2 design.
7. SageMaker: three pending jobs (`p3-esc-lora-2026-11-04-21-18-40 / 21-19-33 / 21-20-23`) still waiting for capacity;
   stop them once the cluster reports (needs Member J's yes), or let them serve as backup.
