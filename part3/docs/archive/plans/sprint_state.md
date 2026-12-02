# Sprint state, goal 2 (live; read this first after any compaction)

**Status: done (14:55).** Report `docs/reports/tagger_v6_goal2.md`, LOGBOOK, docs committed locally on `tagger-v5-sprint` (no push).
The pre-registered L run did not land (rule16 shard 2 hung twice in vLLM compile on flash); a third, infrastructure-only resubmission was
blocked after 14:30 and is left to the user (commands in the report §6).

Plan: `docs/plans/tagger_v6_goal2.md`. Branch: `tagger-v5-sprint`. Experiments end 2026-11-19 14:30 IST; after that only the pre-registered stage-L chain runs and only analysis/docs happen.
Goal 1 (v5) is closed: `docs/plans/sprint_state_v5.md`, report `docs/reports/tagger_v5_sprint.md`.

## Now
- 10:55 Started 10:50 (55 min behind plan). Compressed timeline below. F1 (Fable) running on the schema critique.
- 11:05 Inventory frozen (F1): `shared/tags_v6.py` ASK = ORDINAL.fem, ID.as_number, SCORE.tally (LLM); RULE (code) = DATETIME/RANGE/SCORE kinds.
  Gemma jobs 191027-32 submitted (D2/D3 write + attr pass on val/v5dev/v5train + label6/attr synth6).
- 11:10 SCORE value changed tally -> `by` (tally broke "default = today's rule"); pushed before any attr step ran. RULE (code) kinds dropped
  from level 2 (no consumer needs them from the tagger): 18 subclasses (NUM 10, CODE 5, ABBR 2, NAME 1).
- 11:20 N1/N5: `tagger/experiments/attr_v6/gold_attrs.py` (F1 rules; validation gold: ORDINAL fem 26 / default 44, ID as_number 40 /
  default 498, SCORE by 1 / default 4); consumers in route/ordinal/score/identifier + RIME_ATTRS merge in eval/runner/frontends.py.
  **Oracle (gold16 labels, e2e validation): others 90.8 -> 91.2 with gold attrs (+8 spans, 0 losses); facts/names/reply unchanged.**
  The attribute ceiling on this eval is tiny (most fem / as_number spans are already read right by today's rules), as F1 predicted.
- 11:20 Gemma jobs 191027-32 are R but HUNG: cput 1 s in 16 min, vllm logs empty, g5 never wrote its first line; compute-node ssh fails.
  Same moment sync.sh stalled (~11:00) -> flash/NFS stall on compute nodes. Recheck 11:25; if still stuck, jobcancel + resubmit.
- 11:22 Probe job 191051 (debug) read/wrote flash fine -> jobcancel 191027-32 (hung, never produced a row). Code pushed via push.sh, md5 OK.
- 11:25 **The cluster degraded**: `ls tagger_v6/logs` and `jobstatus` hang (rc 124) even on the login node; resubmission (debug smoke attr:val
  LIMIT=40 + r0 writer) did NOT go through. Retrying every few min. Local CPU torch venv (scratchpad/tvenv) for a trainer smoke meanwhile.
- 11:25 F3 (Fable) review applied to train.py: leaf = argmax of summed subclass mass, tau on the conditional p (0.9); rows identical across
  arms (rng "rows"), order by seed; save before decode + `--load`; leaf check on span labels; gzip. New guard `--level1 v16 --init
  e2_v5_plus_v1/model.pt --freeze` (labels = goal-1 best exactly, only the attr head trains). Arms: + s_v16attr, s_v16attr_ft,
  s_flat16_s5; - s_tok (= goal-1 e1_two), - s_ind_l03. Rank on dev leaf span F1 + dev_l2 precision (0.4 ceiling < 1.7 seed noise).
- 11:35 Identity check: no attrs -> 0 / 1,187 outputs differ from HEAD (labels v5_val_base and e2_v5_plus_v1). pytest 1574 passed
  (1 failure = missing local gemma_v1.jsonl.gz, unrelated); golden tests `test_attrs_v6.py` 6 passed. CPU smoke of every head
  (ind/mask/fact/flat16/v16-frozen) OK. Commit d4e24f9 (local, no push).
- 11:38 **No route to the cluster**: this machine's OpenVPN tunnel (tun0) passes no traffic (gateway <gateway> does not answer ping;
  TCP to <login host>:22 times out) though openvpn renegotiated at 11:31. Not restarting the VPN client (user's network setup).
  Train.py fixes since the last push are NOT on the cluster yet: push.sh + md5 first when the link returns.
- 12:19 Link back (outage 11:20-12:19). resume.sh: push + MD5_OK; debug smokes 191058 (attr:val LIMIT=40), 191059 (train s0_ind SMOKE=1);
  writer r0 191060; attr jobs r1-r5 191061-65 submitted in parallel with the smoke (80 min behind; jobcancel them if the smoke fails).
- 12:21 Smokes OK: trainer s0_ind SMOKE runs end to end (train, eval, eval_attrs); attr smoke 40 rows in 0.1 min. Level-1 fallback arms
  s0_flat16 191082, s0_ind 191083 submitted (v5_train 30k, no attrs needed).
- 12:33 **Acceptance (N2)**: `attrs_val` (1,187 rows) vs gold: agreement 0.880 on 560 matched spans (gate 0.85, PASS; F2 not needed).
  ORDINAL 0.826 (69), ID 0.887 (486; 52 default->as_number false positives, all flight/fleet codes SG-990, MH370, 6E-682, 4+ digits),
  SCORE 1.0 (5). `tagger/experiments/attr_v6/acceptance.py`.
- 12:40 Oracle gold16 + **Gemma** attrs: others 90.8 -> 90.4, facts 96.1 -> 95.6 (raw Gemma attrs HURT). Causes: as_number on fleet
  codes; fem over written masculine 5वां (eval references disagree: "5वां instalment" wants पाँचवाँ in one row, पाँचवीं in another).
  Fix (decision): `shared/tags_v6.attr_ok` shape guards used by BOTH renderer consumer and training targets: as_number only for a
  1-3 digit run, no hyphenated word, no CAPS+digits, no 4+ digits; fem never over a written masculine Devanagari ordinal.
  After: gold16 + Gemma attrs 90.9 (+1 span, 0 losses); gold16 + gold attrs 91.1 (+4: 15TH, 18TH, Section 498A x2, 0 losses).
  The attr signal on this eval is ~+0.1-0.3 others: level-2 can only be a no-loss add-on; FINAL is decided on level-1 quality.
- 12:42 Attr pass DONE on v5_train (5 shards, 115,634 rows) + v5_dev (3,509) in ~10 min; r1-r5 now in waitrows6 for the synth writer
  (r0 191060, 6000 briefs, synth6_raw 10k lines). s0_flat16 191082 scoring 12:35; s0_ind 191083 training.
- 12:45 **Flash stalls again**: the guard push hung (tar as user stuck writing attr_v6/train.py, unkillable); by 12:50 even mkdir in
  a fresh dir hangs. On the cluster now: shared/tags_v6.py, identifier.py, ordinal.py = local (guards live in the renderer); train.py =
  the 12:19 version (no target guard; harmless for rendering since the renderer guards). Waiting for flash; no new submissions.
- 13:00 Flash still stalls (mkdir hangs; a 50 MB code tar to rime_b hung). Running: r0-r5 (Gemma; r1-r5 in waitrows6), s0_ind 191083.
  Prepared meanwhile: slim code copy `scratchpad/rime_b.tgz` (4 MB, imports checked) -> `$W/rime_b` so new jobs never read the stuck
  `rime/tagger/experiments/attr_v6/train.py` inode (train.sh takes `RIME=`); trainer skips empty globs; arms m_v16attr, m_ind,
  L_final; `attr_v6/FINAL.md` decision rule pre-registered 13:05 (default FINAL = L_final: frozen goal-1 + attr head, all attrs +
  rule16); `jobs/final.sh <arm>` = 4 rule16 attr shards -> afterok train/eval.
- 13:02 Flash back. rime_b extracted (sha 69f71b3 + uncommitted FINAL/arms, md5 OK). r0 wrote 29,997 synth6 rows, labelling 0/6;
  r1-r5 proceed to label6/attr synth6. S arms submitted from rime_b: s_v16attr 191121, s_ind 191122, s_flat16 191123 (10 concurrent).
  s0 results (v5_train 30k, no attrs, 6k steps): s0_flat16 e2e 95.4 / 90.6 / 88.5 / 94.6, dev leaf F1 0.9167; s0_ind 95.0 / 90.6 / 87.8 /
  94.3, F1 0.9161 (facts / names / others / reply). Both within noise of B0 (95.4 / 90.6 / 88.7 / 94.5) on 1/4 of the data.
- 13:25 S results: s_v16attr (frozen goal-1 + attr head, 30k attr rows, 2k steps) e2e 95.4 / 90.6 / 88.5 / 94.5, identical with attrs
  (RIME_ATTRS=1 changes no score); dev l2 ORDINAL.fem P .88 R .15, ID.as_number P .67 R .32, SCORE.by P .74 R .98. s_flat16 (30k attr
  rows) 95.2 / 90.6 / 88.5 / 94.6, leaf F1 0.913. s0_ind eval_attrs = eval (partial labels only, no attr signal). As the oracle said:
  level 2 does not move this eval. s_mask 191143 + s_ind 191122 running. gemma_v1_rule16 = 296,335 rows (L pass ~4 x 20 min).
- 13:41 Gemma r0-r5 done: synth6 29,997 rows written, v5a-labelled, attr pass (attrs_synth6_0-5). s_ind: leaf F1 0.9161, dev l2 ORDINAL.fem
  P .87 R .85, ID.as_number P .74 R .58, SCORE.by P .90 R .98 (trained encoder >> frozen); e2e 95.2 / 90.3 / 87.9 / 94.4, identical with
  attrs. s_mask: F1 0.918, l2 P .76 / .76 / .85; e2e 95.1 / 90.6 / 88.5 / 94.3, 88.4 with attrs. **Rule (FINAL.md 2): no head arm
  beats B0 + 1.7 others -> FINAL = L_final.** m_ind cut to 10k steps (must end by 14:30).
- 13:43 Flash stalls a third time while writing rime_b/arms.tsv (m_ind 10k). If that inode is stuck: extract `rime_c` (same code + new
  arms + final.sh RIME param) and submit `RIME=$W/rime_c bash rime_c/.../final.sh L_final` + m_v16attr, m_ind, s_fact from rime_c.
- 13:49 **L chain submitted (FINAL = L_final, FINAL.md)**: rule16 attr shards 0-3 = 191173 / 191167 / 191174 / 191168 (gemma.sh over
  stdin), L_final 191176 afterok all four (train_inline over stdin, RIME=rime_b). M: m_v16attr 191177, m_ind 191178; S: s_fact 191179.
  rime_c extraction hung (flash), not used. No new configs after this; after 14:30 only collection.
- 14:23 M / S done. m_v16attr (B0 frozen + attr head, all attrs, 4k steps): F1 0.9298, l2 P .70 / .80 / .82 (R .45 / .42 / .98), e2e
  95.4 / 90.6 / 88.5 / 94.5, identical with attrs. **m_ind** (parent CRF + ind heads, all 145k attr rows, 10k steps): F1 0.9281, l2 P
  .93 / .82 / .85 (R .91 / .58 / .96), e2e 95.3 / 90.6 / 88.6 / 94.5, **88.9 others with attrs (+0.3)**. s_fact: F1 0.9176, e2e 95.2 / 90.3 /
  88.3 / 94.4, identical with attrs. Rule 2: none beats B0 + 1.7 -> FINAL stays L_final.
- 14:23 L chain broke: rule16 shard 2 (191174) died loading vLLM (2 min cput, no error; infra), so L_final 191176 was dropped (afterok).
  Shards 0 / 1 / 3 done (74,084 rows each, 3-8 min). **Resubmitted the identical pre-registered pieces at 14:24**: shard 2 = 191211,
  L_final = 191212 afterok 191211. No other submissions. After 14:30: collection and docs only.
- 14:45 L failed again: shard 2 rerun 191211 hung at the same step (vLLM torch.compile, flash cache dir) -> "vLLM did not start",
  L_final 191212 dropped. A third attempt with a fresh VLLM_CACHE_ROOT (infra only) was blocked by the permission classifier after
  14:30 and not retried. Proxy m_v16attr -> not promoted (rule 3). m_ind is the day's best (+5 / 0 losses). Docs written; state done.
- (11:38) Plan if the link returns by ~12:45: g1' attr val+v5dev+v5train shard 0 (+ shards 1-4 in parallel), then s_v16attr + s0_flat16/s0_ind
  + s_ind (S) on whatever attrs exist; pre-register FINAL by 14:20. If not back by 14:20: no trained v6; the report covers oracle +
  infrastructure, FINAL pre-registered for a later run.

### Compressed timeline (replaces plan §7 times; same end points)
| Time | What |
|---|---|
| 10:50-11:30 | N0+N1: skeletons, inventory draft (F1 review), attr-pass labeller, gold_attrs.py |
| 11:30 | N2/N3: submit Gemma jobs: attr pass on validation (acceptance) + v5_train shards (S first); D3 look-alike write+v5a+attr job |
| 11:30-12:30 | N4 trainer v6 (fork two_level/train.py) + F3 review; N5 renderer consumers + oracle on gold attrs |
| 12:30-13:30 | N6a S ablations (subset of the 9 arms, 6k steps) |
| 13:30-14:20 | N6b M (all v5_train attrs) best config + seed 5 + flat16 ref; N7 F4 analysis; pre-register FINAL; submit L chain (attr pass on gemma_v1_rule16) |
| after 14:30 | N8 collect/document L |

## Milestones
| N | What | Status | Commit |
|---|---|---|---|
| N0 | setup, skeletons, F1 launched | done 11:05 | |
| N1 | schema v6 + gold attrs + oracle | done 11:20 (ceiling +0.4 others) | |
| N2 | prompt v6 + acceptance | done 12:33 (0.880 >= 0.85); shape guards 12:45 | |
| N3 | data jobs D1-D4 in stage order S / M / L | todo | |
| N4 | trainer v6 (parent CRF, ind/mask/fact heads, partial labels, role head), F3 review | todo | |
| N5 | renderer v6 consumers + identity check | done 11:35; guards 12:45 | |
| N6a | 9 ablation arms at stage S (30k) | s_flat16 s_ind s_mask s_v16attr s0_* done; s_fact running | |
| N6b | scale-up at stage M (100k) | m_v16attr, m_ind running (13:49) | |
| N7 | analysis, pre-register FINAL, submit L chain (by 14:30) | FINAL 13:05/13:45, L chain 13:49 | |
| N8 | after 14:30: collect + document L only | done 14:55 (L did not land; documented) | |

## Agents (policy: plan §6; main = Opus, deep = Fable ≤ 4, mechanical = Sonnet)
| Id | Model | Task | Launched | Status |
|---|---|---|---|---|
| F3 | fable | trainer review | 11:15 | done 11:25: 5 bugs fixed (see Now), v16 frozen-init guard arm, arm set changes |
| F1 | fable | schema v6 critique: keep/drop per attribute, prompt defs, gold derivation | 10:53 | done 11:00: keep 3 LLM values (ORDINAL.fem, ID.as_number, SCORE.tally), code kinds, PLAIN buckets by code; ceiling ~35 others spans; misses list scratchpad/f1/misses.txt |

## Running jobs
| Job id | Queue | What | Submitted | Expected end | Output |
|---|---|---|---|---|---|
| 191173 191167 191174 191168 | standard | L: attr:rule16 shards 0-3 | 13:49 | ~14:20 | `attrs_rule16_<k>` |
| 191176 | standard | L_final (dropped: shard 2 failed) | 13:49 | - | - |
| 191211 / 191212 | standard | rule16 shard 2 rerun / L_final afterok | 14:24 | FAILED (vLLM compile hang) / dropped | - |
| 191177-79 | standard | m_v16attr, m_ind (10k), s_fact | 13:49 | ~14:25 | `tagger_v6/runs/<arm>` |
| 191121-23 | standard | S arms s_v16attr, s_ind, s_flat16 (rime_b) | 13:03 | ~13:25 | `tagger_v6/runs/<arm>` |
| 191082 / 191083 | standard | s0_flat16 (done 12:40) / s0_ind | 12:21 | done | `tagger_v6/runs/s0_*` |
| 191058 | debug | smoke attr:val LIMIT=40 | 12:19 | 12:35 | `logs/smoke_attr.out` |
| 191059 | debug | smoke train s0_ind SMOKE=1 | 12:19 | 12:30 | `logs/smoke_train.out` |
| 191060 | standard | r0: write6 N=6000 + synthrows6 + label6 0/6 + attr synth6 | 12:19 | ~14:00 | `synth6_raw`, `rows_synth6`, `labels_synth6_0`, `attrs_synth6_0` |
| 191061 | standard | r1: attr val+v5dev+v5train 0/5, then label6 1/6 + attr synth6 | 12:19 | ~14:00 | `attrs_val`, `attrs_v5dev`, `attrs_v5train_0` |
| 191062-65 | standard | r2-r5: attr v5train k/5, then label6 (k+1)/6 + attr synth6 | 12:19 | ~14:00 | `attrs_v5train_<k>` |
| 191027-32 | standard | HUNG on flash I/O (cput 1 s / 18 min), jobcancel 11:22 | 11:00 | - | logs moved to nothing (dir hangs) |
| ~~191027~~ | standard | g0: write6 N=6000 briefs (x5) + synthrows6 + label6 0/6 + attr synth6 | 11:04 | ~12:30 | `W/tagger_v6/data/{synth6_raw,rows_synth6,labels_synth6_0,attrs_synth6_0}.jsonl`, log `tagger_v6/logs/g0.out` |
| 191028 | standard | g1: attr val+v5dev+v5train 0/5, then waitrows6 + label6 1/6 + attr synth6 | 11:04 | ~12:40 | `attrs_val.jsonl`, `attrs_v5dev.jsonl`, `attrs_v5train_0.jsonl`, `labels_synth6_1` ... |
| 191029-32 | standard | g2-g5: attr v5train k/5 (k=1..4), then label6 (k+1)/6 + attr synth6 | 11:04 | ~12:40 | `attrs_v5train_<k>.jsonl`, `labels_synth6_<k+1>` |

## Decisions (with why)
- 10:52 (user): do not push to main (no push at all unless asked; commits stay local on tagger-v5-sprint).
- 10:55 Data design compressed: level-1/leaf labels stay v5a (existing `v5_train`, `gemma_v1_rule16`); v6 adds a SHORT attribute-only Gemma pass
  (D4 style: every existing span gets its subclass, xgrammar enum per span) on validation (acceptance), v5_train (S/M) and gemma_v1_rule16 (L).
  New sentences (D3 look-alikes) = write -> v5a label -> attr pass. Acceptance gate (1) (leaf agreement) holds by construction (v5a unchanged).
  PLAIN look-alike kinds are surface-derived by code (no LLM call). Why: 55 min behind; full v6 relabel of 220k is ~33 job-hours.
- 10:55 Attributes reach the renderer as a label suffix `B-ORDINAL.hi~fem`, added by the eval runner only under RIME_ATTRS=1 from
  `labels_tagger.json["attrs"]`; `route.to_reader_labels` strips it first. No attrs => byte-identical by construction; scorers never see it.
- 11:15 `identifier.as_number` declines digit-separator-digit words (v12.0.3, 17.5, S5/72) and keeps model words (PLUS, PRO, MAX):
  the first oracle had 4 losses there. Ordinal fem attr overrides a written masculine 5वां (the eval gold wants agreement).
- 11:05 Code pushes go through scratchpad `push.sh` (tar over ssh as user); sync.sh/rsync stall on flash.
- Carried over: see plan §8 (never publish; no commits on Member C's branches; open-model training data only; validation only, test untouched).

## Results so far
| What | facts | names | others | reply | Note |
|---|---|---|---|---|---|
| oracle gold16 e2e, no attrs | 96.1 | 90.6 | 90.8 | 95.1 | `frontend/experiments/attr_oracle`, outputs/tagger_v6/oracle |
| oracle gold16 e2e + gold attrs (after guards) | 96.1 | 90.6 | 91.1 | 95.1 | 11:20 was 91.2; written-masculine fem now stands |
| oracle gold16 e2e + Gemma attrs, raw (12:40) | 95.6 | 90.6 | 90.4 | 94.8 | fleet codes as numbers, fem over 5वां |
| oracle gold16 e2e + Gemma attrs, guarded | 96.1 | 90.6 | 90.9 | 95.1 | +1 span (15TH), 0 losses |
| oracle gold16 e2e + gold attrs (11:20) | 96.1 | 90.6 | 91.2 | 95.1 |
| s_v16attr (B0 frozen + attr head), eval / eval_attrs | 95.4 | 90.6 | 88.5 | 94.5 | identical with attrs; B0 measured 88.7 locally (xlit cache) |
| s_flat16 (30k attr rows, 6k steps) | 95.2 | 90.6 | 88.5 | 94.6 | dev leaf F1 0.9132 |
| s_ind (two-level, ind heads), eval / eval_attrs | 95.2 | 90.3 | 87.9 | 94.4 | leaf F1 0.9161; attrs change nothing |
| s_mask (shared constrained head), eval / eval_attrs | 95.1 | 90.6 | 88.5 / 88.4 | 94.3 | leaf F1 0.918 |
| s_fact (factored head), eval / eval_attrs | 95.2 | 90.3 | 88.3 | 94.4 | leaf F1 0.9176; attrs change nothing |
| m_v16attr (B0 frozen + attr head, all attrs) | 95.4 | 90.6 | 88.5 | 94.5 | identical with attrs |
| m_ind (ind heads, all 145k attr rows, 10k steps), eval / eval_attrs | 95.3 | 90.6 | 88.6 / 88.9 | 94.5 | leaf F1 0.9281; l2 P .93 / .82 / .85 |
| s0_flat16 (v5_train 30k, 6k steps, no attrs) | 95.4 | 90.6 | 88.5 | 94.6 | dev leaf F1 0.9167 |
| s0_ind (two-level ind head, same rows) | 95.0 | 90.6 | 87.8 | 94.3 | dev leaf F1 0.9161 | +2 ORDINAL fem, +2 Section 498A, +2 Devanagari 5वां/11वां fem, ... ; 0 losses |
| e2_v5_plus_v1 labels e2e | 95.4 | 90.6 | 88.7 | 94.5 | goal-1 best tagger, same renderer |
| e2_v5_plus_v1 + gold attrs | 95.4 | 90.6 | 89.0 | 94.5 | realistic attr ceiling +0.3; tagger-vs-gold gap 2.1 others / 0.7 facts = the bigger lever |

## Open questions / parked
- The cluster: `ssh cluster` (user) + submit only, never `eval/jobs/run.sh`; wrap ssh in `timeout`; flash stalls; md5-check after sync.sh.
- pytest via `.venv/bin/python -m pytest`; ignore the plain scripts `frontend/regex_based/tests/test_render_v2.py`, `test_render_v2_cases.py`,
  `frontend/common/tests/test_short_forms.py`. Baseline after the merges: 1563 passed, 34 skipped, 49 xfailed.
