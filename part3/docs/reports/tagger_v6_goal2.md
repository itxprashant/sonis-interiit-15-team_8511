# Tagger v6 (goal 2, 19 Nov 2026): report

Branch `tagger-v5-sprint`. Plan `docs/archive/plans/tagger_v6_goal2.md`, live state `docs/archive/plans/sprint_state.md`, schema `docs/components/tags_v6.md`,
pre-registration `tagger/experiments/attr_v6/FINAL.md`. All numbers are eval `validation` (1,187 replies, e2e = MuRIL tagger + IndicXlit +
regex renderer), facts / names / others / reply. The test split was not touched. B0 = goal-1 best tagger `e2_v5_plus_v1`.

## 1. Summary

- **The attribute idea has almost no headroom on this eval.** With gold labels, gold context attributes (`ORDINAL.fem`, `ID.as_number`,
  `SCORE.by`) add 4 others spans (+0.3); on B0's labels +0.3. Most feminine ordinals and number-like codes are already read right by
  today's rules. The gap between B0 and gold labels (2.1 others, 0.7 facts) is seven times larger.
- **Gemma 31B can label the attributes** (0.880 agreement with code-derived gold on 560 validation spans, gate 0.85), but its raw
  attributes made the renderer worse (others -0.4, facts -0.5): it calls flight / fleet codes (SG-990, MH370) one number and puts the
  feminine on written masculine forms (5वां). Shape guards (`attr_ok` in `shared/tags_v6.py`), used by both the renderer and the training
  targets, turned that into +1 span, 0 losses.
- **Trained level-2 heads learn the attributes** (s_ind: ORDINAL.fem P 0.87 R 0.85, SCORE.by P 0.90 R 0.98) **and change e2e by 0 to
  -0.1 others.** The few flips go both ways (BP 130/85 fixed; A320neo broken; hi-en a/b scores read "by").
- **Head design (H3) is flat at stage S**: flat16, independent heads, constrained (mask) head and factored head are within noise of each
  other and of B0 on 30k rows (§4).
- **FINAL** (pre-registered 13:05, chosen 13:45 by the rule): `L_final` = B0 frozen + independent attribute head trained on all
  attributes (v5_train 115,634 + synth6 29,997 + gemma_v1_rule16 296,335). **It did not run**: rule16 shard 2 hung twice in vLLM's
  torch.compile on the flash cache, and afterok dropped the train job both times (§6). Its closest proxy, m_v16attr, does not pass the
  promotion rule (-1 span). The best result of the day is **m_ind** (+5 spans, 0 losses with attributes); it was not the pre-registered
  arm, because the rule asked for +1.7 others and the ceiling on this eval is +0.3.
- **Infrastructure:** the cluster was unreachable 11:20-12:19 (VPN) and flash stalled three times (11:00, 12:45, 13:43). The S stage ran
  13:03-13:45 instead of 12:30-13:30; M was cut to one 10k-step run.

## 2. Schema v6 and data

`docs/components/tags_v6.md`. Level 1 = parent BIO CRF (NUM / CODE / ABBR / NAME) or, for the guard arms, B0's flat v16 CRF; level 2 = `leaf.context`,
18 subclasses (`leaf.default` + the three context values). F1 (Fable) cut the inventory to values that the context decides, that today's
renderer gets wrong and that have a consumer; surface-decided kinds (date / time / range kind / dose) stay in code.

Data (open model only): Gemma 31B attribute pass (`dataset_generation/data/tagging_v6/attr.py`, xgrammar enum per span, temperature 0)
over the v5a-labelled rows: validation 1,187 (acceptance only), v5_dev 3,509, v5_train 115,634 (5 shards, ~10 min), D2/D3 synth6 29,997
rows written by Gemma from Claude-written briefs, v5a-labelled, then attribute-labelled; gemma_v1_rule16 296,335 (stage L).

| Acceptance (Gemma vs code gold, validation) | matched spans | agreement |
|---|---|---|
| ORDINAL | 69 | 0.826 |
| ID | 486 | 0.887 (52 default -> as_number, all fleet / flight codes) |
| SCORE | 5 | 1.000 |
| all | 560 | **0.880** (gate 0.85) |

## 3. Renderer consumers and the oracle

Attributes reach the renderer as a label suffix (`B-ORDINAL.hi~fem`), only under `RIME_ATTRS=1`; without it the output is byte-identical
(0 / 1,187 replies differ, two label sets). Consumers: `ordinal.hindi_agree(attr="fem")`, `identifier.as_number`, `score.read(style="by")`;
golden tests `frontend/regex_based/tests/test_attrs_v6.py`.

| labels (e2e validation) | facts | names | others | reply |
|---|---|---|---|---|
| gold16 | 96.1 | 90.6 | 90.8 | 95.1 |
| gold16 + gold attrs | 96.1 | 90.6 | 91.1 | 95.1 |
| gold16 + Gemma attrs, raw | 95.6 | 90.6 | 90.4 | 94.8 |
| gold16 + Gemma attrs, guarded | 96.1 | 90.6 | 90.9 | 95.1 |
| B0 | 95.4 | 90.6 | 88.7 | 94.5 |
| B0 + gold attrs | 95.4 | 90.6 | 89.0 | 94.5 |

Guards (`attr_ok`, decided 12:40): `as_number` only for a 1-3 digit run, no hyphenated word, no capitals+digits, no 4+ digits;
`fem` never over a written masculine Devanagari ordinal. The eval references themselves disagree on the latter ("5वां instalment" wants
पाँचवाँ in one reply and पाँचवीं in another), so the written form is the only consistent signal.

## 4. Stage S (30k rows, seed 4)

| arm | what | dev leaf F1 | dev l2 P (fem / as_number / by) | e2e eval | e2e eval_attrs |
|---|---|---|---|---|---|
| s0_flat16 | v5_train 30k, flat v16 CRF (no attrs) | 0.9167 | - | 95.4 / 90.6 / 88.5 / 94.6 | - |
| s0_ind | same rows, parent CRF + ind heads, partial labels | 0.9161 | - | 95.0 / 90.6 / 87.8 / 94.3 | same |
| s_flat16 | attr rows, flat v16 | 0.9132 | - | 95.2 / 90.6 / 88.5 / 94.6 | - |
| s_ind | parent CRF + independent per-parent heads | 0.9161 | .87 / .74 / .90 | 95.2 / 90.3 / 87.9 / 94.4 | same score (+BP 130/85, -A320neo) |
| s_mask | one shared head, parent constraint mask | 0.918 | .76 / .76 / .85 | 95.1 / 90.6 / 88.5 / 94.3 | 88.4 others (3 hi-en a/b "by" lost, 3 ta-en won, A320neo lost) |
| s_fact | factored leaf + context head | 0.9176 | .84 / .67 / .83 | 95.2 / 90.3 / 88.3 / 94.4 | same (-1 +0: 2/3 read "by") |
| s_v16attr | B0 frozen + ind attr head (2k steps) | 0.9298 | .88 / .67 / .74 (recall .15 / .32 / .98) | 95.4 / 90.6 / 88.5 / 94.5 | same |

Seed noise (goal 1) is ~1.7 others. No arm separates from another or from B0. Head design (H3) is flat: independent heads have the best
level-2 precision for ORDINAL / SCORE, the mask head the best leaf F1, the factored head neither; all within noise on e2e.

## 5. Stage M (all 145,631 attribute rows: v5_train + synth6)

| arm | what | dev leaf F1 | dev l2 P (fem / as_number / by), R | e2e eval | e2e eval_attrs | spans flipped by attrs |
|---|---|---|---|---|---|---|
| m_v16attr | B0 frozen + ind attr head, 4k steps | 0.9298 | .70 / .80 / .82, R .45 / .42 / .98 | 95.4 / 90.6 / 88.5 / 94.5 | same | -1 (A320neo) |
| **m_ind** | parent CRF + ind heads, 10k steps (cut from 20k for the 14:30 end) | 0.9281 | **.93 / .82 / .85, R .91 / .58 / .96** | 95.3 / 90.6 / 88.6 / 94.5 | **88.9 others** | **+5, 0 losses** |

m_ind reaches the whole oracle ceiling: 15TH -> पंद्रहवीं, BP 130/85 -> "one hundred thirty by eighty five" (3 trap rows, hi-en and ta-en),
Section 498A -> "four hundred ninety eight A". With the encoder trained, the attribute head is precise; with B0's encoder frozen it is
not (fem recall .45, and the one fire on A320neo is wrong). The flat-16 vs two-level question is unchanged from goal 1: m_ind's leaf F1
and e2e without attributes equal B0 (0.928 vs 0.930, 88.6 vs 88.5 on the same pipeline) on less data and fewer steps.

## 6. FINAL (stage L): did not land

| step | job | outcome |
|---|---|---|
| attr pass gemma_v1_rule16, shards 0 / 1 / 3 | 191173 / 191167 / 191168 | done 13:58-14:03 (74,084 rows each; 4,0xx spans with a context value per shard) |
| shard 2 | 191174 (13:49), 191211 (14:24) | both hung after "Dynamo bytecode transform" in vLLM's torch.compile (cache on flash, `cache/vllm/torch_compile_cache/29d580eb8e`); "vLLM did not start" after 20 min |
| L_final train + eval | 191176, 191212 | dropped by afterok both times |

A third attempt with a fresh vLLM cache dir (`VLLM_CACHE_ROOT=$C/vllm_b`, infrastructure only) was prepared at 14:46 but not submitted
(after the 14:30 cutoff). To run the pre-registered L chain unchanged later, from this repo:

```
sed 's|VLLM_CACHE_ROOT=$C/vllm |VLLM_CACHE_ROOT=$C/vllm_b |' dataset_generation/data/tagging_v6/jobs/gemma.sh \
  | ssh cluster "submit -P PROJECT -v STEPS=attr:rule16,SHARD=2/4 -"            # -> <id>
python -m tagger.experiments.attr_v6.jobs.inline_job /tmp/t.sh
ssh cluster "submit -P PROJECT -W depend=afterok:<id> -v ARMS=L_final,RIME=$W/rime_b -" < /tmp/t.sh
```

Proxy: m_v16attr (same design and guards, without the rule16 attributes, 4k steps) = B0's e2e (95.4 / 90.6 / 88.5 / 94.5) and -1 span
with attributes (A320neo). By FINAL rule 3 it would not be promoted; `RIME_ATTRS` stays off by default.

**Update 23:20:** the L chain was later run unchanged, with only a fresh vLLM cache. `L_final` on validation e2e: 95.4 / 90.6 / 94.5 / 88.5
without attributes and 88.7 others with them. The span diff is 0 losses and +2 (CARDINAL), so it is **promoted by rule 3**: `RIME_ATTRS`
is on by default. Details: `tagger/experiments/attr_v6/FINAL.md` ("L chain landed").

## 7. What did not work, and what next

- **The pre-registered choice was the weaker design.** Freezing B0 kept the leaf labels safe but left the attribute head weak (fem
  recall .45). Training the encoder (m_ind) gave precise attributes and the full ceiling with no loss, at B0's leaf quality. Next run:
  m_ind's config at L (20k steps, + rule16 attributes), seed 5 to confirm, then a promotion check by rule 3.
- **This eval cannot reward attributes much** (+0.3 others ceiling, mostly trap rows). The next lever is level 1 (B0 vs gold labels: 2.1
  others, 0.7 facts), and an eval slice that is denser in feminine ordinals / number-like codes / X-by-Y readings if attributes matter for
  the product.
- **Gemma's SCORE.by is over-assigned** (about a third of v5_dev SCORE spans); a guard or a stricter prompt definition (blood pressure,
  sizes, dimensions only) is needed before SCORE.by is trusted (`docs/wrong_cases.md` WC-V2). `as_number_ok` still lets 3-digit
  aircraft models through (WC-V1).
- **Infrastructure:** flash stalls lock single inodes for good (a killed tar, a hung `cat >`, a vLLM compile cache). Workarounds that
  worked: fresh code dirs (`rime_b`), job scripts over stdin (`jobs/inline_job.py`). Not yet tried: a fresh vLLM cache dir per job.
- F4 (Fable error analysis) was not used: the attribute effect was a handful of spans, read directly from the span diffs.
