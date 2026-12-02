# attr_v6 FINAL (pre-registration, goal 2)

Written 13:05 IST 2026-11-19 (decision rule), arm fixed by 14:20 below. Nothing here changes after 14:30.

## What the evidence says before any v6 training

- Attribute ceiling on eval validation is +0.3 others (gold attrs on gold labels, 4 spans; on goal-1 labels +0.3), below seed noise
  (~1.7). Gemma attributes, after the `shared/tags_v6.attr_ok` shape guards, add +1 span with 0 losses on gold labels.
- Gemma attribute pass agrees with code gold at 0.880 on 560 validation spans (gate 0.85).
- The level-1 gap (goal-1 tagger vs gold labels: 2.1 others, 0.7 facts) is far larger than anything level 2 can add on this eval.

## Decision rule (pre-registered 13:05)

1. Default FINAL = **`L_final`**: goal-1 best `e2_v5_plus_v1` frozen (level-1 labels identical to B0, so the v5-win no-regression gate
   holds by construction) + an independent level-2 head trained on Gemma attributes for all of v5_train (115,634 rows), the D2/D3
   synth6 rows, and gemma_v1_rule16 (the L attribute pass); `attr_ok` target guards; 6,000 steps, seed 4. Rendered with the guarded
   renderer under `RIME_ATTRS=1`.
2. A stage-S/M head arm (`s_ind`, `s_mask`, `s_fact`, `m_ind`) replaces it only if, on validation, its dev leaf span F1 is >= B0's and
   its e2e others with attributes is >= B0 + 1.7 (seed noise) with no v5-win class (RANGE, ORDINAL, ABBREVIATION) below B0 - 1.7.
3. The FINAL result is reported as `eval_attrs` vs `eval` of the same run (attribute effect) and vs B0 (tagger effect). It is promoted
   (`RIME_ATTRS` on by default) only if `eval_attrs` >= `eval` on every class and the span diff has 0 losses.

## Chosen arm

**`L_final`** (13:45, by rule 2: no head arm beat B0 + 1.7 others at S; s_flat16 88.5, s_mask 88.5, s_ind 87.9, s_v16attr 88.5).
Config: `--level1 v16 --init tagger_v5/runs/e2_v5_plus_v1/model.pt --freeze`, head ind, train = attrs_v5train_0-4 (115,634) +
attrs_synth6_0-5 (29,997) + attrs_rule16_0-3 (296,335, the L pass), 6,000 steps, lambda 1.0, seed 4, tau 0.9, `attr_ok` target guards.

Submitted 13:49: attr pass `attr:rule16` shards 0-3 = jobs 191173, 191167, 191174, 191168; `L_final` train + eval = 191176
(afterok on all four), code `$W/rime_b` (sha 69f71b3 + this file's arms), job script = `train.sh` with arms.tsv embedded
(`jobs/inline_job.py`, piped to `submit -` because flash stalled on the login node). Also at M (experiments, end by 14:30):
m_v16attr 191177, m_ind 191178 (10k steps), s_fact 191179.

14:24: rule16 shard 2 (191174) died while vLLM loaded (infrastructure; no error), so 191176 was dropped by afterok. The identical
shard 2 (191211) and `L_final` (191212, afterok 191211) were resubmitted at 14:24, before the cutoff. Nothing else changed.

## L chain

`jobs/final.sh <arm>` on the cluster login node: 4 Gemma shards `attr:rule16` -> afterok train + eval of the arm (code `$W/rime_b`).

## Outcome (14:50)

Did not land. rule16 shard 2 hung twice in vLLM's torch.compile on the flash cache (191174, 191211); afterok dropped L_final both times
(191176, 191212). A third attempt (fresh `VLLM_CACHE_ROOT`, infrastructure only) was not submitted after 14:30. Proxy m_v16attr: B0's
e2e, -1 span with attributes -> not promoted (rule 3). Report §6 has the commands to run it unchanged later.

## L chain landed (late run, 23:20 19 Nov)

Run unchanged after the cutoff on the user's go-ahead ("go ahead and train the tagger"). The one infrastructure change was a fresh vLLM
cache for rule16 shard 2: 191867, `VLLM_CACHE_ROOT=$C/vllm_b`, exit 0. Then `L_final` train + eval: 191868, exit 0, 2.9 min, 440,851 attribute
rows, dev ALL span F1 0.930.

| validation e2e (L_final) | facts | names | reply | others |
|---|---|---|---|---|
| `eval` (labels only) | 95.4 | 90.6 | 94.5 | 88.5 |
| `eval_attrs` (RIME_ATTRS=1) | 95.4 | 90.6 | 94.5 | 88.7 |

Span diff, attrs vs no attrs: **0 losses, 2 gains** (CARDINAL 87.1 -> 88.3), and every other class is equal. By rule 3 the result is
**promoted**: `RIME_ATTRS` is now on by default (`eval/runner/frontends.with_attrs`), and `RIME_ATTRS=0` turns it off. A tagger
without `attrs` (B0, V2) is unaffected. Against B0 (tagger effect), level 1 is frozen, so leaf labels and the no-attrs scores
equal B0's exactly (95.4 / 90.6 / 94.5 / 88.5). On dev-R tune e2e: others 61.0 -> 61.1 with attributes.
