# audit_v7: where does the final tagger (final_v7 B_s4) fail, and why is Tamil behind?

**Question.** B_s4 (`tagger/v7.py`, the cluster `final_v7/runs/B_s4/ckpt_30000.pt`) is the shipped tagger. Where does it lose spans
(per leaf, per pair, per script, per error type), which failures are systematic, and what would move Tamil-English most?

**Inputs (no new eval reads).** B_s4's stored labels from the pick / validation / final_vs_mid runs on the cluster
(`final_v7/pick_B/B_s4_{tune,hold}`, `final_v7/val/B_s4_validation`, `final_vs_mid/a_handwritten_all`) scored against the v7
gold (`eval/data/labels_v7/{val,devr,hw}.jsonl`). Test is not read (it was read once for the pick). Training data
`final_v7/data/train_v7.jsonl` for coverage counts. Red-team probes: perturbations of rows from these sets and hand-built
diagnostic strings, run through the tagger locally; they diagnose, they are never training or eval data (PS §9).

**Output.** `audit.py` (span scores, error types, confusions, per script / source), `probe.py` (red team), `REPORT.md`
(findings + improvement plan). Descriptive: no criterion, nothing promoted from here.
