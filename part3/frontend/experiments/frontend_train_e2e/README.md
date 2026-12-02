# frontend_train_e2e

Trained the tagger and the transliterator on the cluster and scored the composed frontend on the 500 handwritten replies (run on
2026-11-02: 97.40 reply score with V1 + xlit; see `docs/LOGBOOK.md`).

> **Frozen (restructure, 2026-11-05).** The `text_e2e` harness this imports and the old scorer's data were removed from the tree. To rerun this experiment, check out the tag
> `pre-restructure` (commit `a27ffdb`; `docs/archive/README.md` lists what was removed and why).
