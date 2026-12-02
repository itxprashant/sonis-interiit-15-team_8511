"""Taggers: an agent reply split on whitespace -> one label per word (docs/components/tagger.md).

Every tagger is the same tag seam, one method, the only one ``frontend.renderer.pipeline.SpanFrontend`` calls:

    tg = tagger.load("runs/B_s4/ckpt_30000.pt")        # or "rules", or an m_ind run folder
    tg.decode([["kal", "₹500", "do"]], ["hi-en"])      # -> [TagResult]: labels ["HI", "B-MONEY.hi", "HI"], attrs, attr_p, conf

``decode(word_lists, pairs, ids=None) -> list[TagResult]``, one entry per word in each list. ``ids``: the replies' keys, read only
by an adapter over stored results (``frontend.renderer.pipeline.StoredTags``); a model ignores them. Adapters: ``v7.V7Tagger`` (the
final tagger), ``rule_tagger.RuleTagger`` (rules only), ``mind.MindTagger`` (m_ind, the reference), ``muril.MurilTagger`` (old V1 / V2
runs; ``load`` does not open them: they must not ship).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict


class TagResult(TypedDict, total=False):
    labels: list[str]                  # v16 labels per word: HI / EN / TA plain, B- / I-<leaf>.<lang> in a span
    attrs: list[str | None] | None     # the span's context value per word when its probability is >= tau, else None
    attr_p: list[float | None] | None  # that probability (also below tau)
    conf: list[float] | None           # the decoded label's probability per word (None: the tagger has none)
    v14: bool                          # the labels are the 14-class gold (StoredTags at the bench's decode level)


def load(spec: str | Path, encoder: str | None = None, device: str | None = None):
    """``"rules"`` -> ``RuleTagger``; a final_v7 ``ckpt_<step>.pt`` -> ``V7Tagger``; an m_ind run folder (``meta.json`` variant
    ``v6_*``) -> ``MindTagger``. Anything else is a ValueError (an old V1 / V2 folder: ``tagger.muril.MurilTagger`` by hand)."""
    if str(spec) == "rules":
        from tagger.rule_tagger import RuleTagger
        return RuleTagger()
    if str(spec).endswith(".pt"):
        from tagger.v7 import V7Tagger
        return V7Tagger(spec, encoder=encoder, device=device)
    if str(spec).endswith(".json"):                              # an ensemble spec over final_v7 members (tagger/ensemble.py)
        from tagger.ensemble import EnsembleTagger
        return EnsembleTagger(spec, encoder=encoder, device=device)
    meta = Path(spec) / "meta.json"
    if meta.exists() and str(json.loads(meta.read_text(encoding="utf-8")).get("variant", "")).startswith("v6_"):
        from tagger.mind import MindTagger
        return MindTagger(spec, encoder=encoder, device=device)
    raise ValueError(f"tagger {spec}: not 'rules', a final_v7 ckpt_<step>.pt or an m_ind run folder (meta.json variant v6_*)")
