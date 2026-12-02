"""An LLM chooses a short form's meaning, prompted, no training (README.md "Phase 3": the LLM chooser reference).

    python -m frontend.experiments.short_sense_pair.llm_choose --model <dir> --data <contraction.jsonl> --out <run dir>

The reply (phase 1's window, 40 words each side) with the form between ⟦ ⟧, and the form's meanings as lettered options;
the score of a meaning is the log-probability of its letter as the first answer token, averaged over two option orders
(as listed and reversed) against the position bias. Writes ``scores_llm_{val,devr,devs}.jsonl`` (finetune.py's format) and
``meta.json`` (``best_val`` = val macro, ``deterministic``: no runs). Gemma 4 E4B is the fallback's model (already loaded
at runtime); one prompt at a time (no padding: see ``frontend/fallback/propose.py`` ``_load_causal``).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import data, evalsets
from .finetune import _dump, _items, _macro, _views

LETTERS = "ABCD"
PROMPT = """A customer-service agent wrote this reply (Hindi-English or Tamil-English, Roman or native script). A text-to-speech \
system must read the short form marked ⟦ ⟧ aloud as a full word.

Reply: {text}

Which word does ⟦{form}⟧ stand for here?
{options}

Answer with the letter only."""


def _prompt(v, order):
    x, y = v["span"]
    text = v["text"][:x] + "⟦" + v["text"][x:y] + "⟧" + v["text"][y:]
    opts = "\n".join(f"{LETTERS[k]}) {s}" for k, s in enumerate(order))
    return PROMPT.format(text=text, form=v["text"][x:y], options=opts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = _load_causal(a.model, torch.bfloat16 if dev == "cuda" else torch.float32, dev, attn="sdpa").eval()
    ids = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    assert len(set(ids)) == len(ids), ids
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sets = {"val": _views(_items([r for p in a.data for r in data.load("val", Path(p))]), True),
            "devr": _views(evalsets.devr(), True), "devs": _views(evalsets.devs(), True)}
    t0, n = time.time(), 0
    best = {}
    for name, views in sets.items():
        views = views[: a.limit] if a.limit else views
        scores = []
        for v in views:
            senses = [c["sense"] for c in v["cands"]]
            per = {s: 0.0 for s in senses}
            for order in (senses, senses[::-1]):
                msgs = [{"role": "user", "content": _prompt(v, order)}]
                try:
                    p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                except TypeError:
                    p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                enc = tok(p, return_tensors="pt", add_special_tokens=False).to(dev)
                with torch.no_grad():
                    logits = model(**enc).logits[0, -1].float()
                lp = torch.log_softmax(logits[ids[: len(order)]], -1).tolist()
                for k, s in enumerate(order):
                    per[s] += lp[k] / 2
            scores += [per[c["sense"]] for c in v["cands"]]
            n += 1
        _dump(out / f"scores_llm_{name}.jsonl", views, scores, 0)
        if name == "val":
            best["llm"] = _macro(views, scores)
        print(json.dumps(dict(set=name, forms=len(views), s=round(time.time() - t0, 1), **best)), flush=True)
    (out / "meta.json").write_text(json.dumps(dict(model=a.model, heads=["llm"], best_val=best, deterministic=True, prompt=PROMPT,
                                                   forms=n, ms_per_form=round(1000 * (time.time() - t0) / max(1, n), 1)), indent=1),
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
