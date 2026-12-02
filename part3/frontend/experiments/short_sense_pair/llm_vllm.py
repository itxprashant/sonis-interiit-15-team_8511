"""Gemma 4 31B chooses a short form's meaning, prompted, through a local vLLM server (README.md "Phase 3": the large-LLM
reference; not a shipping candidate: a 31B call per form does not fit the voice path).

    LLM_URL=http://host:port/v1 python -m frontend.experiments.short_sense_pair.llm_vllm --data <contraction.jsonl> --out <run dir>

llm_choose's prompt and scoring (the letter's log-probability as the first answer token, averaged over the listed and the
reversed order), read from the server's ``top_logprobs`` (20); a letter outside the top 20 gets -30 before the
renormalisation over the listed letters. Greedy, thinking off. Writes ``scores_llm_<split>.jsonl`` for ``--splits``
(default val,devr,devs; ``train,val`` = the distillation teacher) and ``meta.json`` (``deterministic``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import data, evalsets
from .finetune import _dump, _items, _macro, _views
from .llm_choose import LETTERS, PROMPT, _prompt

MODEL = "google/gemma-4-31B-it"
FLOOR = -30.0


def _letters(url: str, prompt: str, n: int) -> tuple[list[float], int]:
    body = dict(model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=1, seed=0,
                logprobs=True, top_logprobs=20, chat_template_kwargs={"enable_thinking": False})
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                top = json.loads(r.read())["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            got: dict[str, float] = {}
            for t in top:
                tok = t["token"].strip()
                if tok in LETTERS[:n] and tok not in got:
                    got[tok] = t["logprob"]
            raw = [got.get(LETTERS[k], FLOOR) for k in range(n)]
            z = math.log(sum(math.exp(x) for x in raw))
            return [x - z for x in raw], n - len(got)
        except Exception as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--splits", default="val,devr,devs",
                    help="train,val = the teacher's soft labels for distillation (README 'Added ~05:00'); devr,devs = the reference")
    a = ap.parse_args()
    url = os.environ["LLM_URL"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    make = {"train": lambda: _views(_items([r for p in a.data for r in data.load("train", Path(p))]), True),
            "val": lambda: _views(_items([r for p in a.data for r in data.load("val", Path(p))]), True),
            "devr": lambda: _views(evalsets.devr(), True), "devs": lambda: _views(evalsets.devs(), True)}
    sets = {k: make[k]() for k in a.splits.split(",")}
    t0, n, best, missing = time.time(), 0, {}, 0
    for name, views in sets.items():
        views = views[: a.limit] if a.limit else views
        jobs = []
        for k, v in enumerate(views):
            senses = [c["sense"] for c in v["cands"]]
            jobs += [(k, senses), (k, senses[::-1])]
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(lambda j: _letters(url, _prompt(views[j[0]], j[1]), len(j[1])), jobs))
        per = [{c["sense"]: 0.0 for c in v["cands"]} for v in views]
        for (k, order), (lp, miss) in zip(jobs, res):
            missing += miss
            for j, sense in enumerate(order):
                per[k][sense] += lp[j] / 2
        scores = [per[k][c["sense"]] for k, v in enumerate(views) for c in v["cands"]]
        _dump(out / f"scores_llm_{name}.jsonl", views, scores, 0)
        n += len(views)
        if name == "val":
            best["llm"] = _macro(views, scores)
        print(json.dumps(dict(set=name, forms=len(views), s=round(time.time() - t0, 1), **best)), flush=True)
    (out / "meta.json").write_text(json.dumps(dict(model=MODEL, snapshot=os.environ.get("GEMMA_SNAP", ""), heads=["llm"],
                                                   best_val=best, deterministic=True, prompt=PROMPT, forms=n,
                                                   letters_below_top20=missing, thinking=False, decoding="greedy, 1 token",
                                                   splits=list(sets), data=a.data),
                                              indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
