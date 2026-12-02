"""judge stage: Gemma 4 31B judges every fact and other span of every text in the run, under xgrammar constrained decoding.

    JUDGE_URL=http://127.0.0.1:PORT/v1 python -m eval.runner.bench judge        (FAKE=1: the stand-in backend, no server)

Texts judged: every trace_<system>.jsonl in OUT_DIR, and three controls: `oracle` (the gold spoken text, should be ~100),
`raw` (the input, should be ~0) and `cut` (the gold text without its last sentence: the reply verdict should be `changed`).
One call per (text, reply); prompt, schema and parsing in eval/scoring/llm_judge.py. Calls are cached in
llm_cache_judge.jsonl, so a rerun repeats nothing. N_ITEMS (smoke) keeps the first N replies per pair x slice.

JUDGE_VERSION=v2: out_of_pair span verdict, reply verdict same|misread|rewritten (`misread` does not gate a span); default v1.

-> judge_gemma.json: spans {"system|id|group|k": {said_as, verdict}}, replies {"system|id": {changes, verdict}}, errors,
settings. The score stage reads it when present (llm_* columns, REPORT section 10).
"""
from __future__ import annotations

import collections
import os
import time

from .audio import texts_of
from .config import FAKE, JUDGE_VERSION, N_ITEMS, OUT, env_path
from .data import items
from .frontends import systems
from .store import jdump, log, read_trace

JUDGE_FILE = "judge_gemma.json"


def judge_texts(its):
    """{system: {id: text}} for every traced system and the three controls"""
    from eval.scoring.llm_judge import cut
    T = {s: texts_of(s) for s in systems() if read_trace(s)}
    T["oracle"], T["raw"] = texts_of("oracle"), texts_of("raw")
    T["cut"] = {it["id"]: c for it in its if (c := cut(it["oracle"]))}
    return T


def subset(its):
    if not N_ITEMS: return its
    seen, keep = collections.Counter(), []
    for it in its:
        if seen[(it["pair"], it["slice"])] < N_ITEMS: keep.append(it); seen[(it["pair"], it["slice"])] += 1
    return keep


def stage_judge():
    from eval.generator.const import MODEL
    from eval.generator.llm import Client, Fake
    from eval.scoring import llm_judge as J
    workers = int(os.environ.get("JUDGE_WORKERS", "64"))
    client = Fake(workers=8) if FAKE else Client(env_path("JUDGE_URL"), OUT / "llm_cache_judge.jsonl", workers=workers)
    if JUDGE_VERSION not in J.VERSIONS: raise SystemExit(f"JUDGE_VERSION {JUDGE_VERSION!r} not in {J.VERSIONS}")
    its = subset(items())
    T, rules = judge_texts(its), J.rules_text()
    jobs = [(s, it, T[s][it["id"]]) for s in T for it in its if T[s].get(it["id"]) is not None]
    log(f"judge: {len(jobs)} calls ({len(T)} texts x {len(its)} replies), model {MODEL}, {'FAKE' if FAKE else env_path('JUDGE_URL')}")

    def one(job):
        _s, it, text = job
        n = len(J.spans_of(it))
        raw = client.chat(J.messages(it, text, rules, JUDGE_VERSION), max_tokens=J.max_tokens(n), schema=J.schema(n, JUDGE_VERSION))
        try: return J.parse(raw, it, JUDGE_VERSION)
        except Exception as e: raise ValueError(f"{e}; raw: {raw[:300]!r}") from None  # noqa: BLE001 - re-raised with a clearer message

    spans, replies, errors, t0 = {}, {}, {}, time.time()
    for b in range(0, len(jobs), 512):                        # in blocks, for a progress line; the cache makes a killed run resumable
        chunk = jobs[b:b + 512]
        for (s, it, _), res in zip(chunk, client.map(one, chunk)):
            if isinstance(res, Exception): errors[f"{s}|{it['id']}"] = str(res)[:500]; continue
            replies[f"{s}|{it['id']}"] = res["reply"]
            for (group, k), v in res["spans"].items(): spans[f"{s}|{it['id']}|{group}|{k}"] = v
        log(f"  judge {min(b + 512, len(jobs))}/{len(jobs)}, {len(errors)} errors, {time.time() - t0:.0f} s")
    jdump({"model": MODEL, "fake": FAKE, "n_calls": len(jobs), "new_calls": client.calls, "errors": errors, "spans": spans, "replies": replies,
               "settings": {"version": JUDGE_VERSION, "temperature": 0, "seed": 4, "thinking": False, "decoding": "json_schema (xgrammar)", "workers": workers,
                             "systems": sorted(T), "n_items": len(its)}}, JUDGE_FILE)
    v = collections.Counter(x["verdict"] for k, x in spans.items() if k.split("|")[2] == "fact")
    log(f"judge: {len(replies)} replies judged, {len(errors)} errors; fact verdicts {dict(v)} -> {OUT / JUDGE_FILE}")
    if errors and len(errors) > 0.02 * len(jobs): raise SystemExit(f"judge: {len(errors)} of {len(jobs)} answers malformed (see {JUDGE_FILE} errors)")
