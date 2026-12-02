"""Time one reply at a time, with the models loaded and warmed up: what a caller waits for, part by part.

    python -m eval.experiments.latency.measure ours   --out DIR [--run RUN]   # the final frontend, per stage      -> latency_ours.json
    python -m eval.experiments.latency.measure sarvam --out DIR [--run RUN]   # Appendix C baseline, streamed (LLM_URL) -> latency_sarvam.json
    python -m eval.experiments.latency.measure tts    --out DIR [--run RUN]   # plain generate vs the bridge          -> latency_tts.json

The same 50 test replies for every mode (25 per pair, ``rng_for("latency", pair)``), after a warm-up on other replies. Batching and
model loading are not counted: the frontend is called as ``fe(raw, pair)``, one reply per call, as a service would.
``--run`` is a finished bench run folder (``spans@e2e`` / ``baseline@e2e`` traces: ``same_as_scored``; ``spans@e2e`` render traces
for the bridge). ``FAKE=1`` runs ``ours`` with no models (gold tags, identity transliteration, FakeProposer). Model paths come from
the bench's env vars (``eval/runner/config.py``: TAGGER_DIR, ENCODER, MLM, XLIT_DIR, FB_LLM, LLM_URL, OMNIVOICE, REF_DIR).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

from shared import jsonl
from shared.paths import EVAL_DATA
from shared.rng import rng_for

PER_PAIR, WARMUP_PER_PAIR = 25, 5
PAIRS = ("hi-en", "ta-en")


# ---------------------------------------------------------------------------------------------------------------- sample
def sample(per_pair: int = PER_PAIR, warmup: int = WARMUP_PER_PAIR) -> tuple[list[dict], list[dict]]:
    """-> (warm-up replies, measured replies) of eval/data/clean split test: the same on every run, ``per_pair`` of each pair
    measured, the next ``warmup`` of each pair for the warm-up (never measured)"""
    rows = [r for r in jsonl.read(EVAL_DATA / "clean" / "final.jsonl") if r["split"] == "test"]
    warm, test = [], []
    for pair in PAIRS:
        its = sorted((r for r in rows if r["pair"] == pair), key=lambda r: r["id"])
        rng_for("latency", pair).shuffle(its)
        test += its[:per_pair]
        warm += its[per_pair:per_pair + warmup]
    return warm, test


def _scored(run: str | None, system: str) -> dict:
    """{id: output} of a bench run's trace, {} when no run is given or the trace is not there"""
    if not run:
        return {}
    p = Path(run) / f"trace_{system}.jsonl"
    return {r["id"]: r["output"] for r in jsonl.read(p)} if p.exists() else {}


# ---------------------------------------------------------------------------------------------------------------- summary
def stats(values) -> dict:
    v = sorted(values)
    return {"mean": round(statistics.mean(v), 3), "median": round(statistics.median(v), 3), "p90": round(v[int(.9 * (len(v) - 1))], 3),
                "min": round(v[0], 3), "max": round(v[-1], 3)}


def summary(rows: list[dict], keys: list[str]) -> dict:
    """{group: {key: stats}} for all replies and each pair"""
    groups = {"all": rows, **{p: [r for r in rows if r["pair"] == p] for p in PAIRS}}
    return {g: {k: stats([r[k] for r in rs if r.get(k) is not None]) for k in keys if any(r.get(k) is not None for r in rs)}
            for g, rs in groups.items() if rs}


def environment() -> dict:
    try:
        import torch
        return {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except ImportError:
        return {"torch": None, "gpu": None}


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def write(out_dir: str | Path, mode: str, payload: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"latency_{mode}.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------------------------------------------- ours
class Timer:
    """Wraps methods of one object (or functions of a module) so each call adds its seconds to ``spent[key]``. A wrapper never changes
    arguments or results, so the frontend's behaviour is unchanged. GPU work is synchronised around every timed call."""

    def __init__(self):
        self.spent: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    def wrap(self, obj, name: str, key: str, count=None):
        fn = getattr(obj, name)
        fn = getattr(fn, "_orig", fn)                                          # wrapped before (a second run in one process): wrap the original

        def wrapper(*a, **k):
            _sync(); t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                _sync(); self.spent[key] = self.spent.get(key, 0.0) + time.perf_counter() - t
                self.calls[key] = self.calls.get(key, 0) + (count(*a, **k) if count else 1)
        wrapper._orig = fn
        setattr(obj, name, wrapper)

    def reset(self):
        self.spent.clear(); self.calls.clear()

    def ms(self, key: str) -> float:
        return 1000 * self.spent.get(key, 0.0)


class _GoldTags:
    """FAKE tagger: the gold labels of the eval row with this text (what the bench's FAKE ``tag`` stage does); plain words of the pair's
    language when the sanitizer changed the text"""

    def __init__(self, rows):
        from eval.runner.data import gold_labels
        self.by_text = {r["text"]: gold_labels(r) for r in rows}

    def decode(self, word_lists, pairs, ids=None):
        return [{"labels": self.by_text.get(" ".join(w)) or [p[:2].upper()] * len(w)} for w, p in zip(word_lists, pairs)]   # the sanitizer changed the text: plain words


class _Identity:
    """FAKE transliterator (the bench's): Roman words stay Roman"""
    def reply(self, words, need): return [None] * len(words)
    def name(self, text, lang): return text


def build_ours(rows: list[dict]):
    """-> (frontend, seconds it took to build it: loading and the fallback's warm-up)"""
    t = time.perf_counter()
    if os.environ.get("FAKE") == "1":
        from frontend import settings
        from frontend.fallback.reader import build_reader
        from frontend.renderer.pipeline import SpanFrontend
        reader = build_reader(fake=True) if settings.current().fallback else None
        fe = SpanFrontend(_GoldTags(rows), _Identity(), reader=reader)
    else:
        from eval.runner.config import ENCODER, MLM, env_path
        from frontend.renderer.pipeline import build_frontend
        fe = build_frontend(env_path("TAGGER_DIR"), env_path("XLIT_DIR"), mlm=MLM, encoder=ENCODER, fallback_dir=os.environ.get("FB_LLM") or None)
    return fe, time.perf_counter() - t


def instrument(fe) -> Timer:
    """timers on the stages of ``SpanFrontend.__call__``: sanitize, tag, xlit, render (planner inside it), the fallback (inside render)"""
    T = Timer()
    T.wrap(fe, "_clean", "sanitize")
    T.wrap(fe, "_tag", "tag")
    T.wrap(fe, "xlit_of", "xlit")
    T.wrap(fe, "render", "render")
    tl = getattr(fe.xlit, "translit", None)
    if hasattr(tl, "candidates"): T.wrap(tl, "candidates", "xlit_nbest")      # IndicXlit n-best, inside xlit
    if hasattr(tl, "_pll"): T.wrap(tl, "_pll", "xlit_rerank")                 # MuRIL PLL scoring, inside xlit
    if getattr(tl, "head", None) is not None:
        if hasattr(tl.head, "rank"):
            T.wrap(tl.head, "rank", "xlit_rerank")                            # FreqSpellHead scoring, inside xlit
        elif hasattr(tl.head, "scores"):
            T.wrap(tl.head, "scores", "xlit_rerank")                          # SpellHead scoring, inside xlit
    if fe.sense is not None and hasattr(fe.sense, "pick"):
        T.wrap(fe.sense, "pick", "sense")                                     # short-form meaning ranker
    if fe.reader is not None:
        T.wrap(fe.reader, "decide", "fallback")
        T.wrap(fe.reader, "read", "fallback", count=lambda reqs: len(reqs))   # spans sent
        if hasattr(fe.reader, "transliterate"):
            T.wrap(fe.reader, "transliterate", "xlit_fallback")               # uncertain xlit words -> E4B
            if tl is not None and getattr(tl, "xlit_fallback", None) is not None:
                tl.xlit_fallback = fe.reader.transliterate
    from frontend import planner
    if getattr(planner, "plan", None) is not None:
        T.wrap(planner, "plan", "planner")                                    # render() looks ``plan`` up in this module at call time
    return T


def clear_caches(fe):
    """The per-word caches the transliterator fills (IndicXlit n-best, MuRIL word pieces), so a word seen earlier costs its full price.
    The other caches (rule book, tables, compiled grammars, the fallback's prompt prefixes) are loaded once at start-up, not per word;
    the warm-up fills them and they stay, as in a running service."""
    tl = getattr(fe.xlit, "translit", None)
    for name in ("_cands", "_wp"):
        if hasattr(tl, name): getattr(tl, name).clear()
    if getattr(tl, "scorer", None) is not None: tl.scorer._wp.clear()        # the word pieces moved to the shared MuRIL scorer (1 Dec)
    if getattr(tl, "head", None) is not None and hasattr(tl.head, "_wp"):
        tl.head._wp.clear()


def one(fe, T: Timer, it: dict) -> dict:
    clear_caches(fe); T.reset()
    stats0 = dict(fe.reader.stats) if fe.reader is not None else {}
    _sync(); t0 = time.perf_counter()
    text = fe(it["text"], it["pair"])
    _sync(); total = 1000 * (time.perf_counter() - t0)
    fb = T.ms("fallback")
    xfb = T.ms("xlit_fallback")
    row = {"id": it["id"], "pair": it["pair"], "words": len(it["text"].split()), "output": text, "total_ms": total,
               "sanitize_ms": T.ms("sanitize"), "tag_ms": T.ms("tag"), "xlit_ms": T.ms("xlit"), "xlit_nbest_ms": T.ms("xlit_nbest"),
               "xlit_rerank_ms": T.ms("xlit_rerank"), "xlit_fallback_ms": xfb, "sense_ms": T.ms("sense"),
               "render_ms": T.ms("render") - fb, "planner_ms": T.ms("planner"), "fallback_ms": fb,
               "fallback_spans": (fe.reader.stats["sent"] - stats0.get("sent", 0)) if fe.reader is not None else 0,
               "xlit_fallback_words": (fe.reader.stats["xlit_sent"] - stats0.get("xlit_sent", 0)) if fe.reader is not None else 0}
    row["fallback_ms_per_span"] = fb / row["fallback_spans"] if row["fallback_spans"] else None
    row["other_ms"] = total - sum(row[k] for k in ("sanitize_ms", "tag_ms", "xlit_ms", "sense_ms", "render_ms", "fallback_ms"))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}


KEYS = ["total_ms", "sanitize_ms", "tag_ms", "xlit_ms", "xlit_nbest_ms", "xlit_rerank_ms", "xlit_fallback_ms",
        "sense_ms", "render_ms", "planner_ms", "fallback_ms", "fallback_ms_per_span", "other_ms",
        "fallback_spans", "xlit_fallback_words"]


def ours(out_dir, run=None, per_pair=PER_PAIR, warmup=WARMUP_PER_PAIR) -> dict:
    warm, test = sample(per_pair, warmup)
    fe, load_s = build_ours(warm + test)
    T = instrument(fe)
    for it in warm:
        one(fe, T, it)
    sent0 = fe.reader.stats["sent"] if fe.reader is not None else 0          # the warm-up's spans are not the measured ones
    ms0 = fe.reader.stats["ms"] if fe.reader is not None else 0.0
    rows = [one(fe, T, it) for it in test]
    scored = _scored(run, "spans@e2e")
    fb = fe.fallback_stats()
    sent = (fe.reader.stats["sent"] - sent0) if fe.reader is not None else 0
    out = {"mode": "ours", "n": len(rows), "per_pair": per_pair, "warmup_per_pair": warmup, "load_seconds": round(load_s, 2), "environment": environment(),
               "fake": os.environ.get("FAKE") == "1", "meta": fe.meta(),
               "fallback": {"spans_sent": sent, "ms_per_span": round((fe.reader.stats["ms"] - ms0) / sent, 1) if sent else None,
                             "warmup_s": fb.get("warmup_s"), "reader": fb.get("reader")},
               "same_as_scored": sum(r["output"] == scored[r["id"]] for r in rows if r["id"] in scored) if scored else None,
               "scored_compared": sum(r["id"] in scored for r in rows) if scored else None,
               "summary": summary(rows, KEYS), "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1, sort_keys=True))
    write(out_dir, "ours", out)
    return out


# ---------------------------------------------------------------------------------------------------------------- sarvam
def request_body(prompt: str) -> dict:
    """the bench's baseline request (``eval.runner.frontends.Baseline.run``: ``shared.llm.chat_body``) plus ``stream``; ``stream_options``
    only asks for the token count in the last chunk"""
    from eval.runner.config import BASELINE_MODEL
    from shared.llm import chat_body
    body = chat_body(BASELINE_MODEL, [{"role": "user", "content": prompt}], max_tokens=1024, seed=0)
    return dict(body, stream=True, stream_options={"include_usage": True})


def ask(url: str, prompt: str) -> tuple[float, float, int | None, str]:
    """one streamed request -> (ms to the first content chunk, ms to the end, completion tokens, the completion)"""
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(request_body(prompt)).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, first, text, tokens = time.perf_counter(), None, [], None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode("utf-8").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"): tokens = d["usage"].get("completion_tokens")
            piece = ((d.get("choices") or [{}])[0].get("delta") or {}).get("content")
            if piece:
                first = first or time.perf_counter()
                text.append(piece)
    end = time.perf_counter()
    return 1000 * ((first or end) - t0), 1000 * (end - t0), tokens, "".join(text)


def sarvam(out_dir, run=None, per_pair=PER_PAIR, warmup=WARMUP_PER_PAIR) -> dict:
    from eval.runner.config import BASELINE_MODEL
    from eval.runner.frontends import appendix_c_output, appendix_c_prompt
    url = os.environ.get("LLM_URL", "")
    if not url:
        raise SystemExit("set LLM_URL (the vLLM server of the baseline)")
    warm, test = sample(per_pair, warmup)
    for it in warm:
        ask(url, appendix_c_prompt(it["text"]))
    rows = []
    for it in test:
        first, total, tokens, text = ask(url, appendix_c_prompt(it["text"]))
        rows.append({"id": it["id"], "pair": it["pair"], "words": len(it["text"].split()), "first_token_ms": round(first, 3), "total_ms": round(total, 3),
                         "tokens": tokens, "output": appendix_c_output(text)})
    scored = _scored(run, "baseline@e2e")
    out = {"mode": "sarvam", "n": len(rows), "per_pair": per_pair, "warmup_per_pair": warmup, "model": BASELINE_MODEL, "url": url, "environment": environment(),
               "request": {k: v for k, v in request_body("{prompt}").items() if k != "messages"},
               "same_as_scored": sum(r["output"] == scored[r["id"]] for r in rows if r["id"] in scored) if scored else None,
               "scored_compared": sum(r["id"] in scored for r in rows) if scored else None,
               "summary": summary(rows, ["first_token_ms", "total_ms", "tokens"]), "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1, sort_keys=True))
    write(out_dir, "sarvam", out)
    return out


# ---------------------------------------------------------------------------------------------------------------- tts
def _tts_texts(out_dir, run, test):
    """{id: (spoken text, what the bridge reads)} of the measured replies: the run's ``spans@e2e`` trace (with the render trace the bridge
    uses in the bench), else the ``output`` of this folder's latency_ours.json (plain text, no render trace)"""
    from frontend.bridge.text import from_render, from_text
    texts = {}
    p = Path(run) / "trace_spans@e2e.jsonl" if run else None
    if p is not None and p.exists():
        for r in jsonl.read(p):
            t = r["output"].strip()
            texts[r["id"]] = (t, from_render(r, t) if "tagged" in r and "rendered" in r else from_text(t))
    q = Path(out_dir) / "latency_ours.json"
    if q.exists():
        for r in json.loads(q.read_text(encoding="utf-8"))["rows"]:
            texts.setdefault(r["id"], (r["output"].strip(), from_text(r["output"].strip())))
    missing = [it["id"] for it in test if it["id"] not in texts or not texts[it["id"]][0]]
    if missing:
        raise SystemExit(f"tts: no spoken text for {len(missing)} replies: run `ours` into {out_dir} first, or pass --run (a bench run with spans@e2e)")
    return texts


def tts(out_dir, run=None, per_pair=PER_PAIR, warmup=WARMUP_PER_PAIR) -> dict:
    if os.environ.get("FAKE") == "1":
        raise SystemExit("tts needs the voice model: FAKE=1 is for `ours` only")
    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice

    from eval.runner import audio
    from eval.runner.config import LANG, env_path
    from frontend import bridge
    from frontend.bridge.prompt import voice_for
    _, test = sample(per_pair, warmup)
    texts = _tts_texts(out_dir, run, test)
    model = OmniVoice.from_pretrained(env_path("OMNIVOICE"), device_map="cuda:0", dtype=torch.float16)
    rate = int(model.sampling_rate)
    refs, voices = {}, {}
    for pair in PAIRS:
        ref, ref_text = audio._ref_voice(pair)
        y, sr = sf.read(ref, dtype="float32", always_2d=True)
        refs[pair] = ((torch.from_numpy(np.ascontiguousarray(y.mean(axis=1)))[None, :], sr), ref_text)
        t = time.perf_counter()
        voices[pair] = voice_for(model, refs[pair][0], ref_text, LANG[pair])       # prepared once per voice, not part of a reply's time
        refs[pair] += (time.perf_counter() - t,)

    def speak(it, on: bool):
        text, plan = texts[it["id"]]
        (w, sr), ref_text, _ = refs[it["pair"]]
        first = []
        _sync(); t0 = time.perf_counter()
        wav, info = bridge.speak(model, plan if on else text, (w, sr), ref_text, LANG[it["pair"]], enabled=on, seed=rng_for("latency", "tts", it["id"]).getrandbits(31),
                                 voice=voices[it["pair"]] if on else None, on_call=(lambda k, raw: first or first.append(time.perf_counter())) if on else None)
        _sync(); total = time.perf_counter() - t0
        audio_s = np.asarray(wav).size / rate
        return {"total_s": total, "ttfa_s": (first[0] - t0) if first else total, "audio_s": audio_s, "rtf": total / audio_s if audio_s else None,
                    "calls": len(info["calls"]), "arrangement": info.get("arrangement")}

    for it in (test[:2] + test[-2:]):                                                  # warm-up: the first replies of each pair, run and discarded
        speak(it, False); speak(it, True)
    rows = []
    for it in test:
        a, b = speak(it, False), speak(it, True)
        r = {"id": it["id"], "pair": it["pair"], "words": len(it["text"].split()), "text": texts[it["id"]][0], "audio_s": round(b["audio_s"], 3),
                 "arrangement": b["arrangement"], "bridge_calls": b["calls"]}
        for tag, m in (("plain", a), ("bridge", b)):
            r.update({f"{tag}_total_s": round(m["total_s"], 4), f"{tag}_ttfa_s": round(m["ttfa_s"], 4), f"{tag}_audio_s": round(m["audio_s"], 3),
                      f"{tag}_rtf": round(m["rtf"], 4) if m["rtf"] is not None else None})
        rows.append(r)
    keys = [f"{t}_{k}" for t in ("plain", "bridge") for k in ("total_s", "ttfa_s", "rtf")]
    out = {"mode": "tts", "n": len(rows), "per_pair": per_pair, "warmup_per_pair": warmup, "environment": environment(), "model": env_path("OMNIVOICE"),
               "voice_prepare_seconds": {p: round(refs[p][2], 3) for p in PAIRS}, "bridge_enabled_env": os.environ.get("RIME_BRIDGE"),
               "note": ("plain: one model.generate call, so time to first audio = the full synthesis (it is not streaming). bridge: ttfa = time until the "
                     "first call's audio exists (the on_call hook of bridge.speak); the wave is returned whole, so total is the full synthesis."),
               "summary": summary(rows, keys + ["audio_s"]), "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1, sort_keys=True))
    write(out_dir, "tts", out)
    return out


MODES = {"ours": ours, "sarvam": sarvam, "tts": tts}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=sorted(MODES))
    ap.add_argument("--out", required=True, help="folder for latency_<mode>.json")
    ap.add_argument("--run", default=None, help="a finished bench run folder (same_as_scored, render traces for the bridge)")
    ap.add_argument("--per-pair", type=int, default=PER_PAIR)
    ap.add_argument("--warmup-per-pair", type=int, default=WARMUP_PER_PAIR)
    a = ap.parse_args(argv)
    MODES[a.mode](a.out, a.run, a.per_pair, a.warmup_per_pair)


if __name__ == "__main__":
    main(sys.argv[1:])
