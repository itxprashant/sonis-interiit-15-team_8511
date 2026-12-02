"""The frontends under test, one class each, in one registry. A frontend turns raw replies into speakable text and
writes a per-reply trace of what it did (so a lost fact can be traced to the step that lost it).

    spec               its declaration in systems.py: name, levels (uses_tags: a "decode" level with gold tags and an "e2e" level with
                       the tagger's; or raw text, "e2e" only), audio default, report group, baseline flag

The final system is `spans` (the final_v7 tagger's spans -> P1 planner -> frontend/renderer). `rules` is the same frontend on the
rules-only tagger's labels (the A5 control). `baseline` is the PS baseline LLM, its completion unchanged (Appendix C);
`baseline_clean` reads the same completions with the talk around the reply cut. The regex, wfst, plan, plan2, the old rules and
regex_fb frontends were removed on 2026-11-29 (code: branch docs/audit @ b88b2bc; docs/archive/README.md).

Adding one: declare it in systems.py, subclass Frontend with `spec = <the declaration>`, implement run(), add it to FRONTENDS.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import re
import time
from pathlib import Path

from shared.llm import chat_body, post_chat

from .config import BASELINE_MODEL, FAKE, LLM_URL, LLM_WORKERS, OUT, SANITIZE
from .data import gold_tags, items, labels_for, tag_file, xlit_file
from .store import jload, log, write_trace
from .systems import BASELINE, BASELINE_CLEAN, RULES, SPANS, SPANS_NOPLAN, System


def _name_fn(x):
    return lambda core, lang: " ".join(x["names"].get(p.strip(".,"), p) for p in core.split())


class Frontend:
    spec: System

    @property
    def name(self):
        return self.spec.name

    @property
    def uses_tags(self):
        return self.spec.uses_tags

    def levels(self):
        return self.spec.levels()

    def run(self, level):
        raise NotImplementedError


def _byte_bpe_decoder():
    """GPT-2 byte-level map (stand-in character -> byte)"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTES = _byte_bpe_decoder()


def detokenize(s):
    """vLLM serves sarvam-m with a tokenizer whose decoder is missing: completions arrive as byte-level BPE symbols
    ('Ġ' = space, 'Ċ' = newline, 'à¤¦' = one Devanagari character). Reverse the byte map; the tokens themselves are right."""
    if not s or not ("Ġ" in s or "Ċ" in s) or any(ch not in _BYTES for ch in s): return s
    return bytes(_BYTES[ch] for ch in s).decode("utf-8", "replace")


def appendix_c_prompt(reply):
    return (Path(__file__).with_name("appendix_c.txt")).read_text(encoding="utf-8").replace("{reply}", reply, 1)


def appendix_c_output(content):
    """The text the baseline voice gets (Appendix C): the newly generated text with special tokens removed, unchanged. vLLM
    already drops special tokens (skip_special_tokens, its default); ``detokenize`` undoes the byte-level symbols a server
    with a broken tokenizer decoder returns, and is the identity otherwise. Nothing else: no strip, no cleaning."""
    return detokenize(content or "")


def extract_completion(decoded):
    text = decoded.strip().split("</think>")[-1]
    for tag in ("</s>", "<|eot_id|>", "<eos>"): text = text.replace(tag, "")
    return text.strip()


_PREAMBLE = re.compile(r"^\s*(?:\*\*[^*\n]{1,40}:\*\*|here\s*(?:is|['’]s)\b[^\n]*?:)[ \t*]*", re.IGNORECASE)
_META = (r"(?:rule|tts|text-to-speech|original|devanagari|script|transliterat|optimi[sz]ed|character[- ]by[- ]character|maintain|"
         r"convention|pronunciation|spoken format|converted|written as|kept as)")
_COMMENT = re.compile(                                            # the first line of a note the model appends about its own rewrite
    r"^[\s(*_>#-]*(?:notes?\b|key (?:adjustments|changes|decisions)|changes made|explanation|summary of|"
    r"this (?:version|rewrite|response|rewritten)|the response\b|the rules (?:have|are|were)\b|the text-to-speech system\b|"
    r"i(?:'|’)ve\b|i have\b|"
    r"the (?:reply|text|original|rewritten|id|amount|rules|text-to-speech|output|credit card|pan)\b(?=.*\b" + _META + r"))", re.IGNORECASE)
_WRAP = "\"“”*'` \t\n"


def clean_reply(s):
    """-> (reply, dropped). sarvam-m wraps about a third of its replies in talk a TTS would read aloud: a leading 'Here's the
    rewritten reply ...:' line and a trailing changelog ('Note: ...', '(Note: ...)', 'This version: 1. ...', 'Key adjustments
    made: ...'). Drop the preamble, cut at the first later line that opens such a note, strip wrapping quotes / bold.
    Checked on the 519 test replies of holy_out/hist_current: 164 notes cut, nothing left over, no reply emptied."""
    s = _PREAMBLE.sub("", s.strip(), count=1)
    lines = s.split("\n")
    cut = next((i for i, l in enumerate(lines) if i and _COMMENT.match(l)), len(lines))
    return "\n".join(lines[:cut]).strip().strip(_WRAP).strip(), "\n".join(lines[cut:]).strip()


class Baseline(Frontend):
    """sarvam-m 24B with the Part 3 baseline prompt (appendix_c.txt), served by vLLM over
    HTTP (LLM_URL), greedy, thinking off. Completions are cached in llm_cache_baseline.jsonl (key = model + messages), so
    a rerun with every reply cached needs no server (batch: LLM_CACHED=1). ``output`` is the completion unchanged
    (``appendix_c_output``); the TTS gets it as is (audio.py strips no baseline text)."""
    spec = BASELINE
    DECODE = ("Appendix C: the prompt as the only user message, no system message, thinking off, greedy, at most 1024 new tokens; "
              "output = the completion with special tokens removed (vLLM), unchanged")

    def text(self, completion):
        """-> (output, dropped): what goes to the voice, and what was cut from the completion (nothing here)"""
        return appendix_c_output(completion), ""

    def run(self, level):
        its, cache_p, cache = items(), OUT / "llm_cache_baseline.jsonl", {}
        if cache_p.exists():
            with open(cache_p, encoding="utf-8") as handle:
                for l in handle: r = json.loads(l); cache[r["k"]] = r["v"]

        def call(prompt):
            body = chat_body(BASELINE_MODEL, [{"role": "user", "content": prompt}], max_tokens=1024, seed=0)
            k = hashlib.sha1(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if k in cache: return cache[k]
            if FAKE: return {"content": prompt.rstrip("\n").rsplit("\n", 1)[-1], "seconds": 0.0}   # echo the reply (the prompt ends "{reply}\n")
            if not LLM_URL: return {"content": "", "error": "cache miss and no LLM_URL (is the server up? LLM_CACHED=1 with a stale cache?)"}
            try:
                msg, seconds = post_chat(LLM_URL, body, timeout=600)
            except Exception as e:  # noqa: BLE001 - any failure maps to the fallback value
                return {"content": "", "error": f"{type(e).__name__}: {e}"}
            v = {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content"), "seconds": seconds}
            cache[k] = v
            with open(cache_p, "a", encoding="utf-8") as f: f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
            return v

        t0 = time.time(); prompts = [appendix_c_prompt(it["text"]) for it in its]
        with cf.ThreadPoolExecutor(LLM_WORKERS) as ex: res = list(ex.map(call, prompts))
        dt = time.time() - t0
        rows = []
        for it, p, r in zip(its, prompts, res):
            decoded = appendix_c_output(r.get("content", ""))
            output, dropped = self.text(r.get("content", ""))
            rows.append({"id": it["id"], "pair": it["pair"], "input": it["text"], "prompt": p, "completion": r.get("content", ""),
                             "decoded": decoded, "reasoning": r.get("reasoning"), "error": r.get("error"),
                             "output": output, "dropped": dropped, "seconds": r.get("seconds")})
        errors = sum(1 for r in rows if r["error"] or not r["output"].strip())
        if errors == len(rows) and rows and not FAKE: log(f"!!!! baseline: every reply failed, e.g. {rows[0]['error']}")
        write_trace(f"{self.name}@{level}", rows, {"seconds": dt, "ms_per_reply": 1000 * dt / max(len(its), 1), "errors": errors,
                                                    "model": BASELINE_MODEL, "url": LLM_URL, "revision": os.environ.get("SARVAM_REVISION", ""),
                                                    "decode": self.DECODE, "notes_dropped": sum(1 for r in rows if r["dropped"])})


class BaselineClean(Baseline):
    """the baseline's completions (same requests, same cache) with the talk a TTS would read aloud cut (``clean_reply``): the
    'Here is ...:' preamble, trailing notes, wrapping quotes and bold. An extra row beside the exact baseline, not the PS one."""
    spec = BASELINE_CLEAN
    DECODE = Baseline.DECODE.replace("unchanged", "then the 'Here is ...:' preamble, trailing notes and quotes cut (clean_reply)")

    def text(self, completion):
        return clean_reply(extract_completion(appendix_c_output(completion)))


class SpanRenderer(Frontend):
    """tags -> frontend/planner (P1 meaning rules) -> frontend/renderer: the planner rewrites the ambiguous spans (short
    forms, number suffixes, slash scores, clock-shaped durations), then the class grammars and the languages' readers read
    the reply. At e2e it also gets the tagger's attribute probabilities (labels_tagger.json attr_p). The final system."""
    spec = SPANS

    def renderer(self):
        from frontend.planner import render
        return render

    def run(self, level):
        from frontend import settings
        from frontend.fallback.reader import build_reader
        from frontend.renderer.pipeline import SpanFrontend, StoredTags, StoredXlit
        src = self.spec.tags                                                           # tagger | rules (systems.py)
        its, L, xf = items(level), labels_for(level, src), jload(xlit_file(level, src))   # e2e: the sanitized reply the tagger read
        X, want = xf["xlit"], settings.current().xlit
        if xf.get("mode", "rerank") != want:                                           # a run folder keeps one RIME_XLIT, as RIME_BRIDGE
            raise SystemExit(f"{xlit_file(level, src)} was made with RIME_XLIT={xf.get('mode', 'rerank')}, this run has RIME_XLIT={want}: "
                             "use another OUT_DIR or rerun `xlit`")
        want_xfb = bool(settings.current().xlit_fallback and want == "freq")
        if want == "freq" and bool(xf.get("xlit_fallback", False)) != want_xfb:
            raise SystemExit(f"{xlit_file(level, src)} was made with RIME_XLIT_FALLBACK={xf.get('xlit_fallback', False)}, "
                             f"this run has {want_xfb}: use another OUT_DIR or rerun `xlit`")
        T = jload(tag_file(src)) if level == "e2e" else {}
        if level == "decode":
            T = gold_tags()                                                            # GOLD=v14 | v7; v7 carries attrs, attr_p, conf
            if xf.get("gold", "v14") != T["gold"]:
                raise SystemExit(f"{xlit_file(level, src)} was made with GOLD={xf.get('gold', 'v14')}, this run has GOLD={T['gold']}: rerun `xlit decode`")
        reader = build_reader(fake=FAKE) if settings.current().fallback else None        # the parse-only fallback (RIME_FALLBACK=off: the ablation); FAKE: FakeProposer
        sense, mode = None, settings.current().sense                                   # short-form meanings (RIME_SENSE: lora | pair | l2r | 0; FAKE: no model)
        if mode in ("lora", "pair") and not FAKE:
            from frontend.planner.sense_pair import SensePair
            sense = SensePair.load(kind=mode)                                          # $SENSE_LORA (the jobs: weights/sense_lora_large_2) / $SENSE_PAIR (research option, weights not shipped)
        elif mode == "l2r" and not FAKE:
            from frontend.planner.sense_mlm import SenseRanker

            from .config import MLM
            sense = SenseRanker.load(MLM or "google/muril-base-cased")                  # cluster: $MURIL_DIR (compute nodes are offline)
        fe = SpanFrontend(StoredTags(L, T.get("attrs"), T.get("attr_p"), T.get("conf"), v14=(level == "decode" and T["gold"] == "v14")), xlit=StoredXlit(X),
                          reader=reader, render=self.renderer(), sense=sense)
        rows, errors, t0 = [], 0, time.time()
        for it in its:
            rec = {"id": it["id"], "pair": it["pair"], "input": it["text"], "labels": L[it["id"]], "xlit": X[it["id"]]}
            try:
                rec["output"] = fe.render_item(it["id"], it["text"], it["pair"], trace=rec)
            except Exception as e:  # noqa: BLE001 - the failure is recorded and the run goes on
                errors += 1; rec.update(error=f"{type(e).__name__}: {e}", output=it["text"])
            rows.append(rec)
        dt = time.time() - t0
        meta = dict(seconds=dt, ms_per_reply=1000 * dt / max(len(its), 1), errors=errors, **fe.meta())   # settings in force; fallback stats when on
        if level == "decode": meta["gold"] = T["gold"]
        meta["settings"]["sanitize"] = SANITIZE and level == "e2e"   # the bench sanitized the replies (stage switch SANITIZE); decode reads them as written
        write_trace(f"{self.name}@{level}", rows, meta)


class SpansNoPlan(SpanRenderer):
    """the span renderer alone, without the planner: the final system before 29 Nov (frontend/experiments/plan_spans)."""
    spec = SPANS_NOPLAN

    def renderer(self):
        from frontend.renderer.render import render
        return render


class RulesSpans(SpanRenderer):
    """the final frontend (planner, renderer, transliteration, fallback) on the rules-only tagger's labels (bench `tag rules`,
    `xlit e2e rules`): what the trained tagger adds over hand-written rules (the A5 control)."""
    spec = RULES


FRONTENDS = {f.name: f for f in (SpanRenderer(), SpansNoPlan(), RulesSpans(), Baseline(), BaselineClean())}


def systems():
    """every '<frontend>@<level>' the registry defines"""
    return [f"{n}@{lv}" for n, f in FRONTENDS.items() for lv in f.levels()]


def stage_run(name, level="e2e"):
    if name not in FRONTENDS: raise SystemExit(f"unknown frontend {name!r}; known: {sorted(FRONTENDS)}")
    f = FRONTENDS[name]
    if level not in f.levels(): raise SystemExit(f"{name} has no level {level!r} (it has {f.levels()})")
    f.run(level)
