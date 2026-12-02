"""Score every system on every gold span, write the row tables and joined.jsonl, then the report.

rows/spans.csv    one row per system x gold span (group = fact | other | name): text verdict, heard per ASR view, lost_at
rows/replies.csv  one row per system x reply: reply score as text and as heard
rows/tagger.csv   one row per gold span: did the tagger give it a run of its class
joined.jsonl      per system x reply everything together: input, output, trace, transcripts, span rows

Verdicts. Text: an accepted reading is in the output and no forbidden one (Appendix B), compared script / spacing /
punctuation-free and with spelling variants folded (eval.scoring.text.appears_in / fold_words). Heard (facts): the same on the transcript, or p3_score.fact_said recovers the
value (ASR may write digits or another script). Names: sound-alike match of the native form, in native script.
LLM judge (when judge_gemma.json exists, the judge stage): llm_verdict / llm_said per fact and other span, llm_reply per reply,
llm_ok = the span is `correct` and the reply `same` (eval.scoring.llm_judge).
"""
from __future__ import annotations

import collections
import json
import os
import re
from pathlib import Path

from .audio import clip_of, texts_of
from .config import ASRS, AUDIO, GOLD, OUT, REVIEWED, SKIP
from .data import gold_tags, items, labels_for, tag_ok, tag_types
from .frontends import systems
from .judge import JUDGE_FILE
from .report import write_report
from .store import jload, log, read_trace

LEFTOVER = re.compile(r"[0-9₹%@#*/:°~×+$€£]")                   # characters a TTS cannot read: not fully verbalised


def asr_views():
    """{view: transcript getter}; a view is '<asr>_<mode>' ('whisper' alone), only for ASRs that have run"""
    views = {}
    for name, modes in ASRS.items():
        if name == "whisper_v3": continue                         # the PS's CER tool: its own columns (ps_columns), not a heard view
        text = jload(f"asr_{name}.json", {}).get("text")
        if text:
            for m in modes:
                views[name if name == "whisper" else f"{name}_{m}"] = lambda key, t=text, m=m: (t.get(key) or {}).get(m)
    return views


def ps_files():
    """the PS automatic measures' inputs: {"text": {clip key: whisper_v3 transcript}, "sv": {clip key: cosine}}, only for the files that exist"""
    out = {}
    if (t := jload("asr_whisper_v3.json", {}).get("text")): out["text"] = {k: (v or {}).get("text") for k, v in t.items()}
    if (v := jload("sv.json", {}).get("sim")): out["sv"] = v
    return out


def spoken():
    """the systems whose text went to TTS: AUDIO when set, else the list the tts stage recorded in tts.json (a judge copy of an
    ablation arm that spoke spans_noplan@e2e or spans@decode), else the default AUDIO"""
    if os.environ.get("AUDIO"): return set(AUDIO)
    return set(jload("tts.json", {}).get("audio") or AUDIO)


def ps_columns(ps, system, it, text, audio=AUDIO):
    """the reply row's PS measures (a column exists only where its file does): ps_cer_tts = whisper_v3 transcript vs the text sent to TTS,
    ps_cer_gold = vs the item's gold spoken text, sv = speaker similarity; None for a system that was not sent to audio"""
    from eval.scoring.cer import cer
    key, out = clip_of(system, it["pair"], text), {}
    if "text" in ps:
        h = ps["text"].get(key) if system in audio else None
        out["ps_cer_tts"], out["ps_cer_gold"] = (cer(text, h), cer(it["oracle"], h)) if h is not None else (None, None)
    if "sv" in ps: out["sv"] = ps["sv"].get(key) if system in audio else None
    return out


def reviewed(its):
    """REVIEWED=1: the reading conventions plus the readings found by hand (eval/experiments/scorer_audit/extra_readings.json), for every system alike. The default is the answer list alone"""
    if not REVIEWED: return ""
    import eval.scoring.text as T
    T.CONVENTIONS = True
    extra = json.loads((Path(__file__).parents[1] / "experiments/scorer_audit/extra_readings.json").read_text(encoding="utf8"))
    extra.pop("_doc")
    found = 0
    for it in its:
        for k, f in enumerate(it["facts"]):
            if (e := extra.get(f"{it['id']}#{k}")): f["readings"] = list(f["readings"]) + e["add"]; found += 1
    return f" Reviewed scoring: conventions on, {found} facts with added readings."


class Judge:
    """the text and audio verdicts for one span"""

    def __init__(self):
        from eval.scoring import p3_score
        from eval.scoring.p3bridge import to_p3
        from eval.scoring.text import (
            appears_in,
            cardinal_days,
            contained,
            currency_moved,
            norm,
        )
        self.L, self.appears, self.contained, self.to_p3, self.norm = p3_score, appears_in, contained, to_p3, norm
        self.days, self.moved = cardinal_days, currency_moved

    def strict(self, span, text):
        """-> (an accepted reading is said, a forbidden reading is said outside an accepted one): ``eval.scoring.text.strict``"""
        from eval.scoring.text import strict
        return strict(span, text)

    def heard(self, span, transcript):
        """strict verdict on an ASR transcript. An ASR writes `UPI` for a spoken `u p i`, so for an address the part after "at" is compared with its
        spaces removed: the handle must still be the right one, but how the ASR spaced it is not the frontend's doing"""
        if self.strict(span, transcript)[0]: return True
        if span.get("cls") != "EMAIL": return False
        def squash(x):
            w = self.norm(x).split()
            return " ".join(w[:w.index("at")]) + "|" + "".join(w[w.index("at") + 1:]) if "at" in w else ""
        t = squash(transcript)
        return any((q := squash(r)) and q in t for r in span.get("readings", []))

    def value(self, fact, text, digits=False):
        """does the text say the fact's VALUE, whatever the wording? None where the value scorer cannot express the fact.
        digits=False (a frontend's text, which a TTS reads): the value must be in words, a leftover digit says nothing.
        digits=True (an ASR transcript, which may write "5000"): digits count."""
        from eval.scoring.p3bridge import to_range
        if fact.get("cls") == "EMAIL" and not digits: return None  # fact_said matches an address by the first letters of its name (3.9% false accepts):
                                                                    # not a control for text. For an ASR transcript (digits=True) it is the only way to read
                                                                    # an address written in native script, so it stays there, as in the earlier runs: LENIENT
        spec = to_range(fact) if fact.get("cls") == "RANGE" else (self.to_p3(fact) or (None, None))[1]
        if spec is None: return None
        if not digits: text = re.sub(r"[0-9०-९]", " ", text)
        try: return bool(self.L.fact_said(spec, text))
        except Exception: return None  # noqa: BLE001 - any failure maps to the fallback value

    def name_text(self, n, text):
        return bool(self.L.name_said(n["native"], None, text, thr=85)) and bool(re.search(r"[ऀ-ॿ஀-௿]", text))

    def name_heard(self, n, text):
        return bool(self.L.name_said(n["native"], n["surface"], text))


def judged(verdicts, system, it, group, k):
    """llm_* columns of one span from judge_gemma.json ({} when the judge has not run; None values where it gave no answer)"""
    if not verdicts or group == "name": return {}
    from eval.scoring.llm_judge import llm_ok
    s, r = verdicts["spans"].get(f"{system}|{it['id']}|{group}|{k}"), verdicts["replies"].get(f"{system}|{it['id']}")
    if s is None or r is None: return {"llm_verdict": None, "llm_said": None, "llm_reply": None, "llm_ok": None}
    v = verdicts.get("settings", {}).get("version", "v1")
    return {"llm_verdict": s["verdict"], "llm_said": s["said_as"], "llm_reply": r["verdict"], "llm_ok": llm_ok(s["verdict"], r["verdict"], v)}


def score_reply(J, it, system, text, labels, views, verdicts=None, audio=AUDIO):
    """-> (span rows, reply row, transcripts)"""
    level = system.split("@")[1] if "@" in system else None
    key = clip_of(system, it["pair"], text)
    heard = {v: get(key) for v, get in views.items()} if system in audio else {}
    heard = {v: h for v, h in heard.items() if h is not None}
    base = {"system": system, "id": it["id"], "pair": it["pair"], "slice": it["slice"]}
    rows = []
    for group, spans in (("fact", it["facts"]), ("other", it["others"]), ("name", it["names"])):
        for k, s in enumerate(spans):
            cls = {"fact": s.get("cls"), "other": s.get("kind"), "name": "NAME"}[group]
            types = tag_types(it, labels, s["surface"]) if labels else None
            row = dict(base, group=group, k=k, cls=cls, surface=s["surface"], tag_types="|".join(types or []),
                       tag_ok=tag_ok(cls, types) if labels else None)
            if group == "name":
                row.update(text_ok=J.name_text(s, text), forbidden=False, value=None)
                for v, h in heard.items(): row[f"heard_{v}"] = J.name_heard(s, h)
            else:
                acc, bad = J.strict(s, text)
                row.update(text_ok=acc and not bad, forbidden=bad, value=J.value(s, text) if group == "fact" else None)
                for v, h in heard.items():
                    # an ASR writes digits, so a fact said right must not fail on them. The numbers check alone cannot see a missing currency word, a range read as
                    # clock times or a dropped "dot", so it counts only when the text was right: the reading is settled there, the ASR only has to carry the numbers
                    row[f"heard_{v}"] = J.heard(s, h) or (group == "fact" and row["text_ok"] and bool(J.value(s, h, digits=True)))
            row.update(judged(verdicts, system, it, group, k))
            if not row["text_ok"]:
                row["lost_at"] = "frontend" if level is None or not labels else ("tagger" if row["tag_ok"] is False else "normaliser")
            elif heard and not any(row[f"heard_{v}"] for v in heard): row["lost_at"] = "tts_asr"
            else: row["lost_at"] = ""
            rows.append(row)
    scored = [r for r in rows if r["group"] != "other"]           # the reply score counts facts and names
    reply = dict(base, facts=sum(r["group"] == "fact" for r in rows), reply=J.L.reply_score([r["text_ok"] for r in scored if r["group"] == "fact"],
                                                                                         [r["text_ok"] for r in scored if r["group"] == "name"]),
                 all_facts_ok=all(r["text_ok"] for r in rows if r["group"] == "fact"), leftover_symbols=len(LEFTOVER.findall(text)))
    if verdicts: reply["llm_reply"] = (verdicts["replies"].get(f"{system}|{it['id']}") or {}).get("verdict")
    for v, h in heard.items():
        reply[f"reply_{v}"] = J.L.reply_score([r[f"heard_{v}"] for r in scored if r["group"] == "fact"],
                                                 [r[f"heard_{v}"] for r in scored if r["group"] == "name"])
        reply[f"cer_{v}"] = J.L.cer(it["oracle"], h)
    return rows, reply, heard


def stage_score():
    import pandas as pd
    J, its = Judge(), items()
    view = {"e2e": {it["id"]: it for it in items("e2e")}}           # SANITIZE=1: e2e systems read the sanitized reply
    if (note := reviewed(its)): log(note)
    names = [s for s in systems() if read_trace(s) and s.split("@")[0] not in SKIP] + ["oracle", "raw"]
    texts = {s: texts_of(s) for s in names}
    traces = {s: read_trace(s) for s in names if "@" in s}
    labels = {"decode": labels_for("decode"), "e2e": jload("labels_tagger.json", {"labels": {}})["labels"]}
    views, ps, audio = asr_views(), ps_files(), spoken()
    verdicts = jload(JUDGE_FILE, {})
    if verdicts: log(f"score: LLM judge verdicts for {len(verdicts['replies'])} texts ({len(verdicts['errors'])} errors)")
    SP, RE, TG = [], [], []
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    with open(OUT / "joined.jsonl", "w", encoding="utf-8") as jf:
        for it in its:
            for group, spans in (("fact", it["facts"]), ("other", it["others"]), ("name", it["names"])):
                for s in spans:
                    cls = {"fact": s.get("cls"), "other": s.get("kind"), "name": "NAME"}[group]
                    types = tag_types(view["e2e"][it["id"]], labels["e2e"].get(it["id"]) or [], s["surface"])
                    TG.append({"id": it["id"], "pair": it["pair"], "slice": it["slice"], "group": group, "cls": cls, "surface": s["surface"],
                                   "tag_types": "|".join(types or []), "tag_ok": tag_ok(cls, types)})
            for s in names:
                text = texts[s].get(it["id"])
                if text is None: continue
                level = s.split("@")[1] if "@" in s else None
                uses_tags = "@" in s and "labels" in (traces[s].get(it["id"]) or {})
                seen = view.get(level, {}).get(it["id"], it)
                rows, reply, heard = score_reply(J, seen, s, text, labels[level].get(it["id"]) if uses_tags else None, views, verdicts, audio)
                reply.update(ps_columns(ps, s, seen, text, audio))
                SP += rows; RE.append(reply)
                jf.write(json.dumps({"system": s, "id": it["id"], "pair": it["pair"], "slice": it["slice"], "input": seen["text"], "output": text,
                                         "oracle": it["oracle"], "trace": traces.get(s, {}).get(it["id"]), "heard": heard, "spans": rows},
                                    ensure_ascii=False, default=str) + "\n")
    spans, replies, tagger = pd.DataFrame(SP), pd.DataFrame(RE), pd.DataFrame(TG)
    for name, df in (("spans", spans), ("replies", replies), ("tagger", tagger)): df.to_csv(OUT / "rows" / f"{name}.csv", index=False)
    write_report(spans, replies, tagger, names, list(views), token_scores(its, labels["e2e"], None if GOLD == "v14" else gold_tags()["labels"]))
    log(f"score: {len(SP)} span rows, {len(RE)} reply rows -> {OUT / 'REPORT.md'}")


def token_scores(its, pred, gold=None):
    """tagger accuracy per whitespace token vs the gold labels: type, language, and per gold type. ``gold`` = {id: labels} (default the
    items' v14 ``gold_labels``; ``GOLD=v7|v7n`` passes the overlay's labels)"""
    split = lambda l: (("PLAIN", l.lower()) if l in ("HI", "EN", "TA") else (l.split("-", 1)[1].split(".")[0], l.split(".")[-1]))
    n = typ = lang = 0; per = collections.defaultdict(lambda: [0, 0])
    for it in its:
        gl = it["gold_labels"] if gold is None else gold[it["id"]]
        if len(gl) != len(pred.get(it["id"]) or []):     # SANITIZE=1 changed the reply's word count
            continue
        for g, p in zip(gl, pred.get(it["id"]) or []):
            (gt, gl), (pt, pl) = split(g), split(p)
            n += 1; typ += gt == pt; lang += gl == pl; per[gt][0] += gt == pt; per[gt][1] += 1
    return {"n": n, "type_acc": 100 * typ / max(n, 1), "lang_acc": 100 * lang / max(n, 1), "per_type": {k: 100 * a / b for k, (a, b) in per.items()}}
