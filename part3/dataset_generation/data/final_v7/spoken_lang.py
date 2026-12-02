"""Spoken-as language pass (2 Dec): an open model (Gemma 4 31B on a local vLLM) re-decides the `lang` of every PLAIN word written in
Latin letters as THE LANGUAGE IT SHOULD BE SPOKEN IN, not the language of the sentence around it. Tags, spans and every other lang stay.

    python -m dataset_generation.data.final_v7.spoken_lang --files a.jsonl+b.jsonl --root $W/final_v7 --out $W/final_v7/spoken \
           --url http://127.0.0.1:8000/v1 --model google/gemma-4-31B-it [--shard 0/6] [--workers 128] [--limit N]
    python -m dataset_generation.data.final_v7.spoken_lang --merge --files ... --root $W/final_v7 --out $W/final_v7/spoken --shards 6

Why: the tagger's plain-word lang drives transliteration (frontend/renderer/pipeline.py word_need). Under the old convention an Indian
word in an English sentence ("2 Paneer Tikka and 1 Butter Naan", "50 paise") was `en`, stayed in Latin letters and the voice said it
the English way. New convention (docs/components/tags.md): a plain word's lang is the language whose pronunciation a bilingual Indian
speaker would naturally use for that word in that sentence.

Asked: PLAIN words whose letters are all Latin (edge punctuation allowed), in hi-en and ta-en rows. Not asked: native-script words
(their script decides), words with digits, English stem + glued Tamil suffix (`ticket-ஐ`, stays en: tags.md C1), spans.
Per row: one request, JSON constrained to {"w1": "hi"|"en", ...} (ta-en: "ta"|"en"); temperature 0, seed 4. A row whose answer fails
keeps its old langs (status error). Output row = input row with langs updated + old_langs + spoken {status, model, prompt, changed}.
Shard outputs: OUT_shards/<path under ROOT>.s<i>of<n>.jsonl (resumable by row index); --merge writes OUT/<path under ROOT> in input order and
prints the flips (old -> new) with the most frequent words. Stdlib only.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import re
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_generation.data.final_v7.label import body, post

NATIVE = {"hi-en": "hi", "ta-en": "ta"}
NAME = {"hi": "Hindi", "ta": "Tamil"}
LATIN_WORD = re.compile(r"^[\"'(\[“‘]*([A-Za-z]+(?:['’-][A-Za-z]+)*)[\"')\]”’.,!?;:…]*$")

SYSTEM = """# Role
You help an Indian text-to-speech system. A reply written in {L}-English ({pair}) is given; some words in it are marked [[wN: word]].
For EACH marked word decide the language it should be SPOKEN in: the language whose pronunciation a bilingual {L}-English speaker in
India would naturally use for that word in this sentence. This is about pronunciation, not about which language the sentence is in.

# Rules
- A word of Indian origin written in Latin letters is "{n}" even inside an English sentence: food (paneer, naan, tikka, roti, dal,
  biryani, dosa, idli, chai, masala, lassi), money words (paise, paisa, rupaye, lakh, crore), festivals, rituals and culture (Diwali,
  Holi, Pongal, puja, mandir, kolam), everyday Indian terms (challan, dhaba, kirana, jugaad, mela, sabzi, kurta, saree, dupatta),
  forms of address and kinship (ji, bhaiya, didi, anna, akka, amma, appa, saar).
- A {L} word written in Latin letters is "{n}" ({ex}).
- An English word is "en" even inside a {L} sentence: bill, number, order, delivery, confirm, payment, phone, ticket, please, sir, madam.
  Common English loanwords that Indians say the English way stay "en".
- A spelling that is a word in both languages is decided by its meaning here ({hom}).
- Interjections and chat fillers: the language they come from (haan, accha, achha, seri, aiyo are "{n}"; ok, hello, bye are "en").
- If unsure, choose the language a native speaker would most naturally pronounce the word in.

# Output
JSON only: {{"w1": "{n}" or "en", "w2": ...}}, one key per marked word."""
EXAMPLES = {"hi": ("hai, kya, aapka, nahi, baje, kal", "'main' is \"hi\" as मैं, \"en\" in 'main gate'; 'to' is \"hi\" as तो, \"en\" in 'go to'"),
            "ta": ("irukku, varum, ungaloda, sollunga, paarunga", "'naan' is \"ta\" as நான் (I) and also \"ta\" as the bread; 'la' is \"ta\" as ல")}


def system_text(pair):
    n = NATIVE[pair]; ex, hom = EXAMPLES[n]
    return SYSTEM.format(L=NAME[n], pair=pair, n=n, ex=ex, hom=hom)


PROMPT_SHA = hashlib.sha1((system_text("hi-en") + system_text("ta-en")).encode()).hexdigest()[:10]


def asked(row):
    """indices of the plain Latin-letter words of a hi-en / ta-en row"""
    if row.get("pair") not in NATIVE:
        return []
    return [i for i, (w, t) in enumerate(zip(row["tokens"], row["tags"])) if t == "PLAIN" and LATIN_WORD.match(w)]


def user_text(row, idx):
    pos = {i: k for k, i in enumerate(idx, 1)}
    return " ".join(f"[[w{pos[i]}: {w}]]" if i in pos else w for i, w in enumerate(row["tokens"]))


def schema(pair, n):
    allowed = [NATIVE[pair], "en"]
    return {"type": "object", "properties": {f"w{k}": {"type": "string", "enum": allowed} for k in range(1, n + 1)},
            "required": [f"w{k}" for k in range(1, n + 1)], "additionalProperties": False}


def apply(row, idx, got, model):
    langs = list(row["langs"]); changed = []
    for k, i in enumerate(idx, 1):
        v = got.get(f"w{k}")
        if v in (NATIVE[row["pair"]], "en") and v != langs[i]:
            changed.append([i, row["tokens"][i], langs[i], v]); langs[i] = v
    return dict(row, langs=langs, old_langs=row["langs"], spoken={"status": "ok", "model": model, "prompt": PROMPT_SHA, "changed": changed})


_cache, _lock = {}, threading.Lock()


def label_row(row, url, model):
    idx = asked(row)
    if not idx:
        return dict(row, spoken={"status": "none", "model": model, "prompt": PROMPT_SHA, "changed": []})
    key = (row["pair"], re.sub(r"\d", "0", user_text(row, idx)))       # swaps differ in digits only: ask once
    with _lock:
        got = _cache.get(key)
    if got is None:
        msgs = [{"role": "system", "content": system_text(row["pair"])}, {"role": "user", "content": user_text(row, idx)}]
        try:
            raw = post(url, body(model, msgs, 12 * len(idx) + 32, response_format={
                "type": "json_schema", "json_schema": {"name": "spoken", "schema": schema(row["pair"], len(idx)), "strict": True}}))
            got = json.loads(raw or "{}")
        except Exception:  # noqa: BLE001 - a failing row keeps its langs
            return dict(row, spoken={"status": "error", "model": model, "prompt": PROMPT_SHA, "changed": []})
        with _lock:
            _cache[key] = got
    return apply(row, idx, got, model)


def files_of(spec):
    return [f for part in spec.split("+") for f in sorted(glob.glob(part))]


def out_path(out, root, f):
    return os.path.join(out, os.path.relpath(f, root))


def shard_path(out, root, f, i, n):
    """shard files live under OUT_shards/, never beside the merged file: a training glob (swaps/*.jsonl) must not pick them up
    (2 Dec: it did, and the swap rows entered training twice, once unfiltered)"""
    return os.path.join(out.rstrip("/") + "_shards", os.path.relpath(f, root)) + f".s{i}of{n}.jsonl"


def run(a):
    i, n = map(int, a.shard.split("/"))
    for f in files_of(a.files):
        o = shard_path(a.out, a.root, f, i, n); os.makedirs(os.path.dirname(o), exist_ok=True)
        done = set()
        if os.path.exists(o):
            done = {json.loads(l)["_k"] for l in open(o, encoding="utf-8") if l.strip()}
        rows = [(k, json.loads(l)) for k, l in enumerate(open(f, encoding="utf-8")) if l.strip() and k % n == i and k not in done]
        if a.limit: rows = rows[:a.limit]
        print(f"{f}: {len(rows)} rows to do ({len(done)} done)", flush=True)
        with open(o, "a", encoding="utf-8") as fo, cf.ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(label_row, r, a.url, a.model): k for k, r in rows}
            for m, fu in enumerate(cf.as_completed(futs), 1):
                r = fu.result(); r["_k"] = futs[fu]
                fo.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
                if m % 2000 == 0: fo.flush(); print(f"  {m}/{len(rows)}", flush=True)


# Kept as labelled before (2 Dec audit of the first 14k rows): spellings that are a word in both languages (Gemma flipped `Is trip mein`,
# `Main head office`, `IGNOU me issue` to en and `hi, i am upset` to hi; the old labels and the homograph_lang suite family already decide
# these), and an English stem with a glued suffix (`account-la`: en by tags.md C1).
PROTECTED = {"tab", "to", "the", "do", "main", "me", "mein", "hi", "is", "are", "he", "pass", "door", "mat", "log", "bar", "us", "so", "per",
             "bas", "lag", "than", "then", "ipo", "ur", "man", "thu", "en", "a", "i", "no", "or", "in", "on", "at", "be", "she", "par", "pe",
             "se", "ho", "mud", "lad", "nag", "pen", "pal", "tan", "ab", "tak", "tho", "toh", "we", "am", "an", "it", "na", "ne",
             "ki", "ke", "ka", "ko", "hai", "mai", "may", "jab", "kal", "yr", "b", "u", "d", "m", "s"}


# Only en -> native flips are kept (2 Dec, C6r): the native -> en flips (9k `hi -> en`: share, total, number; 9k `ta -> en`: bro, boss)
# matched the new wording but undid what the eval gold and the readers expect of a Hinglish / Tanglish reply (a plain `Hb`, `bps`, `docs`,
# `Tab.` labelled hi is expanded and read natively): C6r lost 48 / won 29 spans against C3, 26 of them ABBREVIATION. The convention
# change is about Indian words in English, so the native side is never moved to en. English words Gemma moved to native (dose, app,
# bus, rupees, lamp ...; merge reports of 2 Dec), interjections and one- or two-letter tokens keep their lang too.
EN_NOISE = {"dose", "doses", "app", "apps", "bus", "rupees", "rupee", "lamp", "ocean", "hope", "victory", "film", "logo", "key", "up", "sun",
            "mile", "bay", "use", "budget", "lotus", "temple", "band", "pack", "packet", "confirm", "sat", "tue", "deri", "hmm", "hmmm", "uh",
            "uhh", "uhhh", "uhm", "um", "oh", "aa", "aaa", "ha", "haha", "hahaha", "hahahahahaha", "tamil", "hindi", "india", "indian",
            "hindu", "bollywood", "nadu", "bihar", "num", "pro", "pov", "edu", "nav", "ipa", "os", "ai", "ind", "mg", "kb", "km", "re", "ya",
            "appove", "hope", "ocean", "film", "karenge", "karo", "panranga", "kiya", "isk", "bwn", "xong", "victory", "rector"}
SHORT_OK = {"ji", "la", "nu"}


def keep_flip(word: str, old: str = "en", new: str = "hi") -> bool:
    core = word.lower().strip(".,!?;:\"'()[]“”‘’…")
    if core in PROTECTED or "-" in core: return False
    if old != "en" or new == "en": return False                     # only en -> native (never native -> en, nor hi <-> ta)
    if core in EN_NOISE or (len(core) <= 2 and core not in SHORT_OK): return False
    return True


def filter_row(r):
    """undo the flips keep_flip refuses; record them under spoken.reverted"""
    sp = r.get("spoken") or {}
    allc = (sp.get("changed") or []) + (sp.get("reverted") or [])
    if not allc:
        return r
    langs = list(r["langs"]); kept, rev = [], []
    for c in allc:
        i, w, old, new = c
        ok = keep_flip(w, old, new)
        (kept if ok else rev).append(c)
        langs[i] = new if ok else old
    return dict(r, langs=langs, spoken=dict(sp, changed=kept, reverted=rev))


def merge(a):
    flips, words, status = collections.Counter(), collections.defaultdict(collections.Counter), collections.Counter()
    for f in files_of(a.files):
        got = {}
        for s in range(a.shards):
            p = shard_path(a.out, a.root, f, s, a.shards)
            if os.path.exists(p):
                for l in open(p, encoding="utf-8"):
                    if l.strip():
                        r = json.loads(l); got[r.pop("_k")] = r
        src = [l for l in open(f, encoding="utf-8") if l.strip()]
        missing = [k for k in range(len(src)) if k not in got]
        o = out_path(a.out, a.root, f); os.makedirs(os.path.dirname(o), exist_ok=True)
        with open(o, "w", encoding="utf-8") as fo:
            for k, l in enumerate(src):
                r = filter_row(got.get(k) or dict(json.loads(l), spoken={"status": "missing", "changed": []}))
                status[r["spoken"]["status"]] += 1; status["reverted_words"] += len(r["spoken"].get("reverted", []))
                for _i, w, old, new in r["spoken"]["changed"]:
                    flips[(old, new)] += 1; words[(old, new)][w.lower().strip(".,!?;:\"'()")] += 1
                fo.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"{o}: {len(src)} rows, {len(missing)} missing", flush=True)
    print("status", dict(status))
    for (old, new), c in flips.most_common():
        print(f"{old} -> {new}: {c} words; top: " + ", ".join(f"{w}({k})" for w, k in words[(old, new)].most_common(60)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True, help="'+'-joined paths / globs"); ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--url"); ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--workers", type=int, default=128); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--merge", action="store_true"); ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args(argv)
    merge(a) if a.merge else run(a)


if __name__ == "__main__":
    main()
