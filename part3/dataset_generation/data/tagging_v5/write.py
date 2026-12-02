"""Gemma writes fresh agent replies for gemma_v5 (sprint 2026-11-18). Briefs come from targets.py (our rules); the text is
Gemma 4 31B's. Resumable: briefs already in --out are skipped.

  python -m dataset_generation.data.tagging_v5.write --n 12000 --out W/tagger_v5/data/synth_raw.jsonl --url http://127.0.0.1:PORT/v1
  python -m dataset_generation.data.tagging_v5.write --n 4 --dry      # print 4 prompts, no server

Output line: {id, pair, domain, register, act, script, targets, k, text, brief_id, status}. One brief -> K replies.
RNG namespace "tagging_v5_synth" (seed 4), disjoint from the eval set's "eval_set".
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import threading
import time

from shared.rng import rng_for

from .targets import ACTS, DOMAINS, REGISTERS, TARGETS

MODEL = "google/gemma-4-31B-it"
K = 5                                                     # replies per brief

SCRIPTS = {
    "hi-en": [("latin", 0.80, "Hindi in LATIN letters (romanised, as people type it), mixed with English words in Latin letters."),
              ("devanagari", 0.12, "Hindi in DEVANAGARI script, English words in Latin letters."),
              ("mixed", 0.08, "mostly romanised Hindi, but a few Hindi words in Devanagari, English in Latin letters.")],
    "ta-en": [("tamil", 0.65, "Tamil in TAMIL SCRIPT, English words in LATIN letters, often with Tamil suffixes glued to English words (meeting-ல, account-க்கு)."),
              ("tanglish", 0.30, "Tamil in LATIN letters (romanised Tanglish: unga, irukku, pannunga), English words in Latin letters."),
              ("tamil_all", 0.05, "Tamil in Tamil script, and some English words also written in Tamil script (அக்கவுண்ட், பேமெண்ட்).")],
}

SYSTEM = """You write realistic messages that an Indian customer-service voice agent is about to SPEAK or send to a customer
(banks, hospitals, shops, railways, telecom, government offices and so on). They are training data for a text-normalisation
tagger, so they must look exactly like real agent text: specific, natural, varied, never a template.

Rules
- Follow the language pair and script instruction exactly.
- Each message must contain every listed phenomenon at least once, written the way real Indian agent text writes it.
- Invent your OWN values (numbers, names, codes, dates). The examples in brackets only show the shape: never copy them.
  Use different values in every message.
- Make the meaning of every number, code and short form clear from the words around it.
- Write {k} messages that differ from each other in sentence shape, opening, length and wording.
- Each message has at most 40 words. Aim for the length given.
- Output exactly {k} lines, numbered "1)" to "{k})", one message per line, nothing else.
"""


def briefs(n):
    """n briefs, seeded; targets weighted, scarce families up-weighted, confusers in about half of them"""
    rng = rng_for("tagging_v5_synth", "briefs")
    keys = sorted(TARGETS); w = [TARGETS[k][1] for k in keys]
    main = [k for k in keys if TARGETS[k][0] != "confuser"]; mw = [TARGETS[k][1] for k in main]
    conf = [k for k in keys if TARGETS[k][0] == "confuser"]; cw = [TARGETS[k][1] for k in conf]
    out = []
    for i in range(n):
        pair = "hi-en" if i % 2 == 0 else "ta-en"
        t = rng.choices(main, weights=mw, k=rng.choice([1, 2, 2, 3]))
        if rng.random() < 0.5: t += rng.choices(conf, weights=cw, k=1)
        t = list(dict.fromkeys(t))
        sc = SCRIPTS[pair]; s = rng.choices(sc, weights=[x[1] for x in sc])[0]
        out.append({"brief_id": f"v5s:{pair}:{i:06d}", "pair": pair, "domain": rng.choice(DOMAINS), "register": rng.choice(REGISTERS),
                        "act": rng.choice(ACTS), "script": s[0], "script_text": s[2], "targets": t, "n_words": rng.choice([10, 15, 20, 25, 30, 38])})
    del w
    return out


def messages(b):
    lines = "\n".join(f"- {TARGETS[t][2]}" for t in b["targets"])
    user = (f"Language pair: {b['pair']}\nScript: {b['script_text']}\nDomain: {b['domain']}\nRegister: {b['register']}\n"
            f"Speech act: {b['act']}\nLength: about {b['n_words']} words\n\nPhenomena every message must contain:\n{lines}\n\n"
            f"Write the {K} messages.")
    return [{"role": "system", "content": SYSTEM.replace("{k}", str(K))}, {"role": "user", "content": user}]


NUM = re.compile(r"^\s*(\d+)\)\s*(.+?)\s*$")


def parse(text):
    got = {}
    for line in text.splitlines():
        m = NUM.match(line)
        if m and 1 <= int(m.group(1)) <= K and m.group(2).strip('"'): got[int(m.group(1))] = m.group(2).strip().strip('"')
    return got


def call(url, msgs, seed, timeout=600):
    import requests
    body = {"model": MODEL, "messages": msgs, "temperature": 0.9, "top_p": 0.95, "seed": seed, "max_tokens": 900}
    last = None
    for k in range(4):
        try:
            r = requests.post(url + "/chat/completions", json=body, timeout=timeout); r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or "", None
        except Exception as e:  # noqa: BLE001 - a failing item is recorded, the run goes on
            last = repr(e)[:200]; time.sleep(min(30, 2 ** k))
    return "", last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="number of briefs (x K replies)")
    ap.add_argument("--out"); ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--workers", type=int, default=256); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    bs = briefs(a.n)
    if a.dry:
        for b in bs: print(json.dumps(messages(b), ensure_ascii=False, indent=1)); print("-" * 80)
        return
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as _fh:
            for line in _fh:
                try: done.add(json.loads(line)["brief_id"])
                except Exception: pass  # noqa: BLE001, S110 - a failing item is skipped, the run goes on
    todo = [b for b in bs if b["brief_id"] not in done]
    print(f"{len(done)} briefs done, {len(todo)} to write, system sha1 {hashlib.sha1(SYSTEM.encode()).hexdigest()[:10]}", flush=True)
    lock = threading.Lock(); f = open(a.out, "a", encoding="utf-8"); t0 = time.time(); cnt = [0, 0]  # noqa: SIM115 - the handle is kept open or the call shares its statement

    def one(b):
        seed = int(hashlib.md5(b["brief_id"].encode()).hexdigest()[:8], 16)
        text, err = call(a.url, messages(b), seed)
        got = parse(text)
        recs = [dict(id=f"{b['brief_id']}:{k}", k=k, text=got[k], status="ok", **{x: b[x] for x in
                     ("brief_id", "pair", "domain", "register", "act", "script", "targets")}) for k in sorted(got)]
        if not recs: recs = [{"id": f"{b['brief_id']}:0", "brief_id": b["brief_id"], "pair": b["pair"], "status": "error" if err else "unparsed",
                                  "text": None, "raw": (text or err or "")[:1000]}]
        with lock:
            f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs)
            cnt[0] += 1; cnt[1] += sum(r["status"] == "ok" for r in recs)
            if cnt[0] % 500 == 0:
                f.flush(); el = time.time() - t0
                print(f"{time.strftime('%H:%M:%S')} briefs {cnt[0]}/{len(todo)} replies {cnt[1]} {cnt[0] / el * 60:.0f} briefs/min", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex: list(ex.map(one, todo))
    f.close(); print(f"done: {cnt[0]} briefs, {cnt[1]} replies in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
