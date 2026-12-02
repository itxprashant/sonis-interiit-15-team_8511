"""NAME pass (prompt n2, 30 Nov): which tokens of a reply are proper nouns. Convention #9 of
`docs/plans/endterm_tagger_renderer_fixes.md`: NAME = any proper noun (a person of any nationality, a place, an organisation, a
brand or product name, a work), not only a person (v7a's B5).

One short answer per row (`NAMES: 3, 5-6` or `NAMES: none`), so both open models can read every training row cheaply. The
answers are merged with the stored labels by `name_merge.py` (a span becomes NAME only where Gemma and Qwen agree).

    python dataset_generation/data/final_v7/name_pass.py --rows ROWS.jsonl --out OUT.jsonl --url URL --model NAME [--shard i/n]
    python dataset_generation/data/final_v7/name_pass.py --rows ROWS.jsonl --out - --dry      # print the prompt for row 1

Stdlib only (runs on the cluster with the label client's python). Output rows: {id, names: [[i, j], ...] 0-based half-open | null,
status ok | short | error, raw, name_model, name_prompt}.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label import body, post

VERSION = "n2"

SYSTEM = """# Role
You mark the proper nouns in a short customer-service reply written in Hindi-English or Tamil-English (Roman or native script, often
mixed). A speech system reads proper nouns as names, so it must know exactly which tokens they are.

# What is a proper noun here
Mark every token that is part of the NAME of one specific person, place, organisation, brand, product or work:
- people of any nationality and in any script, also a first name alone or a surname alone: Rahul, Priya Sharma, राहुल, கார்த்திக், Mohammed Irfan, Kenji Tanaka, Olga, Mr. Smith (only Smith)
- places: cities, towns, areas, states, countries, rivers, mountains, streets, buildings, airports, stations: Mumbai, Andheri West, Tamil Nadu, சென்னை, दिल्ली, Ganga, Marine Drive, Terminal 2 (only Terminal)
- organisations: companies, banks, hospitals, schools, universities, government bodies, teams: Infosys, State Bank of India, Apollo Hospital, AIIMS, ISRO, Indian Railways, Chennai Super Kings
- brands, apps, websites and product names: Swiggy, Zomato, Paytm, Google Pay, WhatsApp, Amazon, Nike, Maruti, Dolo, Crocin, iPhone, Galaxy, Redmi Note
- works: films, books, songs, shows: Sholay, Jailer, Ramayana

# What is NOT a proper noun here
- titles and honorifics around a name: Dr, Mr, Shri, Smt, ji, sir, madam, anna, akka, bhai (Dr. Mehta: only Mehta)
- numbers and model codes inside a product name: iPhone 15 (only iPhone), Galaxy S24 (only Galaxy), Dolo 650 (only Dolo), Boeing 737 (only Boeing)
- short forms spoken letter by letter: SBI, HDFC, ICICI, IRCTC, UPI, ATM, OTP, PNR, KYC, EMI (not names here; an acronym said as a word, like AIIMS, ISRO, NASA, is a name)
- common words, also when they can be names: abhi (now), khushi (joy), asha / आशा (hope), zara (a bit), aaj, kal, apple (fruit), shell, bank, hospital, app, phone, train
- days, months, festivals, languages, religions, nationalities and generic groups: Monday, January, Diwali, Pongal, Hindi, Tamil, English, Indian, Hindu
- Bhojpuri and dialect words: रउआ, रउरा, आजु, काल्हु, हमनी, ओकर
- email addresses, @handles, #hashtags and web addresses (they are read as codes): rahul.k@okaxis, @swiggycares, #SuperSale
- generic medicine and chemical names (common words): paracetamol, amoxicillin, metformin; a medicine BRAND is a name: Dolo, Crocin, Pantop

# Rules
- A name of several tokens is one span, including small linking words inside it: State Bank of India (4 tokens), Andheri West (2 tokens).
- A case ending, possessive or particle glued to a name stays with that token: Chennai-ல, Rahul's, Kamal-க்கு, Priya-ji are marked.
- Two different names side by side are two spans.
- When unsure whether a word is used as a name or as a common word, read the sentence: "Asha ji ka order" (a person) vs "koi asha nahi" (hope).

# Answer
One line: `NAMES:` then the token numbers of each name, a span written first-last: `NAMES: 3, 7-9`. If there is no proper noun: `NAMES: none`. Nothing else."""

EXAMPLES = [
    (["Rahul", "ji,", "aapka", "Swiggy", "order", "Andheri", "West", "se", "dispatch", "ho", "gaya", "hai."], "hi-en", "NAMES: 1, 4, 6-7"),
    (["Dr.", "Mehta", "ne", "Dolo", "650", "aur", "abhi", "rest", "karne", "ko", "bola", "hai."], "hi-en", "NAMES: 2, 4"),
    (["உங்க", "SBI", "account-ல", "₹500", "credit", "ஆகியிருக்கு,", "Chennai-ல", "இருக்கும்", "Apollo", "Hospital-க்கு", "பணம்", "போகும்."],
     "ta-en", "NAMES: 7, 9-10"),
    (["Your", "booking", "for", "Monday", "is", "confirmed,", "please", "carry", "your", "Aadhaar."], "hi-en", "NAMES: 10"),
    (["koi", "asha", "nahi", "hai,", "payment", "fail", "ho", "gaya."], "hi-en", "NAMES: none"),
]

PROMPT_SHA = hashlib.sha1((SYSTEM + json.dumps(EXAMPLES, ensure_ascii=False)).encode()).hexdigest()[:10]


def user_text(tokens, pair):
    lines = "\n".join(f"{i} {t}" for i, t in enumerate(tokens, 1))
    return f"pair: {pair}\nreply ({len(tokens)} tokens):\n{lines}"


def build_messages(tokens, pair):
    msgs = [{"role": "system", "content": SYSTEM}]
    for toks, p, ans in EXAMPLES:
        msgs += [{"role": "user", "content": user_text(toks, p)}, {"role": "assistant", "content": ans}]
    msgs.append({"role": "user", "content": user_text(tokens, pair)})
    return msgs


ANSWER = re.compile(r"NAMES\s*:\s*(.*)", re.IGNORECASE)


def parse(text, n):
    """-> (spans [[i, j]] 0-based half-open, sorted, merged where they overlap) or None when unreadable"""
    m = None
    for line in text.splitlines():
        m = ANSWER.search(line) or m
        if m: break
    if not m: return None
    body_ = m.group(1).strip().strip("`*. ")
    if not body_ or body_.lower().startswith("none"): return []
    spans = []
    for part in re.split(r"[,;\s]+", body_):
        part = part.strip()
        if not part: continue
        r = re.fullmatch(r"(\d+)(?:\s*[-–]\s*(\d+))?", part)
        if not r: return None
        a, b = int(r.group(1)), int(r.group(2) or r.group(1))
        if not 1 <= a <= b <= n: return None
        spans.append([a - 1, b])
    spans.sort()
    out = []
    for s in spans:
        if out and s[0] <= out[-1][1] and s[0] < out[-1][1]: out[-1][1] = max(out[-1][1], s[1])     # overlap: merge
        else: out.append(s)
    return out


def name_row(row, url, model):
    n = len(row["tokens"])
    msgs = build_messages(row["tokens"], row["pair"])
    raw, spans = "", None
    for temp, seed in ((0.0, 4), (0.3, 5)):
        raw = post(url, body(model, msgs, 12 + 6 * min(n, 40), temp, seed))
        spans = parse(raw, n)
        if spans is not None: break
    return {"id": row["id"], "names": spans, "status": "ok" if spans is not None else "short", "raw": raw[:400],
                "name_model": model, "name_prompt": PROMPT_SHA}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1"); ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    done = set()
    if a.out != "-" and os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as _fh1:
            for line in _fh1:
                try: done.add(json.loads(line)["id"])
                except Exception: pass  # noqa: BLE001, S110 - a failing item is skipped, the run goes on
    rows = []
    with open(a.rows, encoding="utf-8") as _fh:
        for k, line in enumerate(_fh):
            if k % sn != si: continue
            r = json.loads(line)
            if not r.get("tokens") or r["id"] in done: continue
            if "claude" in str(r["id"]) or "claude" in str(r.get("source", "")): continue        # PS §9
            rows.append(r)
    if a.limit: rows = rows[:a.limit]
    if a.dry:
        for m in build_messages(rows[0]["tokens"], rows[0]["pair"]): print(f"--- {m['role']}\n{m['content']}")
        return
    print(f"name pass {VERSION} {PROMPT_SHA} {a.model}: {len(rows)} rows to do, {len(done)} done, shard {a.shard}", flush=True)
    lock, t0, cnt = threading.Lock(), time.time(), {}
    with open(a.out, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        def safe(r):
            try: return name_row(r, a.url, a.model)
            except Exception as e: return {"id": r["id"], "names": None, "status": "error", "error": repr(e)[:300], "name_model": a.model,  # noqa: BLE001 - a failing item is recorded, the run goes on
                                               "name_prompt": PROMPT_SHA}
        for k, fut in enumerate(cf.as_completed([ex.submit(safe, r) for r in rows]), 1):
            res = fut.result()
            with lock:
                f.write(json.dumps(res, ensure_ascii=False, sort_keys=True) + "\n")
                cnt[res["status"]] = cnt.get(res["status"], 0) + 1
                if k % 200 == 0: f.flush()
                if k % 5000 == 0: print(f"{k}/{len(rows)} {cnt} {k / (time.time() - t0):.1f} rows/s", flush=True)
    print(f"done {cnt} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
