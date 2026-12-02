"""Gemma-written agent replies for pair_ft's training set (README.md, "Phase 2").

    python -m frontend.experiments.short_sense_pair.gen requests --out DIR              # -> DIR/gen_requests.jsonl (the briefs)
    LLM_URL=http://host:port/v1 python -m frontend.experiments.short_sense_pair.gen run --out DIR [--limit N]
                                                                                       # -> DIR/gen_raw.jsonl (resumable)
    python -m frontend.experiments.short_sense_pair.gen build --out DIR                 # -> DIR/gemma.jsonl, gemma_stats.json

Gemma 4 31B writes short customer-service replies (hi-en / ta-en, Roman or native script) that use one meaning's full
English word once; ``build`` replaces that word by a short form of its family with ``data._contract`` (the label is the
word replaced). The briefs are made by code from the lists below; Claude wrote the code and the lists, never a reply.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shared.rng import rng_for

from . import data

MODEL = "google/gemma-4-31B-it"
N_PER_REQUEST = 5
REQUESTS = 30                   # per (meaning, pair, script): 25 x 4 x 30 x 5 = 15,000 replies
SAMPLING = dict(temperature=1.0, top_p=0.95, max_tokens=1200)

# meaning -> (the word Gemma writes, its uses in agent text, domains)
USES = {
    "doctor": ("Doctor", ["a title before a doctor's name (Doctor <surname>)", "the doctor a patient will see"],
               ["hospital", "health insurance", "pharmacy delivery", "diagnostic lab"]),
    "dear": ("Dear", ["the greeting at the start of the message (Dear <name>, or Dear Customer,)",
                      "a warm way to address the customer (Dear Sir, Dear Madam)"],
             ["bank", "telecom", "online shopping", "electricity board", "insurance", "food delivery"]),
    "debit": ("debit", ["an amount taken from the account, written beside the amount (Rs <amount> debit)",
                        "a debit entry on a statement or passbook line"],
              ["bank", "UPI payments app", "credit card", "loan"]),
    "drive": ("Drive", ["part of a road name in an address (<name> Drive, like Marine Drive)"],
              ["courier", "food delivery", "cab booking", "real estate", "bank branch", "online shopping"]),
    "saint": ("Saint", ["part of the name of a school, college, church, hospital or locality (Saint <name>'s ...)"],
              ["school admissions", "hospital", "courier", "bank branch", "online shopping"]),
    "street": ("Street", ["part of an address (<name> Street)"],
               ["courier", "food delivery", "cab booking", "real estate", "bank branch", "online shopping"]),
    "station": ("Station", ["the name of a railway or metro station (<name> Station)", "a police station (<name> Police Station)"],
                ["railway booking", "metro", "cab booking", "courier", "government office"]),
    "dated": ("dated", ["a letter, order, bill or invoice dated a given date (Bill No. <n> dated <dd.mm.yyyy>)"],
              ["government office", "bank", "loan", "insurance", "online shopping", "electricity board"]),
    "district": ("District", ["a district in an address or an office name (<name> District, District Collector)"],
                 ["government office", "bank", "insurance", "electricity board", "school admissions"]),
    "credit": ("credit", ["an amount added to the account, written beside the amount (Rs <amount> credit)",
                          "a credit entry on a statement or passbook line"],
               ["bank", "UPI payments app", "loan", "online shopping refund"]),
    "crore": ("crore", ["an amount in crores (<number> crore)"],
              ["bank", "loan", "real estate", "insurance", "government office", "mutual funds"]),
    "second": ("seconds", ["a short wait or duration in seconds (<number> seconds)"],
               ["telecom", "UPI payments app", "bank", "cab booking", "electricity board"]),
    "secretary": ("Secretary", ["an office title (the Secretary of a housing society, a ministry, a school committee)"],
                  ["government office", "housing society", "school admissions", "electricity board"]),
    "section": ("Section", ["a section of a law, rule, form or policy document (Section <number>)"],
                ["government office", "income tax", "insurance", "loan", "school admissions"]),
    "sector": ("Sector", ["part of an address in a planned city (Sector <number>, <city>)"],
               ["courier", "food delivery", "real estate", "cab booking", "government office"]),
    "pandit": ("Pandit", ["a title before a priest's, teacher's or musician's name (Pandit <name> ji)"],
               ["puja booking", "music classes", "courier", "event booking", "online shopping"]),
    "patient": ("patient", ["the patient in a hospital, clinic or lab message (patient <name>, the patient's report)"],
                ["hospital", "health insurance", "pharmacy delivery", "diagnostic lab"]),
    "point": ("point", ["a numbered point of a notice, agreement, policy or terms (point <number>)"],
              ["insurance", "loan", "government office", "telecom", "bank"]),
    "colonel": ("Colonel", ["the army rank before a name (Colonel <name>, retired)"],
                ["government office", "pension", "hospital", "courier", "bank"]),
    "colony": ("Colony", ["part of an address (<name> Colony)"],
               ["courier", "food delivery", "cab booking", "real estate", "electricity board"]),
    "column": ("column", ["a column of a form, table or statement (column <number>)"],
               ["bank", "government office", "insurance", "income tax", "school admissions"]),
    "senior": ("Senior", ["Senior Citizen (a customer category)", "a job title (Senior Manager, Senior Doctor)"],
               ["bank", "railway booking", "insurance", "hospital", "government office"]),
    "serial": ("serial", ["a serial number (serial number <n>) of a product, meter, form or list item"],
               ["online shopping", "telecom", "electricity board", "insurance", "government office"]),
    "minimum": ("minimum", ["a minimum amount or balance (minimum balance, minimum due, minimum order)"],
                ["bank", "loan", "credit card", "telecom", "online shopping"]),
    "minutes": ("minutes", ["a wait or duration in minutes (<number> minutes)"],
                ["cab booking", "food delivery", "hospital", "telecom", "courier"]),
}
LANG = {
    ("hi-en", "roman"): "Hinglish: Hindi mixed with English the way people in India text, written entirely in Roman (English) letters.",
    ("hi-en", "native"): "Hindi mixed with English: the Hindi words in Devanagari script, the English words in English letters.",
    ("ta-en", "roman"): "Tanglish: Tamil mixed with English the way people in Tamil Nadu text, written entirely in Roman (English) letters.",
    ("ta-en", "native"): "Tamil mixed with English: the Tamil words in Tamil script, the English words in English letters.",
}
LENGTHS = ["one sentence", "two or three sentences"]
TONES = ["polite and formal", "friendly and simple", "short like an SMS alert (it may be written in capital letters)"]
# names and places drawn per request by code (the smoke's replies all used Sharma / Verma / Gupta)
FIRST = {"hi-en": "Aarav Ananya Rohit Sneha Vikram Pooja Arjun Kavita Rahul Neha Sanjay Ritu Amit Priya Manish Sunita Karan Divya "
                  "Harish Meena Imran Farah Gurpreet Simran Deepak Anjali Naveen Rekha Tarun Shalini Yusuf Nisha Vivek Jyoti".split(),
         "ta-en": "Karthik Priya Senthil Lakshmi Arun Divya Murugan Kavitha Vignesh Revathi Suresh Meenakshi Bala Anitha Ganesh "
                  "Deepa Prakash Saranya Ramesh Janani Ashok Nithya Dinesh Gayathri Rajesh Keerthana Mohan Sowmya Hari Malini".split()}
LAST = {"hi-en": "Sharma Verma Gupta Singh Yadav Mishra Agarwal Joshi Chauhan Thakur Saxena Pandey Malhotra Kapoor Khan Qureshi "
                 "Bhatia Srivastava Tiwari Dubey Rathore Bansal Mehta Sethi Grewal Ansari Rawat Negi".split(),
        "ta-en": "Iyer Iyengar Pillai Nadar Mudaliar Chettiar Gounder Raman Krishnan Subramanian Natarajan Rajendran Selvam "
                 "Venkatesan Ramasamy Shanmugam Sundaram Kannan Arumugam Balasubramanian Thangaraj".split()}
PLACES = {"hi-en": "Lucknow Jaipur Patna Indore Bhopal Kanpur Agra Varanasi Noida Gurugram Dehradun Ranchi Raipur Ludhiana "
                   "Chandigarh Meerut Nagpur Pune Ahmedabad Surat Prayagraj Gwalior Jodhpur Udaipur Ajmer Delhi Mumbai".split(),
          "ta-en": "Chennai Madurai Coimbatore Trichy Salem Tirunelveli Erode Vellore Thanjavur Tiruppur Karur Nagercoil "
                   "Kanchipuram Kumbakonam Dindigul Hosur Pondicherry Ooty Tuticorin Sivakasi Namakkal Cuddalore".split()}
PROMPT = """You write the text that the voice agent of an Indian {domain} company sends to a customer. Write {n} different replies.

Language: {lang}
Length: each reply is {length}.
Tone: {tone}.
Each reply must contain the English word "{word}" exactly once, written in full in English letters (never shortened), used as: {use}.
Do not use these words anywhere in a reply: {avoid}.
Make the replies different from each other: different numbers, dates, amounts and situations. Where a reply needs a
person's name use one of these (a different one per reply): {names}. Where it needs a place use one of: {places}.
Answer with JSON only: {{"replies": [...]}}"""
SCHEMA = {"type": "object", "properties": {"replies": {"type": "array", "items": {"type": "string"}, "minItems": N_PER_REQUEST,
                                                       "maxItems": N_PER_REQUEST}}, "required": ["replies"]}


def requests(first: int = 0, count: int = REQUESTS) -> list[dict]:
    """the briefs for request numbers ``first`` .. ``first + count - 1`` of every (meaning, pair, script); phase 4b's transfer
    set is numbers 30-59 (README phase 4b): new briefs and seeds, the same prompt"""
    key_of = {s: k for k, senses in data.families().items() for s in senses}
    fam_words = collections.defaultdict(list)
    for sense, (word, _, _) in USES.items():
        fam_words[key_of[sense]].append(word)
    out = []
    for sense, (word, uses, domains) in USES.items():
        key = key_of[sense]
        avoid = [w for w in fam_words[key] if w != word] + data.SHAPES[key][:2]
        for pair, script in LANG:
            for k in range(first, first + count):
                rng = rng_for("short_sense_pair", "gen", sense, pair, script, str(k))
                rid = f"{sense}.{pair}.{script}.{k:02d}"
                brief = dict(domain=domains[k % len(domains)], use=uses[(k // len(domains)) % len(uses)],
                             length=rng.choice(LENGTHS), tone=rng.choice(TONES),
                             names=", ".join(f"{a} {b}" for a, b in zip(rng.sample(FIRST[pair], N_PER_REQUEST),
                                                                         rng.sample(LAST[pair], N_PER_REQUEST))),
                             places=", ".join(rng.sample(PLACES[pair], N_PER_REQUEST)))
                prompt = PROMPT.format(n=N_PER_REQUEST, lang=LANG[(pair, script)], word=word, avoid=", ".join(f'"{w}"' for w in avoid), **brief)
                seed = int(hashlib.sha256(rid.encode()).hexdigest(), 16) % 2**31
                out.append(dict(id=rid, sense=sense, key=key, word=word, pair=pair, script=script, seed=seed, prompt=prompt, **brief))
    return out


def _body(req: dict) -> dict:
    return dict(model=MODEL, messages=[{"role": "user", "content": req["prompt"]}], seed=req["seed"], **SAMPLING,
                chat_template_kwargs={"enable_thinking": False},
                response_format={"type": "json_schema", "json_schema": {"name": "replies", "schema": SCHEMA, "strict": True}})


def run(out: Path, limit: int | None, workers: int, reverse: bool = False):
    from shared.llm import post_chat
    url = os.environ["LLM_URL"]
    reqs = [json.loads(l) for l in (out / "gen_requests.jsonl").open(encoding="utf-8")][:limit]
    raw = out / "gen_raw.jsonl"
    done = {json.loads(l)["id"] for l in raw.open(encoding="utf-8")} if raw.exists() else set()
    todo = [r for r in reqs if r["id"] not in done][:: -1 if reverse else 1]   # --reverse: a second job from the end
    print(f"{len(todo)} requests to send ({len(done)} done)", flush=True)
    t0 = time.time()

    def one(req):
        try:
            msg, secs = post_chat(url, _body(req), timeout=600)
            return dict(id=req["id"], replies=json.loads(msg["content"])["replies"], seconds=round(secs, 2))
        except Exception as e:                          # kept as a row so a rerun retries it (error rows are not "done")
            return dict(id=req["id"], error=repr(e)[:300])

    n_ok = n_err = 0
    with ThreadPoolExecutor(workers) as ex, raw.open("a", encoding="utf-8") as fh, \
            (out / "gen_errors.jsonl").open("a", encoding="utf-8") as fe:
        for k, res in enumerate(ex.map(one, todo), 1):
            if "error" in res:
                n_err += 1
                fe.write(json.dumps(res, ensure_ascii=False) + "\n"); fe.flush()
            else:
                n_ok += 1
                fh.write(json.dumps(res, ensure_ascii=False, sort_keys=True) + "\n"); fh.flush()
            if k % 100 == 0:
                print(f"{k}/{len(todo)} ok {n_ok} err {n_err} {time.time() - t0:.0f}s", flush=True)
    done = {json.loads(l)["id"] for l in raw.open(encoding="utf-8")}
    meta = dict(model=MODEL, snapshot=os.environ.get("GEMMA_SNAP", ""), sampling=SAMPLING, n_per_request=N_PER_REQUEST,
                requests=len(reqs), answered=len(done), ok_this_run=n_ok, errors_this_run=n_err,
                seconds_this_run=round(time.time() - t0, 1), prompt=PROMPT, schema=SCHEMA, thinking=False,
                decoding="json_schema (vLLM structured output)", seed="per request: sha256(request id) mod 2**31")
    (out / "gen_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", " ".join(str(text).split()).lower()).split())


def build(out: Path, seen_raw: list[str] = ()):
    """``seen_raw``: earlier runs' gen_raw.jsonl; a reply whose text one of them holds is dropped (phase 4b's transfer set)"""
    reqs = {r["id"]: r for r in (json.loads(l) for l in (out / "gen_requests.jsonl").open(encoding="utf-8"))}
    lex = data._lexicon()
    held = data._held_text()
    earlier = {_norm(t) for p in seen_raw for line in Path(p).open(encoding="utf-8") for t in json.loads(line)["replies"]}
    seen: set[str] = set()
    drop = collections.Counter()
    rows = []
    for line in (out / "gen_raw.jsonl").open(encoding="utf-8"):
        res = json.loads(line)
        req = reqs[res["id"]]
        for j, text in enumerate(res["replies"]):
            text = " ".join(str(text).split())
            words = text.split()
            hits, others = [], 0
            for i, w in enumerate(words):
                core = data._EDGE.match(w).group(2)
                hit = lex.get(core.lower()) if core.isascii() else lex.get(core)
                if hit and hit[1] == req["sense"]:
                    hits.append(i)
                elif hit and hit[0] == req["key"]:
                    others += 1
            if len(hits) != 1:
                drop[f"the meaning's word {min(len(hits), 2)}{'+' if len(hits) >= 2 else ''} times"] += 1
                continue
            if others:
                drop["another meaning of the family written"] += 1
                continue
            shapes = {s.lower().rstrip(".") for s in data.SHAPES[req["key"]] + data.PLURAL_SHAPES.get(req["key"], [])}
            if any(data._EDGE.match(w).group(2).lower().rstrip(".") in shapes for w in words):
                drop["a short form of the family already written"] += 1
                continue
            norm = _norm(text)
            if norm in earlier:
                drop["text of an earlier run"] += 1
                continue
            if norm in seen:
                drop["duplicate text"] += 1
                continue
            seen.add(norm)
            if data._ngrams(text) & held:
                drop["shares 8 words with an eval set"] += 1
                continue
            rid = f"gen:{res['id']}:{j}"
            split = "val" if int(hashlib.sha256(rid.encode()).hexdigest(), 16) % 100 < data.VAL_SHARE else "train"
            x = dict(row=rid, source="gemma4_31b_gen", licence="generated: Gemma 4 31B (open weights)", script=req["script"],
                     split=split, words=words, i=hits[0], key=req["key"], sense=req["sense"])
            r = data._contract(x)
            r["pair"], r["domain"] = req["pair"], req["domain"]
            rows.append(r)
    with (out / "gemma.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    stats = dict(n=len(rows), drop=dict(drop), seen_raw=list(seen_raw),
                 per_sense={s: dict(collections.Counter(r["split"] for r in rows if r["sense"] == s)) for s in USES},
                 per_pair_script=dict(collections.Counter(f"{r['pair']}/{r['script']}" for r in rows)))
    (out / "gemma_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("requests", "run", "build"))
    ap.add_argument("--out", default=str(data.OUT))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--reverse", action="store_true", help="send the requests last first (a second job, its own --out)")
    ap.add_argument("--first", type=int, default=0, help="requests: the first request number")
    ap.add_argument("--count", type=int, default=REQUESTS, help="requests: request numbers per (meaning, pair, script)")
    ap.add_argument("--seen", nargs="*", default=[], help="build: earlier gen_raw.jsonl files; their texts are dropped")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.step == "requests":
        rs = requests(a.first, a.count)
        with (out / "gen_requests.jsonl").open("w", encoding="utf-8") as fh:
            for r in rs:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        print(len(rs), "requests")
    elif a.step == "run":
        run(out, a.limit, a.workers, a.reverse)
    else:
        build(out, a.seen)


if __name__ == "__main__":
    main()
