"""Build the Part 3 tagging pool from datasets_green: load -> fix -> filter -> dedupe -> select -> split.

  python dataset_generation/data/gemma_labels/clean.py [--root DATASETS_GREEN] [--out dataset_generation/data/gemma_labels/out/clean] [--limit N] [--scale 1.0] [--sources a,b]

Writes <out>/rows.jsonl ({id, source, pair, group, split, has_num, text}), stats.md and samples.md.
Missing sources are skipped with a warning (stats.md lists them). --limit caps rows read per source (smoke test).
"""
import argparse
import collections
import csv
import glob
import hashlib
import html
import io
import json
import os
import random
import re
import tarfile
import time
import unicodedata
import zipfile

ROOT = os.environ.get("DATASETS_GREEN", "")          # folder of the green-licence text datasets (cluster copy)
INPUTS = os.environ.get("P3_INPUTS", "")             # our extra inputs: sangraha_ta.jsonl, claude_synth.jsonl, PHINC.csv, hinglish_top/, cmu_dog/
# rows to keep per source (selection quota) and pair; None = held out entirely as a test set
QUOTA = {
    "cucom_agent": ("hi-en", 75000), "cucom_user": ("hi-en", 61000), "comi": ("hi-en", 45000),
    "bank_sms": ("hi-en", 12000), "naamapadam_hi": ("hi-en", 12000), "massive_hi": ("hi-en", 5000),
    "tanglish": ("ta-en", 110000), "sangraha_ta": ("ta-en", 40000), "naamapadam_ta": ("ta-en", 6000),
    "massive_ta": ("ta-en", 3000), "phinc": ("hi-en", 14000),     # real Hinglish tweets, Latin script, very noisy
    "hinglish_top": ("hi-en", 11000), "cmu_dog": ("hi-en", 10000),   # assistant commands (times, dates) / casual movie chat
    "claude_synth_hi": ("hi-en", None), "claude_synth_ta": ("ta-en", None),   # templated, number-heavy; all rows, train only
    "setu": ("hi-en", None), "civicdex": ("ta-en", None), "comi_lid_test": ("hi-en", None),
}
TRAIN_ONLY = {"claude_synth_hi", "claude_synth_ta"}      # shared templates: never in dev/test
TEST_SET = {"setu": "test_b", "civicdex": "test_b", "comi_lid_test": "test_c"}
ENGLISH_OK = {"bank_sms", "cucom_agent"}   # English by design (SMS) or English sentences of a code-mixed agent reply
ENGLISH_CAP = {"cucom_agent": 10000}   # all-English rows allowed per source (real agents switch to English sometimes)
PREFER_LATIN = {"comi"}       # test hi-en is Latin script
MIN_WORDS = {"tanglish": 6, "sangraha_ta": 6}
NUM_SHARE = 0.6            # up to this share of a source's quota is filled with rows that contain a number first
DEV, TEST_IN = 0.02, 0.02

DEVA, TAML, LATN = re.compile(r"[ऀ-ॿ]"), re.compile(r"[஀-௿]"), re.compile(r"[A-Za-z]")
NUM = re.compile(r"\d")
URL = re.compile(r"https?://\S+|www\.\S+|\S+\.(com|in|org|net)\b\S*", re.IGNORECASE)
MENTION = re.compile(r"(^|\s)@[\w.]+")
HI_WORDS = {"hai", "hain", "nahi", "nhi", "kya", "aap", "aapka", "aapke", "aapki", "mera", "meri", "mere", "hum", "ka", "ki", "ke", "ko", "se", "mein", "pe", "kar", "karo", "karna", "raha", "rahi", "rahe", "tha", "thi", "hoga", "ji", "bhi", "toh", "abhi", "yeh", "ye", "woh", "wo", "kaise", "kyun", "kab", "kal", "aaj", "jaldi", "bas", "thoda", "accha", "acha", "theek", "thik", "paisa", "paise", "batao", "bata", "dijiye", "kijiye", "chahiye", "yaar", "bhai"}
TA_WORDS = {"illa", "illai", "iruku", "irukku", "enna", "epdi", "eppadi", "pannunga", "panna", "pannu", "nalla", "romba", "naan", "nee", "neenga", "avan", "avanga", "inga", "anga", "ippo", "apo", "appo", "vanthu", "vandhu", "varum", "poi", "ponga", "sollunga", "sollu", "enaku", "enakku", "unga", "ungaluku", "ku", "dhan", "thaan", "anna", "akka", "semma", "vera", "kooda", "kuda", "mattum", "athu", "idhu", "ithu", "adhu", "oru", "rendu"}


def nfc(s): return unicodedata.normalize("NFC", s or "").replace("\u200b", "").strip()


def fix_mojibake(s):
    if re.search("Ã|â€|Å|Ã°", s):
        try: s = s.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError): return None
    return s


def words(s): return s.split()


TAIL = re.compile(r"\s+[-|–]\s+[^-|–]{0,60}(News|Network|Times|Express|Live|Today|TV|Hindi|Tamil)[^-|–]{0,40}$|^RT\s+", re.IGNORECASE)


def gloss_only(s):
    """native-script row whose English appears only inside brackets: नासा (NASA), பிப்ரவா ( Piprahwa )"""
    lat = re.findall(r"[A-Za-z]{2,}", s)
    return bool(lat) and not re.search(r"[A-Za-z]{2,}", re.sub(r"\([^)]*\)", " ", s))


def has_lang(s, pair):
    """the row really contains the native language (script or common romanised words)"""
    low = {w.strip(".,!?;:'\"()").lower() for w in s.split()}
    if pair == "hi-en": return bool(DEVA.search(s)) or len(low & HI_WORDS) >= 1
    return bool(TAML.search(s)) or len(low & TA_WORDS) >= 1


def junk(s):
    if len(set(s.replace(" ", ""))) < 4: return True
    if re.search(r"lt\w*gt|&lt;|\s#\s", s): return True               # SMS-corpus placeholders
    letters = sum(c.isalpha() for c in s)
    return letters < 0.4 * len(s.replace(" ", ""))


def chunks(text, n=40):
    """split into sentences and pack them into pieces of at most n words"""
    out, cur = [], []
    for sent in re.split(r"(?<=[.!?।])\s+|\n+", text.strip()):
        w = sent.split()
        if not w: continue
        if cur and len(cur) + len(w) > n: out.append(" ".join(cur)); cur = []
        cur += w
        while len(cur) > n: out.append(" ".join(cur[:n])); cur = cur[n:]
    if cur: out.append(" ".join(cur))
    return out


PLACEHOLDER = re.compile(r"\b(1234567890|9876543210|0123456789|123456789\d*|987654321\d*|4567890123456789|12345678|123456|1111\s?2222\s?3333\s?4444)\b")


def randomise_placeholders(s, rng):
    """CuCom's LLM reuses dummy numbers; give every one a random value of the same shape"""
    def sub(m):
        d = [str(rng.randint(0, 9)) for _ in m.group()]
        if len(d) == 10: d[0] = str(rng.randint(6, 9))              # looks like an Indian mobile
        elif d: d[0] = str(rng.randint(1, 9))
        return "".join(x if c.isdigit() else c for x, c in zip(d, m.group()))
    return PLACEHOLDER.sub(sub, s)


def detok(ws):
    s = " ".join(ws)
    s = re.sub(r"\s+([,.;:!?)\]।])", r"\1", s); s = re.sub(r"([(\[])\s+", r"\1", s)
    return re.sub(r"\s+([-/])\s+", r"\1", s) if re.search(r"\d\s+[-/]\s+\d", s) else s


# ------------------------------------------------------------------------------------------------ loaders
# each yields (text, group) ; group = what must stay on one side of the split

def load_cucom(root, limit):
    z = zipfile.ZipFile(f"{root}/cucom/banking/banking_v_0_1.jsonl.zip"); name = z.namelist()[0]
    rng = random.Random(1); agent, user = [], []
    for k, line in enumerate(io.TextIOWrapper(z.open(name), encoding="utf-8")):
        if limit and k >= limit: break
        try: c = json.loads(line)
        except json.JSONDecodeError: continue
        g = f"cucom:{c.get('id', k)}"
        mixed = any(has_lang(t.get("content", ""), "hi-en") for t in c.get("turns", []))   # conversation uses Hindi somewhere
        for t in c.get("turns", []):
            txt = randomise_placeholders(nfc(t.get("content", "")), rng)
            if t.get("role") == "assistant":
                if mixed: agent += [(x, g) for x in chunks(txt)]
            else: user += [(x, g) for x in chunks(txt)]
    return {"cucom_agent": agent, "cucom_user": user}


def load_comi(root, limit):
    pooled, lid_test = {}, []
    for f in sorted(glob.glob(f"{root}/COMI-LINGUA/*.csv")):
        part = os.path.basename(f)[:-4]
        csv.field_size_limit(10 ** 9)
        with open(f, encoding="utf-8", errors="replace") as fh:
            for k, r in enumerate(csv.reader(fh)):
                if k == 0 or not r: continue
                if limit and k > limit: break
                s = fix_mojibake(nfc(r[0]))
                if not s: continue
                if part == "LID_test":
                    lid_test.append((s, f"comi:{hashlib.md5(s.encode()).hexdigest()[:12]}", r))
                else: pooled.setdefault(s, f"comi:{hashlib.md5(s.encode()).hexdigest()[:12]}")
    test_texts = {t for t, _, _ in lid_test}
    return {"comi": [(s, g) for s, g in pooled.items() if s not in test_texts],
            "comi_lid_test": [(s, g) for s, g, _ in lid_test]}


def load_setu(root, limit):
    out = []
    with open(f"{root}/setu-hinglish-support-6000/data/setu_6000.jsonl", encoding="utf-8") as _fh5:
        for k, line in enumerate(_fh5):
            if limit and k >= limit: break
            r = json.loads(line); s = nfc(r["text"])
            out.append((s, "setu:" + re.sub(r"\d", "0", s.lower())[:40]))
    return {"setu": out}


def load_tanglish(root, limit):
    out = []
    with open(f"{root}/Tanglish-Corpus-185k/tanglish_corpus.jsonl", encoding="utf-8") as _fh4:
        for k, line in enumerate(_fh4):
            if limit and k >= limit: break
            r = json.loads(line); s = nfc(MENTION.sub(" ", r["text"])).strip()
            src = r.get("source", "")
            out.append((s, f"tanglish:{src}" if src.startswith("youtube/") else f"tanglish:{k}"))
    return {"tanglish": out}


def load_massive(root, limit):
    out = {"massive_hi": [], "massive_ta": []}
    with tarfile.open(f"{root}/massive/amazon-massive-dataset-1.1.tar.gz") as tf:
        for loc, key in (("hi-IN", "massive_hi"), ("ta-IN", "massive_ta")):
            for k, line in enumerate(tf.extractfile(f"1.1/data/{loc}.jsonl").read().decode().splitlines()):
                if limit and k >= limit: break
                r = json.loads(line)
                if r.get("partition") == "train": out[key].append((nfc(r["utt"]), f"massive:{r['id']}"))
    return out


def load_naamapadam(root, limit):
    out = {}
    for lang in ("hi", "ta"):
        rows = []
        with zipfile.ZipFile(f"{root}/naamapadam/data/{lang}_IndicNER_v1.0.zip") as z:
            for k, line in enumerate(io.TextIOWrapper(z.open(f"{lang}_train.json"), encoding="utf-8")):
                if limit and k >= limit: break
                if len(rows) >= 400000: break                        # plenty; keeps memory small
                ws = json.loads(line).get("words") or []
                s = nfc(detok(ws))
                if NUM.search(s) or LATN.search(s): rows.append((s, f"naam{lang}:{k}"))
        out[f"naamapadam_{lang}"] = rows
    return out


def load_civicdex(root, limit):
    out = []
    with open(f"{root}/civicdex/civicdex_main.csv", encoding="utf-8") as fh:
        for k, r in enumerate(csv.DictReader(fh)):
            if limit and k >= limit: break
            out.append((nfc(r["raw_text"]), f"civic:{r['request_id']}"))
    return {"civicdex": out}


def load_bank_sms(root, limit):
    f = f"{root}/bank_sms/TransactionalAndNotTransactional.csv"
    if not os.path.exists(f): raise FileNotFoundError(f)
    out, per_tpl = [], collections.Counter()
    with open(f, encoding="utf-8", errors="replace") as fh:
        for k, r in enumerate(csv.reader(fh)):
            if k == 0 or not r: continue
            if limit and k > limit: break
            s = nfc(r[0])
            if not re.search(r"INR|₹|\bRs\b|\bRs\.", s, re.IGNORECASE): continue
            if not (10 <= len(s.split()) <= 40) or re.search(r"\b(on|by|before)\s+\d{3,5}\b(?![/:-])", s, re.IGNORECASE): continue
            tpl = re.sub(r"[\d]+([.,:/-][\d]+)*", "#", s.lower())[:60]
            per_tpl[tpl] += 1
            if per_tpl[tpl] <= 2: out.append((s, f"sms:{hashlib.md5(tpl.encode()).hexdigest()[:12]}"))
    return {"bank_sms": out}


SANGRAHA = os.path.join(INPUTS, "sangraha_ta.jsonl")   # made by sangraha_filter.py


def load_sangraha(root, limit):
    """pre-filtered Tamil-script + inline-English sentences (the raw shards are filtered on the laptop)"""
    f = os.environ.get("SANGRAHA", SANGRAHA)
    if not os.path.exists(f): raise FileNotFoundError(f)
    out = []
    with open(f, encoding="utf-8") as _fh3:
        for k, line in enumerate(_fh3):
            if limit and k >= limit: break
            r = json.loads(line); out.append((nfc(r["text"]), f"sangraha:{r['doc_id']}"))
    return {"sangraha_ta": out}


SYNTH = os.path.join(INPUTS, "claude_synth.jsonl")   # 29.5k replies from the 1,960 Claude templates


def load_claude_synth(root, limit):
    f = os.environ.get("SYNTH", SYNTH)
    if not os.path.exists(f): raise FileNotFoundError(f)
    out = {"claude_synth_hi": [], "claude_synth_ta": []}
    with open(f, encoding="utf-8") as _fh2:
        for k, line in enumerate(_fh2):
            if limit and k >= limit: break
            r = json.loads(line); out["claude_synth_hi" if r["pair"] == "hi-en" else "claude_synth_ta"].append((nfc(r["text"]), r["group"]))
    return out


PHINC = os.path.join(INPUTS, "PHINC.csv")   # LingoIITGN/PHINC (CC-BY-4.0), 13.7k tweets
MOJI = re.compile(r"(?:[ÃÂâÅÆËÐÑð][\x80-\xbf\u0152-\u2122\u02c6\u02dc\u0160\u0161\u0178\u017d\u017e\u0192\u2013-\u203a]+)+")


def tweet(s):
    """PHINC tweet -> plain text: html entities, broken emoji encoding, RT prefix, @handles, links, '#', line breaks"""
    s = html.unescape(s)
    if MOJI.search(s):
        try: s = s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError): s = MOJI.sub(" ", s)
    s = re.sub(r"^\s*RT\s+@[\w.]+\s*:?", " ", s); s = re.sub(r"(^|\s)\.?@[\w.]+", " ", s)
    s = URL.sub(" ", s.replace("http/URL", " "))
    s = re.sub(r"#(\w)", r"\1", s).replace("…", " ")
    return nfc(re.sub(r"\s+", " ", s))


def load_phinc(root, limit):
    f = os.environ.get("PHINC", PHINC)
    if not os.path.exists(f): raise FileNotFoundError(f)
    out = []
    with open(f, encoding="utf-8", errors="replace") as _fh1:
        for k, r in enumerate(csv.DictReader(_fh1)):
            if limit and k >= limit: break
            out.append((tweet(r["Sentence"]), f"phinc:{k}"))
    return {"phinc": out}


def load_hinglish_top(root, limit):
    """Google Hinglish-TOP (WillHeld/hinglish_top parquet): human-written Hinglish assistant commands"""
    import pyarrow.parquet as pq
    fs = sorted(glob.glob(f"{INPUTS}/hinglish_top/*.parquet"))
    if not fs: raise FileNotFoundError("hinglish_top/*.parquet")
    out = []
    for f in fs:
        for r in pq.read_table(f, columns=["cs_query"]).to_pylist():
            if limit and len(out) >= limit: break
            q = nfc(detok(r["cs_query"].split()))                     # "kare ." -> "kare."
            out.append((q, f"top:{hashlib.md5(q.encode()).hexdigest()[:10]}"))
    return {"hinglish_top": out}


def load_cmu_dog(root, limit):
    """CMU Hinglish DoG (festvox/cmu_hinglish_dog parquet): crowd chat about movies; one conversation = one group"""
    import pyarrow.parquet as pq
    fs = sorted(glob.glob(f"{INPUTS}/cmu_dog/*.parquet"))
    if not fs: raise FileNotFoundError("cmu_dog/*.parquet")
    out = []
    for f in fs:
        for r in pq.read_table(f, columns=["translation", "wikiDocumentIdx", "uid", "user2_id"]).to_pylist():
            if limit and len(out) >= limit: break
            conv = "-".join(sorted([str(r["uid"]), str(r["user2_id"])]))
            out.append((nfc(re.sub(r"\s+", " ", r["translation"]["hi_en"])), f"dog:{r['wikiDocumentIdx']}:{conv}"))
    return {"cmu_dog": out}


LOADERS = [load_cucom, load_comi, load_setu, load_tanglish, load_massive, load_naamapadam, load_civicdex,
           load_bank_sms, load_sangraha, load_claude_synth, load_phinc, load_hinglish_top, load_cmu_dog]


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT); ap.add_argument("--out", default="dataset_generation/data/gemma_labels/out/clean")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sources", default="", help="list (a,b or a+b): write only these sources (all are still loaded for dedupe)")
    a = ap.parse_args(); t0 = time.time()
    if not a.root: ap.error("set --root or $DATASETS_GREEN (and $P3_INPUTS for the extra sources)")
    os.makedirs(a.out, exist_ok=True)
    raw, missing = {}, []
    for fn in LOADERS:
        try:
            got = fn(a.root, a.limit); raw.update(got)
            print(f"{time.time() - t0:6.0f}s {fn.__name__}: " + ", ".join(f"{k} {len(v)}" for k, v in got.items()), flush=True)
        except FileNotFoundError as e: missing.append(f"{fn.__name__}: {e}"); print("SKIP", fn.__name__, e, flush=True)

    # filter + dedupe (exact and near: lowercase, digits masked, punctuation dropped), sources in QUOTA order
    seen, kept, drops = set(), {}, collections.Counter()
    for src in QUOTA:
        pair = QUOTA[src][0]; rows = []
        for s, g in raw.get(src, []):
            s = URL.sub(" ", s); s = re.sub(r"(.)\1{3,}", r"\1\1\1", s)            # masssss -> masss, !!!!! -> !!!
            s = TAIL.sub("", s); s = re.sub(r"\s+", " ", s).strip()
            if src != "comi_lid_test" and (DEVA.search(s) or TAML.search(s)) and gloss_only(s): drops[(src, "english only as a bracket gloss")] += 1; continue
            n = len(s.split())
            if not (MIN_WORDS.get(src, 3) <= n <= 40): drops[(src, "length")] += 1; continue
            if junk(s): drops[(src, "junk")] += 1; continue
            if src not in ENGLISH_OK and not has_lang(s, pair): drops[(src, "no native language")] += 1; continue
            key = re.sub(r"[^\w]", "", re.sub(r"\d", "0", s.lower()))
            if key in seen: drops[(src, "duplicate")] += 1; continue
            seen.add(key); rows.append((s, g))
        kept[src] = rows

    # select: rows with a number first (up to NUM_SHARE of the quota), then the rest; held-out sources keep everything
    rng = random.Random(0); final = []
    for src, (pair, q) in QUOTA.items():
        rows = kept.get(src, []); rng.shuffle(rows)
        if q is not None:
            q = int(q * a.scale)
            if src in PREFER_LATIN: rows.sort(key=lambda r: bool(DEVA.search(r[0])))   # Latin-script Hinglish first (stable after shuffle)
            if src in ENGLISH_CAP:
                eng = [r for r in rows if not has_lang(r[0], pair)]; rows = [r for r in rows if has_lang(r[0], pair)] + eng[:ENGLISH_CAP[src]]
                rng.shuffle(rows)
            num = [r for r in rows if NUM.search(r[0])]; rest = [r for r in rows if not NUM.search(r[0])]
            take = num[:int(q * NUM_SHARE)]; take += rest[:q - len(take)]
            if len(take) < q: take += num[int(q * NUM_SHARE):int(q * NUM_SHARE) + q - len(take)]
            rows = take
        for s, g in rows:
            if src in TEST_SET: split = TEST_SET[src]
            elif src in TRAIN_ONLY: split = "train"
            else:
                h = int(hashlib.md5(g.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                split = "dev" if h < DEV else "test_in" if h < DEV + TEST_IN else "train"
            rid = f"{src}:{hashlib.md5(s.encode()).hexdigest()[:12]}"
            final.append({"id": rid, "source": src, "pair": pair, "group": g, "split": split, "has_num": bool(NUM.search(s)), "text": s})

    if a.sources: final = [r for r in final if r["source"] in set(re.split(r"[,+]", a.sources))]
    with open(f"{a.out}/rows.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in final)

    # stats + samples
    by = collections.defaultdict(collections.Counter)
    for r in final: by[r["source"]][r["split"]] += 1; by[r["source"]]["num"] += r["has_num"]
    L = [f"# clean run {time.strftime('%Y-%m-%d %H:%M')} ({time.time() - t0:.0f}s, limit={a.limit}, scale={a.scale})\n",
         "| source | pair | raw | after filters | kept | % with number | train | dev | test_in | test_b/c |", "|---|---|---|---|---|---|---|---|---|---|"]
    for src, (pair, q) in QUOTA.items():
        c = by[src]; tot = sum(v for k, v in c.items() if k != "num")
        L.append(f"| {src} | {pair} | {len(raw.get(src, []))} | {len(kept.get(src, []))} | {tot} | {100 * c['num'] / max(tot, 1):.0f} | "
                 f"{c['train']} | {c['dev']} | {c['test_in']} | {c['test_b'] + c['test_c']} |")
    tr = [r for r in final if r["split"] in ("train", "dev", "test_in")]
    L += ["", f"train {sum(r['split'] == 'train' for r in final)} rows, of which Claude templates {sum(r['source'].startswith('claude') for r in final)}",
          (f"pool (train+dev+test_in): {len(tr)} rows, hi-en {sum(r['pair'] == 'hi-en' for r in tr)}, ta-en "
          f"{sum(r['pair'] == 'ta-en' for r in tr)}, with a number {100 * sum(r['has_num'] for r in tr) / max(len(tr), 1):.0f}%"),
          "", "drops: " + ", ".join(f"{s}/{why} {n}" for (s, why), n in sorted(drops.items())), "", "missing: " + ("; ".join(missing) or "none")]
    open(f"{a.out}/stats.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))  # noqa: SIM115 - the handle is kept open or the call shares its statement
    S = []
    for src in QUOTA:
        rs = [r for r in final if r["source"] == src]
        if not rs: continue
        S.append(f"\n## {src}")
        for r in random.Random(3).sample(rs, min(20, len(rs))): S.append(f"- {r['text']}")
    with open(f"{a.out}/samples.md", "w", encoding="utf-8") as _fh:
        _fh.write("\n".join(S) + "\n")


if __name__ == "__main__":
    main()
