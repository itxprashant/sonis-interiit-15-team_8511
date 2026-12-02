"""Proper-noun gazetteer mined from Wikipedia "List of ..." articles; every value is a Wikidata (CC0) label.

    python -m dataset_generation.data.final_v7.wiki_lists enumerate        # every enwiki page titled "List of ..."
    python -m dataset_generation.data.final_v7.wiki_lists select           # keyword rules -> outputs/wiki_lists/lists.tsv
    python -m dataset_generation.data.final_v7.wiki_lists links  [--max-lists N]   # the articles each chosen list links to (+ QIDs)
    python -m dataset_generation.data.final_v7.wiki_lists entities [--max-qids N]  # Wikidata labels, aliases, sitelinks, P31, country
    python -m dataset_generation.data.final_v7.wiki_lists build            # filter, categorise, write outputs/wiki_lists/gazetteer_wl
    python -m dataset_generation.data.final_v7.wiki_lists all

Read-only GETs, generic User-Agent, `maxlag=5`, back-off on 429 / 5xx, at most 4 requests in flight to the Wikipedia API and 2 to the
SPARQL endpoint. Every raw response is cached under `outputs/wiki_lists/cache/`, so every stage resumes. The enwiki lists only choose
WHICH entities (list membership, CC BY-SA 4.0); the names and the hi / ta spellings are Wikidata's own (label, alias, hi / ta Wikipedia
title, mr / ne label for Devanagari), never ours, never a model (PS section 9). Output files use the 9-column gazetteer v2 format
`qid en hi ta sitelinks category country hi_src ta_src` and the group prefixes `slot_values` / `name_swaps` already read.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKIS = ("en", "ta", "hi")
NATIVE_MARK = {"ta": "பட்டியல்", "hi": "सूची"}      # title keyword of a Tamil / Hindi Wikipedia list page
SPARQL = "https://query.wikidata.org/sparql"
UA = "gazetteer-fetch/0.1 (NLP data preparation; read-only requests, no redistribution)"
OUT = Path("outputs/wiki_lists")
COLUMNS_V2 = ["qid", "en", "hi", "ta", "sitelinks", "category", "country", "hi_src", "ta_src"]
INDIA = "Q668"
WIKI_SEM = threading.BoundedSemaphore(4)
SPARQL_SEM = threading.BoundedSemaphore(2)
SPARQL_BATCH = 120
SPARQL_WORKERS = int(os.environ.get("WL_SPARQL_WORKERS", "1"))
WIKI_WORKERS = int(os.environ.get("WL_WIKI_WORKERS", "2"))


# ---------------------------------------------------------------------------------------------------------------------------
# HTTP with an on-disk cache

class Pacer:
    """one shared clock per host: a minimum gap between request starts, and a global pause after a 429 (Retry-After)"""
    def __init__(self, gap: float):
        self.gap, self.next, self.lock = gap, 0.0, threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.time()
            at = max(now, self.next)
            self.next = at + self.gap
        if at > now:
            time.sleep(at - now)

    def pause(self, seconds: float) -> None:
        with self.lock:
            self.next = max(self.next, time.time() + seconds)


WIKI_PACER = Pacer(float(os.environ.get("WL_WIKI_GAP", "1.0")))
SPARQL_PACER = Pacer(float(os.environ.get("WL_SPARQL_GAP", "3.0")))

def cached_get(url: str, params: dict, cache: Path, sem: threading.BoundedSemaphore, retries: int = 12) -> dict:
    query = urllib.parse.urlencode(sorted(params.items()))
    key = hashlib.sha1(f"{url}?{query}".encode()).hexdigest()
    path = cache / key[:2] / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if os.environ.get("WL_CACHED_ONLY") and sem is WIKI_SEM:
        raise LookupError("not cached")                                     # build from what the API calls have fetched so far
    pacer = WIKI_PACER if sem is WIKI_SEM else SPARQL_PACER
    req = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": UA})
    wait = 5.0
    for attempt in range(retries):
        retry_after = None
        err = "429/5xx"
        try:
            with sem:
                pacer.wait()
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = json.load(r)
                    retry_after = r.headers.get("Retry-After")
            if isinstance(data, dict) and isinstance(data.get("error"), dict) and data["error"].get("code") == "maxlag":
                raise urllib.error.URLError("maxlag")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            retry_after = e.headers.get("Retry-After")
            err = f"HTTP {e.code} retry-after={retry_after} {e.headers.get('server', '')}"
            if e.code >= 500 and sem is SPARQL_SEM and attempt >= 2:
                raise RuntimeError(f"HTTP {e.code} three times")          # sparql_split halves the batch (a bad title can sink a whole batch)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
            retry_after = None
            err = repr(e)[:80]
        sleep = min(float(retry_after), 180) + 2 if retry_after and retry_after.isdigit() else min(wait, 120)
        pacer.pause(sleep)                                                  # every thread backs off, not just this one
        print(f"    retry {attempt + 1} in {sleep:.0f}s {err}", file=sys.stderr, flush=True)
        time.sleep(sleep)
        wait *= 2
    raise RuntimeError(f"gave up on {url}?{query[:120]}")


def wiki_get(params: dict, cache: Path, lang: str = "en") -> dict:
    return cached_get(f"https://{lang}.wikipedia.org/w/api.php", {"format": "json", "formatversion": "2", "maxlag": "5", **params}, cache, WIKI_SEM)


# ---------------------------------------------------------------------------------------------------------------------------
# 1. enumerate and 2. select

def _alpha_range(lo: str, hi: str, cache: Path) -> list[str]:
    titles, cont = [], {}
    while True:
        params = {"action": "query", "list": "allpages", "apprefix": "List of", "apnamespace": "0",
                  "apfilterredir": "nonredirects", "aplimit": "max", "apfrom": "List of " + lo, **cont}
        if hi:
            params["apto"] = "List of " + hi
        d = wiki_get(params, cache)
        titles += [p["title"] for p in d["query"]["allpages"]]
        if "continue" not in d:
            return titles
        cont = d["continue"]


def enumerate_from_dump(out: Path, lang: str = "en") -> list[str]:
    """list-page titles of one wiki from its public titles dump (one static file, no API calls): enwiki titles starting with "List of ",
    ta / hi titles containing the word for list (`NATIVE_MARK`). The dump includes redirects; they are harmless later (a redirect page
    links only to its target, which is itself in the dump)."""
    import gzip
    path = out / f"{lang}wiki-latest-all-titles-in-ns0.gz"
    if not path.exists():
        req = urllib.request.Request(f"https://dumps.wikimedia.org/{lang}wiki/latest/{lang}wiki-latest-all-titles-in-ns0.gz", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=600) as r, open(path.with_suffix(".part"), "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        path.with_suffix(".part").rename(path)
    keep = (lambda t: t.startswith("List_of_")) if lang == "en" else (lambda t: NATIVE_MARK[lang] in t)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        titles = sorted({t.replace("_", " ") for t in (line.rstrip("\n") for line in f) if keep(t)})
    (out / ("all_lists.txt" if lang == "en" else f"all_lists_{lang}.txt")).write_text("\n".join(titles) + "\n", encoding="utf-8")
    print(f"enumerate ({lang} dump): {len(titles)} list titles incl. redirects", file=sys.stderr)
    return titles


def enumerate_lists(out: Path) -> list[str]:
    """every enwiki title starting with "List of ", in parallel alphabetical ranges (the API scans a prefix slowly)"""
    cache = out / "cache"
    edges = [""] + [chr(c) for c in range(ord("B"), ord("Z") + 1)] + [""]
    ranges = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    with ThreadPoolExecutor(WIKI_WORKERS) as ex:
        parts = list(ex.map(lambda r: _alpha_range(r[0], r[1], cache), ranges))
    titles = sorted({t for part in parts for t in part if t.startswith("List of ")})
    (out / "all_lists.txt").write_text("\n".join(titles) + "\n", encoding="utf-8")
    print(f"enumerate: {len(titles)} pages titled 'List of ...'", file=sys.stderr)
    return titles


# keyword groups: a title that matches one of them (and no EXCLUDE) is a candidate list. The group is only a hint for the report; the
# category of each entity comes from its Wikidata type, and the dominant type of the citing lists filters the noise.
KEYWORDS: dict[str, str] = {
    "person": r"actors?|actresses|cricketers?|footballers?|(?:association )?football players|players|athletes?|sportspeople|sportsmen|sportswomen|"
              r"politicians?|chief ministers?|prime ministers?|presidents?|governors?|ministers?|members of|mps\b|mlas?\b|legislators|"
              r"judges|justices|billionaires|businesspeople|business people|entrepreneurs|executives|singers|musicians|composers|conductors|"
              r"rappers|vocalists|lyricists|film directors|directors|producers|screenwriters|writers|authors|poets|novelists|playwrights|"
              r"journalists|newsreaders|anchors|scientists|mathematicians|physicists|chemists|biologists|economists|engineers|inventors|"
              r"astronauts|cosmonauts|philosophers|historians|architects|painters|artists|sculptors|photographers|designers|models|"
              r"comedians|youtubers|streamers|influencers|bloggers|podcasters|dancers|choreographers|chess players|wrestlers|boxers|"
              r"tennis players|golfers|racing drivers|drivers|cyclists|swimmers|sprinters|runners|medall?ists|olympians|paralympians|"
              r"hockey players|badminton players|kabaddi players|saints|gurus|freedom fighters|revolutionaries|activists|diplomats|"
              r"civil servants|bureaucrats|generals|admirals|soldiers|recipients|laureates|winners|people|persons|alumni|faculty|"
              r"vice-chancellors|chancellors|chairpersons|ceos|founders|monarchs|kings|queens|emperors|rulers|maharajas|nizams",
    "place": r"states|union territories|districts|divisions|cities|towns|villages|municipalities|municipal|corporations|taluks?|tehsils?|mandals|"
             r"constituencies|localities|neighbou?rhoods|suburbs|settlements|capitals|countries|nations|sovereign states|provinces|regions|"
             r"counties|prefectures|railway stations|stations|airports|aerodromes|ports|harbou?rs|rivers|lakes|mountains|peaks|hills|islands|"
             r"beaches|waterfalls|dams|bridges|roads|highways|expressways|temples|mosques|churches|gurdwaras|monasteries|shrines|forts|palaces|"
             r"monuments|landmarks|tourist attractions|heritage sites|world heritage|national parks|wildlife sanctuaries|sanctuaries|"
             r"museums|stadiums|stadia|arenas|skyscrapers|buildings|tallest|largest cities|hospitals|universities|colleges|schools|"
             r"institutes|academies|medical colleges|engineering colleges|ghats|valleys|deserts|forests|zoos|gardens|parks|malls|"
             r"shopping centres|hotels|resorts|metro|tunnels|streets|squares|areas|layouts|wards|bus stations|bus stands|bus terminals|termini|shopping malls",
    "org": r"companies|corporations|businesses|firms|banks|insurers|insurance|brands|startups|start-ups|unicorns|conglomerates|"
           r"airlines|airways|telecom|telecommunications|mobile network|operators|automakers|automobile manufacturers|car manufacturers|"
           r"manufacturers|retailers|supermarkets|restaurants|restaurant chains|fast food|publishers|newspapers|magazines|"
           r"television channels|tv channels|channels|broadcasters|radio stations|news agencies|agencies|ministries|departments|"
           r"government|space agencies|political parties|parties|organi[sz]ations|associations|federations|institutions|foundations|"
           r"charities|ngos|trusts|banks|stock exchanges|mutual funds|sports teams|teams|clubs|leagues|franchises|"
           r"record labels|studios|production companies|film studios|software companies|tech companies|e-commerce|unions|"
           r"companies of|public sector|psus|navy|army|regiments|police|courts|commissions|boards|pharmaceutical companies|fintech|payment|"
           r"e-commerce|online marketplaces|digital",
    "work": r"films|movies|bollywood|kollywood|tollywood|mollywood|sandalwood|television series|tv series|television shows|"
            r"tv shows|web series|serials|sitcoms|soap operas|anime|cartoons|animated|documentaries|songs|singles|albums|"
            r"discographies|soundtracks|books|novels|plays|operas|musicals|poems|magazines|comics|manga|video games|games|"
            r"board games|video game|bestsellers|best-selling|highest-grossing|box office|awards|prizes|filmfare|oscars|grammy|"
            r"nominees",
    "product": r"apps|applications|software|mobile apps|operating systems|browsers|websites|web sites|social networks|search engines|"
               r"online services|video game consoles|smartphones|mobile phones|phones|laptops|computers|processors|microprocessors|"
               r"cars|car models|automobiles|motorcycles|scooters|bikes|two-wheelers|tractors|trucks|buses|aircraft types|"
               r"drugs|medications|medicines|pharmaceuticals|brand names|trademarks|products|snacks|chocolates|beverages|soft drinks|"
               r"beers|whiskies|breweries|distilleries|cosmetics|fashion|clothing brands|toys|currencies|cryptocurrencies|"
               r"programming languages|file formats|fmcg|consumer goods|consumer brands|drug brands|pharmaceutical brands|food brands|fashion brands",
}
INDIA_HINT = (r"india|indian|bollywood|kollywood|tollywood|mollywood|sandalwood|bhojpuri|hindi|tamil|telugu|kannada|malayalam|bengali|"
              r"marathi|punjabi|gujarati|odia|assamese|urdu|kashmir|delhi|mumbai|chennai|kolkata|bengaluru|bangalore|hyderabad|pune|"
              r"kerala|karnataka|maharashtra|gujarat|rajasthan|uttar pradesh|madhya pradesh|bihar|jharkhand|odisha|haryana|"
              r"himachal|uttarakhand|goa|assam|tripura|manipur|meghalaya|nagaland|mizoram|sikkim|arunachal|chhattisgarh|telangana|"
              r"andhra|west bengal|punjab|ladakh|puducherry|chandigarh|lok sabha|rajya sabha|padma|bharat|ipl\b|bcci|sri lanka|nepal|"
              r"bangladesh|pakistan")
EXCLUDE = (r"episodes?\b|seasons?\b|chapters?\b|volumes?\b|characters?\b|fictional|minor planets|asteroids|comets|species|genera|"
           r"birds|mammals|reptiles|amphibians|fishes|fish\b|insects|plants|fungi|trees|flowers|dinosaurs|extinct|taxa|"
           r"ships|shipwrecks|submarines|locomotives|rolling stock|aircraft\b|missiles|weapons|tanks|battles|wars|conflicts|massacres|"
           r"sieges|earthquakes|disasters|accidents|incidents|crashes|attacks|bombings|murders|killings|massacre|"
           r"elections|referendums?|polls|bills|acts of|treaties|laws|statutes|amendments|"
           r"theorems|equations|integrals|chemical|isotopes|elements|compounds|minerals|rocks|moons|stars|galaxies|exoplanets|"
           r"constellations|nebulae|words|phrases|terms|glossar|abbreviations|acronyms|alphabets|scripts|calendars|holidays|"
           r"deities|mythological|mythology|legendary|"
           r"nominations|nominees|popular culture|in fiction|in literature|topics|lists of|bibliograph|discograph|filmograph|"
           r"awards and|pseudonyms|nicknames|slang|idioms|proverbs|quotations|firsts|records|"
           r"people who|people by|people on|people named|people with|people associated|people executed|people killed|"
           r"disappeared|deaths|births|centenarians|supercentenarians|"
           r"shortest|longest|oldest|youngest|heaviest|tallest|"
           r"sovereigns|dynasties|lineages|family trees|genealog|"
           r"songs about|songs containing|songs that|songs with|films about|films featuring|films with|films based|films set|"
           r"films shot|films that|films released|films scored|films produced|films directed|films starring|"
           r"hurricanes|cyclones|typhoons|storms|tornado|floods|volcanoes|eruptions|"
           r"hoaxes|conspiracy|controversies|scandals|crimes|criminals|serial killers|prisoners|executions|"
           r"colleges and universities in the united states|years|centuries|decades|timeline|chronolog|"
           r"stub|redirects|disambiguation|wikipedia|"
           r"index of|outline of|overview of|"
           r"lakes in|rivers in|rivers of|mountains of|islands of|volcanoes in")
TIER2 = (r"countries|capitals|cities|largest|companies|banks|airlines|brands|actors|actresses|singers|musicians|footballers|"
         r"billionaires|politicians|presidents|prime ministers|films|television series|universities|airports|newspapers|"
         r"video games|albums|songs|software|apps|websites|cars|automobile|football clubs|sports teams|leagues")
# lists on the topics a Tamil / Hindi voice agent says most (localities, stations, malls, brands, pharma, apps, channels, newspapers, Tamil and
# Telugu film people) run first (tier 0) when their title also names India or a southern state
PRIORITY = (r"neighbou?rhoods|localities|suburbs|areas|layouts|wards|metro|railway stations|bus (?:stations|stands|terminals)|malls|shopping|"
            r"roads|taluks?|tehsils|districts|towns|villages|brands|fmcg|consumer|pharmaceutical|drug|apps|fintech|e-commerce|payment|"
            r"television channels|tv channels|newspapers|banks|startups")
TAMIL_TELUGU = r"tamil|telugu|chennai|coimbatore|madurai|tiruchirappalli|salem|puducherry|hyderabad"
_PRI = re.compile(r"\b(?:%s)\b" % PRIORITY, re.I)
_TT = re.compile(r"\b(?:%s)" % TAMIL_TELUGU, re.I)
_TTK = re.compile(r"\b(?:films|movies|actors|actresses|singers|musicians|composers|directors|songs|albums)\b", re.I)
_KW = {k: re.compile(r"\b(?:%s)\b" % v, re.I) for k, v in KEYWORDS.items()}
_EXC, _IND, _T2 = (re.compile(r"\b(?:%s)" % p, re.I) for p in (EXCLUDE, INDIA_HINT, TIER2))
# years are fine inside work lists ("Bollywood films of 2019" is a list of film names); other year-bound lists are mostly event lists
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})s?\b")


def classify_title(title: str) -> dict | None:
    """-> {title, rule, tier, india} when the list looks relevant, else None. Rule = `<group>:<first keyword matched>` (the
    group with the earliest match wins, ties by the order of KEYWORDS)."""
    body = title[len("List of "):]
    if _EXC.search(body):
        return None
    hits = []
    for i, (group, rx) in enumerate(_KW.items()):
        m = rx.search(body)
        if m:
            hits.append((m.start(), i, group, m.group(0).lower()))
    if not hits:
        return None
    _, _, group, kw = min(hits)
    if _YEAR.search(body) and group not in ("work",) and not any(h[2] == "work" for h in hits):
        return None
    india = bool(_IND.search(body))
    if india and (_PRI.search(body) or (_TT.search(body) and _TTK.search(body))):
        tier = 0
    else:
        tier = 1 if india else (2 if _T2.search(body) else 3)
    return {"title": title, "rule": f"{group}:{kw}", "tier": tier, "india": int(india)}


GROUP_RANK = {"person": 0, "place": 1, "org": 2, "product": 3, "work": 4}


def _write_lists(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None, escapechar="\\")
        w.writerow(["title", "rule", "tier", "india"])
        w.writerows([[c["title"], c["rule"], c["tier"], c["india"]] for c in rows])


def select_lists(out: Path, keep_head: int = 0) -> list[dict]:
    """the chosen enwiki lists in run order: (tier, group rank person < place < org < product < work, title). `keep_head` N keeps the first N
    rows of the existing lists.tsv in place (their API responses are already cached, so a re-selection does not re-fetch them)."""
    titles = (out / "all_lists.txt").read_text(encoding="utf-8").splitlines()
    chosen = [c for c in map(classify_title, titles) if c]
    head = read_lists(out)[:keep_head] if keep_head else []
    seen = {c["title"] for c in head}
    rest = sorted((c for c in chosen if c["title"] not in seen), key=lambda c: (c["tier"], GROUP_RANK[c["rule"].split(":")[0]], c["title"]))
    chosen = head + rest
    _write_lists(out / "lists.tsv", chosen)
    by_group = collections.Counter(c["rule"].split(":")[0] for c in chosen)
    by_tier = collections.Counter(c["tier"] for c in chosen)
    print(f"select: {len(chosen)} of {len(titles)} lists; by group {dict(by_group)}; by tier {dict(sorted(by_tier.items()))}", file=sys.stderr)
    top = collections.Counter(c["rule"] for c in chosen).most_common(25)
    print("select: top rules " + ", ".join(f"{r} {n}" for r, n in top), file=sys.stderr)
    return chosen


def select_native(out: Path, lang: str) -> list[dict]:
    """every ta / hi list page (title holds `NATIVE_MARK`); no keyword filter (the type filter and the dominant type drop non-entities).
    Tier 0: these run before the long tail of enwiki lists; the linked titles are human-written native spellings."""
    titles = (out / f"all_lists_{lang}.txt").read_text(encoding="utf-8").splitlines()
    chosen = [{"title": t, "rule": f"{lang}:list", "tier": 0, "india": 0} for t in titles if t and "|" not in t]
    _write_lists(out / f"lists_{lang}.tsv", chosen)
    print(f"select ({lang}): {len(chosen)} list pages", file=sys.stderr)
    return chosen


def read_lists(out: Path, lang: str = "en") -> list[dict]:
    rows = []
    for line in (out / ("lists.tsv" if lang == "en" else f"lists_{lang}.tsv")).read_text(encoding="utf-8").splitlines()[1:]:
        t, rule, tier, india = line.split("\t")
        rows.append({"title": t, "rule": rule, "tier": int(tier), "india": int(india)})
    return rows


# ---------------------------------------------------------------------------------------------------------------------------
# 3. links of each list: 50 list titles per call (`prop=links`, namespace 0), then the article titles -> QIDs through the enwiki sitelinks
#    in Wikidata (SPARQL VALUES). The API rate limit for anonymous clients is the bottleneck, so the calls are batched.

LIST_BATCH = 50


def _links_batch(titles: list[str], cache: Path, lang: str = "en") -> dict[str, list[str]]:
    res: dict[str, set[str]] = {t: set() for t in titles}
    cont: dict = {}
    while True:
        d = wiki_get({"action": "query", "prop": "links", "titles": "|".join(titles), "plnamespace": "0", "pllimit": "max", **cont}, cache, lang)
        for p in d.get("query", {}).get("pages", []):
            if p["title"] in res:
                res[p["title"]].update(x["title"] for x in p.get("links", []))
        if "continue" not in d:
            break
        cont = d["continue"]
    return {t: sorted(v) for t, v in res.items()}


def fetch_links(out: Path, max_lists: int | None = None, workers: int = 0, lang: str = "en") -> dict[str, list[str]]:
    """list title -> linked article titles, for the chosen lists in priority order"""
    lists = [c["title"] for c in read_lists(out, lang)[:max_lists] if "|" not in c["title"]]
    cache = out / "cache"
    nb = LIST_BATCH if lang == "en" else 10                                  # percent-encoded Tamil / Hindi titles hit the URI length limit
    batches = [lists[i:i + nb] for i in range(0, len(lists), nb)]
    res: dict[str, list[str]] = {}
    t0 = time.time()
    def safe(b):
        try:
            return _links_batch(b, cache, lang)
        except LookupError:
            return {}                                                       # WL_CACHED_ONLY: this batch was never fetched
    with ThreadPoolExecutor(workers or WIKI_WORKERS) as ex:
        for n, part in enumerate(ex.map(safe, batches), 1):
            res.update(part)
            if n % 10 == 0:
                print(f"links: {n}/{len(batches)} batches, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    print(f"links ({lang}): {len(res)} lists, {sum(map(len, res.values()))} links, {len({t for v in res.values() for t in v})} distinct titles, "
          f"{time.time() - t0:.0f}s", file=sys.stderr)
    return res


def q_titles(titles: list[str], lang: str = "en") -> str:
    esc = lambda t: t.replace("\\", "\\\\").replace('"', '\\"')
    vals = " ".join(f'"{esc(t)}"@{lang}' for t in titles)
    return ("SELECT ?title ?item WHERE {\n  VALUES ?title { " + vals + " }\n  ?art schema:name ?title ; schema:about ?item ; "
            f"schema:isPartOf <https://{lang}.wikipedia.org/> .\n}}")


def fetch_title_qids(out: Path, titles: list[str], lang: str = "en") -> dict[str, str]:
    cache = out / "cache"
    batches = [titles[i:i + 150] for i in range(0, len(titles), 150)]
    res: dict[str, str] = {}
    t0 = time.time()
    with ThreadPoolExecutor(SPARQL_WORKERS) as ex:
        for n, bindings in enumerate(ex.map(lambda b: sparql_split(lambda x: q_titles(x, lang), b, cache), batches), 1):
            for b in bindings:
                res[b["title"]["value"]] = _short(b["item"]["value"])
            if n % 20 == 0:
                print(f"titles: {n}/{len(batches)} batches, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    print(f"titles: {len(res)} of {len(titles)} article titles have an enwiki sitelink item, {time.time() - t0:.0f}s", file=sys.stderr)
    return res


# ---------------------------------------------------------------------------------------------------------------------------
# 4. Wikidata entity data (SPARQL VALUES batches) and the class -> root table

_PFX = "PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
PARTS_A = [        # cheap: sitelink count, type, country. Run on every linked QID; what is not a person / place / org / brand / work stops here
    '{ ?item wikibase:sitelinks ?val . BIND("sl" AS ?kind) }',
    '{ ?item wdt:P31 ?val . BIND("p31" AS ?kind) }',
    '{ ?item wdt:P27 ?val . BIND("c27" AS ?kind) }',
    '{ ?item wdt:P17 ?val . BIND("c17" AS ?kind) }',
    '{ ?item wdt:P495 ?val . BIND("c495" AS ?kind) }',
]
PARTS_B = [        # dear: labels, aliases, hi / ta sitelink titles, headquarters country. Run only on the typed QIDs
    '{ ?item rdfs:label ?val . FILTER(LANG(?val) IN ("en","mul","hi","ta","mr","ne")) BIND(CONCAT("label_", LANG(?val)) AS ?kind) }',
    '{ ?item skos:altLabel ?val . FILTER(LANG(?val) IN ("hi","ta")) BIND(CONCAT("alias_", LANG(?val)) AS ?kind) }',
    '{ ?art schema:about ?item ; schema:isPartOf <https://hi.wikipedia.org/> ; schema:name ?val . BIND("wiki_hi" AS ?kind) }',
    '{ ?art schema:about ?item ; schema:isPartOf <https://ta.wikipedia.org/> ; schema:name ?val . BIND("wiki_ta" AS ?kind) }',
    '{ ?item wdt:P159/wdt:P17 ?val . BIND("chq" AS ?kind) }',
]


def _q_parts(qids: list[str], parts: list[str]) -> str:
    vals = " ".join(f"wd:{q}" for q in qids)
    return _PFX + f"SELECT ?item ?kind ?val WHERE {{\n  VALUES ?item {{ {vals} }}\n  " + "\n  UNION ".join(parts) + "\n}"


def q_entities_a(qids: list[str]) -> str:
    return _q_parts(qids, PARTS_A)


def q_entities_b(qids: list[str]) -> str:
    return _q_parts(qids, PARTS_B)


def sparql(query: str, cache: Path) -> list[dict]:
    return cached_get(SPARQL, {"query": query, "format": "json"}, cache, SPARQL_SEM)["results"]["bindings"]


def sparql_split(make_query, items: list[str], cache: Path, floor: int = 8) -> list[dict]:
    """run `make_query(items)`; on failure halve the batch (down to `floor`), so one heavy item cannot sink a whole batch"""
    try:
        return sparql(make_query(items), cache)
    except Exception as e:                                                 # noqa: BLE001  timeouts, 5xx after retries
        if len(items) <= floor:
            print(f"    dropping a batch of {len(items)} ({str(e)[:60]})", file=sys.stderr)
            return []
        h = len(items) // 2
        return sparql_split(make_query, items[:h], cache, floor) + sparql_split(make_query, items[h:], cache, floor)


def _short(v: str) -> str:
    return v.rsplit("/", 1)[-1]


def fetch_entities(out: Path, qids: list[str], qfun=q_entities_a, batch: int = 150, workers: int = 0) -> dict[str, dict]:
    """QID -> {sl, p31: [...], c27, c17, c495} (phase A) or {label_en, ..., alias_hi: [...], wiki_hi: [...], chq} (phase B)"""
    cache = out / "cache"
    batches = [qids[i:i + batch] for i in range(0, len(qids), batch)]
    ents: dict[str, dict] = {}
    t0 = time.time()
    with ThreadPoolExecutor(workers or SPARQL_WORKERS) as ex:
        for n, bindings in enumerate(ex.map(lambda b: sparql_split(qfun, b, cache), batches), 1):
            for b in bindings:
                q, kind, val = _short(b["item"]["value"]), b["kind"]["value"], b["val"]["value"]
                e = ents.setdefault(q, {})
                if kind.startswith("label_") or kind == "sl":
                    e[kind] = val
                else:
                    e.setdefault(kind, []).append(_short(val) if kind in ("p31", "c27", "c17", "c495", "chq") else val)
            if n % 20 == 0:
                print(f"entities ({qfun.__name__[-1]}): {n}/{len(batches)} batches, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    print(f"entities ({qfun.__name__[-1]}): {len(ents)} of {len(qids)} QIDs, {time.time() - t0:.0f}s", file=sys.stderr)
    return ents


def fetch_entities_two_phase(out: Path, qids: list[str]) -> dict[str, dict]:
    """phase A (type, country, sitelinks) for every QID, phase B (labels, aliases, titles) only for the typed ones; -> QID -> merged dict"""
    a = fetch_entities(out, qids, q_entities_a, 150)
    roots = fetch_class_roots(out, sorted({c for e in a.values() for c in e.get("p31", [])}))
    typed = sorted(q for q, e in a.items() if entity_type(e.get("p31", []), roots)[0])
    print(f"entities: {len(typed)} of {len(a)} have a person / place / org / brand / work type", file=sys.stderr)
    b = fetch_entities(out, typed, q_entities_b, 100)
    for q in typed:
        for k, v in b.get(q, {}).items():
            a[q][k] = v
    return {q: a[q] for q in typed}


# type roots (Wikidata classes): an entity's type is read from its P31 classes through P279*. Priority: person > place > org > brand > work.
ROOTS = {
    "person": ["Q5"],
    "place": ["Q2221906", "Q486972", "Q618123", "Q56061", "Q811979", "Q82794", "Q55488", "Q1248784", "Q62447", "Q12280", "Q12323",
              "Q483110", "Q4989906"],
    "org": ["Q43229", "Q4830453", "Q783794", "Q2659904", "Q327333", "Q484652", "Q7210356", "Q2385804", "Q16917", "Q12973014",
            "Q33506", "Q11032", "Q1002697", "Q41298"],
    "brand": ["Q431289", "Q2424752", "Q7397", "Q35127", "Q166142", "Q3231690", "Q28640"],
    "work": ["Q17537576", "Q386724", "Q11424", "Q5398426", "Q7725634", "Q7366", "Q482994", "Q7889", "Q571", "Q1983062"],
}
GOV_ROOTS = ["Q327333", "Q2659904", "Q7188", "Q484652", "Q245065"]      # government agency / organisation / government / international org
DROP_ROOTS = ["Q14897293", "Q95074", "Q13406463", "Q4167410", "Q15632617", "Q1190554"]   # fictional entity / character, list, disambiguation, human fictional, occurrence
TYPE_ORDER = ("person", "place", "brand", "org", "work")      # a brand / product / app class wins over a company class


def q_class_roots(classes: list[str]) -> str:
    roots = sorted({r for v in ROOTS.values() for r in v} | set(GOV_ROOTS) | set(DROP_ROOTS))
    return ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
            f"SELECT ?c ?r WHERE {{ VALUES ?c {{ {' '.join('wd:' + c for c in classes)} }} VALUES ?r {{ {' '.join('wd:' + r for r in roots)} }} "
            "?c wdt:P279* ?r }")


def fetch_class_roots(out: Path, classes: list[str]) -> dict[str, set[str]]:
    cache = out / "cache"
    batches = [classes[i:i + 100] for i in range(0, len(classes), 100)]
    res: dict[str, set[str]] = collections.defaultdict(set)
    with ThreadPoolExecutor(SPARQL_WORKERS) as ex:
        for bindings in ex.map(lambda b: sparql_split(q_class_roots, b, cache), batches):
            for b in bindings:
                res[_short(b["c"]["value"])].add(_short(b["r"]["value"]))
    print(f"class roots: {len(classes)} classes, {len(res)} under a root", file=sys.stderr)
    return res


# ---------------------------------------------------------------------------------------------------------------------------
# 5. type, filter, categorise, spellings

def entity_type(p31: list[str], class_roots: dict[str, set[str]]) -> tuple[str | None, bool]:
    """(type | None, is_government) from the P31 classes. None for anything outside person / place / org / brand / work or under DROP_ROOTS"""
    roots: set[str] = set()
    for c in p31:
        roots |= class_roots.get(c, set())
    if roots & set(DROP_ROOTS):
        return None, False
    for t in TYPE_ORDER:
        if roots & set(ROOTS[t]):
            return t, bool(roots & set(GOV_ROOTS))
    return None, False


def en_label(e: dict) -> str:
    """the English label, else the language-neutral `mul` label (many person / brand names carry only that one now)"""
    return (e.get("label_en") or e.get("label_mul") or "").strip()


def keep_en(en: str) -> bool:
    return (bool(re.search(r"[A-Za-z]", en)) and len(en) >= 2 and len(en.split()) <= 6 and not re.search(r"[()\[\]{}<>]", en)
            and not re.fullmatch(r"Q\d+", en))


_BRACKET = re.compile(r"[()\[\]]")
_SCRIPT_RX = {"hi": re.compile("[ऀ-ॿ]"), "ta": re.compile("[஀-௿]")}
SRC_ORDER = {"hi": ("label", "alias", "wiki", "mr", "ne"), "ta": ("label", "alias", "wiki")}


def _usable(text: str, lang: str) -> bool:
    return bool(text) and not _BRACKET.search(text) and bool(_SCRIPT_RX[lang].search(text)) and not re.search("[A-Za-z]", text)


def _strip_disambiguation(title: str) -> str:
    return re.sub(r"\s*\([^()]*\)\s*$", "", title).strip()


def pick_spelling(e: dict, lang: str, en: str) -> tuple[str, str]:
    """label, then alias, then the hi / ta Wikipedia title (disambiguator stripped), then (hi only) the mr, then the ne label.
    Within a source: word count closest to the English label's, then shorter, then alphabetical. ("", "") when nothing fits."""
    n = len(en.split())
    cands = {"label": [e.get(f"label_{lang}", "")], "alias": e.get(f"alias_{lang}", []),
             "wiki": [_strip_disambiguation(t) for t in e.get(f"wiki_{lang}", [])],
             "mr": [e.get("label_mr", "")], "ne": [e.get("label_ne", "")]}
    for src in SRC_ORDER[lang]:
        good = sorted({t.strip() for t in cands[src] if _usable(t.strip(), lang)}, key=lambda t: (abs(len(t.split()) - n), len(t), t))
        if good:
            return good[0], src
    return "", ""


def country_of(e: dict, kind: str, class_type: str) -> list[str]:
    order = {"person": ["c27", "c17"], "place": ["c17"], "work": ["c495", "c17"], "org": ["c17", "chq", "c27"], "brand": ["c17", "chq", "c495"]}
    for k in order[kind]:
        if e.get(k):
            return e[k]
    return []


def file_for(kind: str, india: bool, gov: bool) -> str:
    if kind in ("org", "brand"):
        if kind == "brand" and india:
            return "org_global_wl_in_brands"                          # Indian brands / products / apps: the `brand` group (prefix org_global) draws them
        return "org_in_wl" if india else ("org_global_wl_gov" if gov else "org_global_wl")
    return f"{kind}_wl_{'in' if india else 'world'}"


CATEGORY = {"person": "person", "place": "place", "org": "org", "brand": "brand", "work": "work"}


def build_rows(lists: list[dict], links: dict[str, list[str]], ents: dict[str, dict], class_roots: dict[str, set[str]]) -> tuple[dict, dict]:
    """-> ({file stem: rows}, {qid: [list titles]}); rows are 9-column v2 lists sorted by sitelinks (desc, then QID)"""
    info = {c["title"]: c for c in lists}
    typed: dict[str, tuple[str, bool]] = {}
    for q, e in ents.items():
        en = en_label(e)
        if not keep_en(en):
            continue
        t, gov = entity_type(e.get("p31", []), class_roots)
        if t:
            typed[q] = (t, gov)
    # dominant type per list (the type of the entities it links, over those with a type); lists with < 5 typed links give no verdict
    dominant: dict[str, str] = {}
    for title, qids in links.items():
        cnt = collections.Counter("org" if typed[q][0] == "brand" else typed[q][0] for q in qids if q in typed)
        if sum(cnt.values()) >= 5:
            dominant[title] = sorted(cnt.items(), key=lambda kv: (-kv[1], TYPE_ORDER.index(kv[0])))[0][0]
    cited: dict[str, list[str]] = collections.defaultdict(list)
    for title, qids in links.items():
        for q in qids:
            cited[q].append(title)
    out: dict[str, list[list[str]]] = collections.defaultdict(list)
    prov: dict[str, list[str]] = {}
    for q, (t, gov) in sorted(typed.items()):
        titles = sorted(set(cited.get(q, [])))
        verdicts = [dominant[x] for x in titles if x in dominant]
        norm = "org" if t == "brand" else t
        if verdicts and norm not in verdicts and t not in verdicts:
            continue                                                     # navbox / "see also" noise: the type differs from every citing list's
        e = ents[q]
        en = en_label(e)
        ctry = country_of(e, t, t)
        hint = sum(info[x]["india"] for x in titles) * 2 > len(titles)   # the citing lists mostly named India
        india = INDIA in ctry or (not ctry and hint)
        hi, hi_src = pick_spelling(e, "hi", en)
        ta, ta_src = pick_spelling(e, "ta", en)
        country = INDIA if INDIA in ctry else (ctry[0] if ctry else "")
        out[file_for(t, india, gov)].append([q, en, hi, ta, e.get("sl", "0"), CATEGORY[t], country, hi_src, ta_src])
        prov[q] = titles
    for rows in out.values():
        rows.sort(key=lambda r: (-int(r[4] or 0), r[0]))
    return dict(out), prov


def write_tsv(path: Path, rows: list[list[str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None, escapechar="\\")
        w.writerow(COLUMNS_V2)
        w.writerows([[c.replace("\t", " ").replace("\n", " ") for c in r] for r in rows])


def cover(rows: list[list[str]]) -> dict:
    n = len(rows)
    by = {"hi": collections.Counter(r[7] for r in rows if r[2]), "ta": collections.Counter(r[8] for r in rows if r[3])}
    return {"n": n, "hi": sum(by["hi"].values()), "ta": sum(by["ta"].values()), "by": by}


def write_sources(out: Path, files: dict, stats: dict) -> None:
    gz = out / "gazetteer_wl"
    lines = ["# Wikipedia-list gazetteer (gazetteer_wl)", "",
             f"Built {dt.date.today().isoformat()}. Entities are chosen by membership in enwiki \"List of ...\" articles "
             "(list membership: CC BY-SA 4.0, used only to choose entities, no list text is kept). Every value (en / hi / ta label, sitelink "
             "count, country) is Wikidata structured data, CC0 1.0, read with read-only GETs from the Wikidata Query Service "
             f"({SPARQL}) and the enwiki API ({WIKI_API}). hi / ta: the item's label, else an alias, else the hi / ta Wikipedia article title "
             "(disambiguator stripped), for hi also the mr then ne label (Devanagari only); `hi_src` / `ta_src` record which. No "
             "transliteration, no model at this stage.", "",
             "Pipeline: `python -m dataset_generation.data.final_v7.wiki_lists all` (enumerate, select, links, entities, build). Lists come from "
             "enwiki (titles \"List of ...\", chosen by the keyword rules in `wiki_lists.py`, `outputs/wiki_lists/lists.tsv`) and from the Tamil / "
             "Hindi Wikipedias (titles containing the word for list, all of them, `lists_ta.tsv` / `lists_hi.tsv`; linked titles there are "
             "human-written native spellings). Links of enwiki lists: `prop=links`, 50 lists per call, article title -> QID through the enwiki "
             "sitelinks in Wikidata (links through redirects are not followed).",
             f"{stats['links']} distinct linked QIDs, {stats['entities']} fetched, {stats['typed']} with a person / place / org / brand / work "
             f"type, {stats['kept']} kept after the dominant-type filter.", "",
             "| wiki | list pages chosen | mined (links read) | distinct QIDs linked | kept entities citing a list of this wiki |", "|---|---|---|---|---|"]
    lines += [f"| {lang} | {w['chosen']} | {w['mined']} | {w['qids']} | {w.get('kept', 0)} |" for lang, w in stats["wikis"].items()]
    lines += ["", "| file | rows | hi | ta | hi by source | ta by source |", "|---|---|---|---|---|---|"]
    fmt = lambda c: " ".join(f"{k}:{v}" for k, v in sorted(c.items()))
    for stem in sorted(files):
        c = cover(files[stem])
        lines.append(f"| {stem} | {c['n']} | {c['hi']} | {c['ta']} | {fmt(c['by']['hi'])} | {fmt(c['by']['ta'])} |")
    allrows = [r for rows in files.values() for r in rows]
    c = cover(allrows)
    lines.append(f"| **total** | {c['n']} | {c['hi']} | {c['ta']} | {fmt(c['by']['hi'])} | {fmt(c['by']['ta'])} |")
    lines += ["", "Entities are unique by QID across files. `provenance.tsv` lists the citing list titles per QID."]
    (gz / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(out: Path, stats: dict, lists, links, ents) -> dict:
    classes = sorted({c for e in ents.values() for c in e.get("p31", [])})
    class_roots = fetch_class_roots(out, classes)
    files, prov = build_rows(lists, links, ents, class_roots)
    gz = out / "gazetteer_wl"
    gz.mkdir(parents=True, exist_ok=True)
    for old in gz.glob("*.tsv"):
        old.unlink()
    for stem, rows in files.items():
        write_tsv(gz / f"{stem}.tsv", rows)
    with open(gz / "provenance.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("qid\tlists\n")
        for q in sorted(prov):
            f.write(f"{q}\t{' | '.join(t.replace('|', '/') for t in prov[q][:20])}\n")
    stats.update(typed=sum(1 for e in ents.values() if en_label(e) and entity_type(e.get("p31", []), class_roots)[0]),
                 kept=len(prov))
    for lang, w in stats["wikis"].items():
        w["kept"] = sum(1 for titles in prov.values() if any((t.startswith(f"{lang}:") if lang != "en" else t[:3] not in ("ta:", "hi:")) for t in titles))
    write_sources(out, files, stats)
    for stem in sorted(files):
        c = cover(files[stem])
        print(f"build: {stem:22s} {c['n']:7d}  hi {c['hi']:7d}  ta {c['ta']:7d}", file=sys.stderr)
    return stats


def gather(out: Path, wikis: list[str], max_lists: int | None, max_native: int | None, titles: bool = True) -> tuple[list[dict], dict[str, list[str]], dict]:
    """lists (with `ta:` / `hi:` title prefixes for the native wikis), list -> QIDs, per-wiki stats. `titles=False` only reads the
    links (the `links` stage: no SPARQL), so en / ta / hi can be crawled by separate processes at the same time."""
    lists, links, stats = [], {}, {"wikis": {}}
    for lang in wikis:
        chosen = read_lists(out, lang)
        cap = max_lists if lang == "en" else max_native
        tlinks = fetch_links(out, cap, lang=lang)
        pre = "" if lang == "en" else f"{lang}:"
        t2q = fetch_title_qids(out, sorted({t for v in tlinks.values() for t in v}), lang) if titles else {}
        for c in chosen[:cap]:
            if c["title"] in tlinks:
                lists.append({**c, "title": pre + c["title"]})
        for k, v in tlinks.items():
            links[pre + k] = sorted({t2q[t] for t in v if t in t2q})
        stats["wikis"][lang] = {"chosen": len(chosen), "mined": len(tlinks), "qids": len({q for k in tlinks for q in links[pre + k]})}
    return lists, links, stats


def run_all(out: Path, stages: set[str], max_lists: int | None, max_qids: int | None, wikis: list[str], max_native: int | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if "enumerate" in stages:
        for lang in wikis:
            if lang == "en" and os.environ.get("WL_ENUM_API"):
                enumerate_lists(out)
            else:
                enumerate_from_dump(out, lang)
    if "select" in stages:
        for lang in wikis:
            select_lists(out, int(os.environ.get("WL_KEEP_HEAD", "0"))) if lang == "en" else select_native(out, lang)
    if stages == {"links"}:
        gather(out, wikis, max_lists, max_native, titles=False)
        return
    if {"links", "entities", "build"} & stages:
        lists, links, stats = gather(out, wikis, max_lists, max_native)
        stats["all_lists"] = len((out / "all_lists.txt").read_text(encoding="utf-8").splitlines())
        qids = sorted({q for v in links.values() for q in v})
        stats["links"] = len(qids)
        if max_qids:
            qids = qids[:max_qids]
    if "entities" in stages or "build" in stages:
        ents = fetch_entities_two_phase(out, qids)
        stats["entities"] = len(ents)
    if "build" in stages:
        build(out, stats, lists, links, ents)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["enumerate", "select", "links", "entities", "build", "all"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--wikis", default="en,ta,hi", help="comma list, run in this order (the order is the priority)")
    ap.add_argument("--max-lists", type=int, help="only the first N chosen enwiki lists (priority order)")
    ap.add_argument("--max-native", type=int, help="only the first N ta / hi lists each")
    ap.add_argument("--max-qids", type=int, help="only the first N QIDs (smoke)")
    a = ap.parse_args(argv)
    chain = ["enumerate", "select", "links", "entities", "build"]
    stages = set(chain) if a.cmd == "all" else {a.cmd}
    run_all(Path(a.out), stages, a.max_lists, a.max_qids, a.wikis.split(","), a.max_native)


if __name__ == "__main__":
    main()
