"""Licensed proper-noun gazetteer from Wikidata (CC0): persons, places, organisations, brands, works.

    python -m dataset_generation.data.final_v7.gazetteer fetch [OUT_DIR] [--dry] [--only SUBSTR] [--force]
    python -m dataset_generation.data.final_v7.gazetteer stats [OUT_DIR]

`fetch` runs read-only SPARQL queries against the public Wikidata endpoint (one GET per query, sleeping between them, retrying on
429 / timeout with a higher sitelinks threshold) and writes `OUT_DIR/<category>.tsv` with columns
`qid en hi ta sitelinks category country hi_src ta_src`, plus `SOURCES.md` (query text, date, licence, counts). Nothing is published.
The names come from Wikidata, never from us (PS section 9); labels that are common words, shorter than 3 characters or bracketed are
dropped. A missing hi / ta spelling is filled, in this order, from Wikidata's own data only: the label, an alias (`skos:altLabel`), the
hi / ta Wikipedia article title (a sitelink), and for Devanagari the `mr` then `ne` label; `hi_src` / `ta_src` say which
(`label|alias|wiki|mr|ne|`, empty when nothing was found). No transliteration, no model. Loaders (`load`, `slot_values`) read both the
7-column v1 files and the 9-column v2 files and are used by `name_swaps.py` and the generation cells.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import functools
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from shared.paths import FRONTEND_DATA

ENDPOINT = "https://query.wikidata.org/sparql"
UA = "gazetteer-fetch/0.1 (NLP data preparation; read-only SPARQL, no redistribution)"
DEFAULT_DIR = Path("outputs/gazetteer")
COLUMNS = ["qid", "en", "hi", "ta", "sitelinks", "category", "country"]          # the v1 files; the loaders still read them
COLUMNS_V2 = COLUMNS + ["hi_src", "ta_src"]
ENRICH_BATCH = 150
SLEEP = float(os.environ.get("GAZETTEER_SLEEP", "6"))   # seconds between requests; raise it when the endpoint rate-limits (it has asked for 1 / min)

# Wikidata countries (QIDs) for the nationality-ranked person lists: key = column value, (QID, sitelinks ladder).
NATIONS = {
    "india": ("Q668", [40, 80]), "sri_lanka": ("Q854", [8, 20]), "nepal": ("Q837", [5, 12]), "bangladesh": ("Q902", [8, 20]),
    "pakistan": ("Q843", [20, 40]), "china": ("Q148", [30, 60]), "japan": ("Q17", [40, 80]), "south_korea": ("Q884", [20, 40]),
    "indonesia": ("Q252", [10, 25]), "saudi_arabia": ("Q851", [10, 25]), "egypt": ("Q79", [20, 40]), "nigeria": ("Q1033", [15, 30]),
    "kenya": ("Q114", [8, 20]), "south_africa": ("Q258", [25, 50]), "uk": ("Q145", [150, 220]), "us": ("Q30", [100, 140]),
    "canada": ("Q16", [50, 80]), "australia": ("Q408", [50, 80]), "france": ("Q142", [80, 120]), "germany": ("Q183", [80, 120]),
    "italy": ("Q38", [80, 120]), "spain": ("Q29", [60, 100]), "russia": ("Q159", [80, 120]), "brazil": ("Q155", [40, 70]),
    "mexico": ("Q96", [40, 70]),
}

_PREFIX = "PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
_LABELS = """  ?item rdfs:label ?en . FILTER(LANG(?en) = "en")
  OPTIONAL { ?item rdfs:label ?hi . FILTER(LANG(?hi) = "hi") }
  OPTIONAL { ?item rdfs:label ?ta . FILTER(LANG(?ta) = "ta") }"""


def _select(body: str, order: str, limit: int, extra: str = "") -> str:
    """the ranking runs in a sub-select that carries no labels (cheap); the labels are joined for the `limit` survivors only"""
    return (f"{_PREFIX}SELECT ?item ?en ?hi ?ta ?sl {extra} WHERE {{\n  {{ SELECT ?item ?sl {extra} WHERE {{\n{body}\n  ?item wikibase:sitelinks ?sl .\n  }} "
            f"ORDER BY {order} LIMIT {limit} }}\n{_LABELS}\n}}\nORDER BY {order}")


def q_person(qid: str, sl: int, limit: int) -> str:
    return _select(f"  ?item wdt:P31 wd:Q5 ; wdt:P27 wd:{qid} .\n  FILTER(?sl >= {sl})", "DESC(?sl)", limit)


def q_places_pop(types: list[str], country: str | None, min_pop: int, limit: int) -> str:
    c = f"?item wdt:P17 wd:{country} ." if country else ""
    vals = " ".join(f"wd:{t}" for t in types)
    return _select(f"  VALUES ?t {{ {vals} }}\n  ?item wdt:P31 ?t ; wdt:P1082 ?pop . {c}\n  FILTER(?pop >= {min_pop})",
                   "DESC(?pop)", limit, "?pop")


def q_typed(types: list[str], country: str | None, sl: int, limit: int, prop: str = "wdt:P17", exclude_country: str | None = None,
            extra_body: str = "") -> str:
    vals = " ".join(f"wd:{t}" for t in types)
    c = f"?item {prop} wd:{country} ." if country else ""
    if exclude_country:
        c += f"\n  ?item {prop} ?c . FILTER(?c != wd:{exclude_country})"
    return _select(f"  VALUES ?t {{ {vals} }}\n  ?item wdt:P31 ?t . {c} {extra_body}\n  FILTER(?sl >= {sl})", "DESC(?sl)", limit)


def specs() -> list[dict]:
    """Each spec: name (file stem), category, country, limit, queries = [query text per ladder step (low threshold first)]."""
    out = []
    for nation, (qid, ladder) in NATIONS.items():
        out.append({"name": f"person_{nation}", "category": "person", "country": nation, "limit": 150,
                        "queries": [q_person(qid, s, 150) for s in ladder]})
    def add(name, category, country, limit, queries):
        out.append({"name": name, "category": category, "country": country, "limit": limit, "queries": queries})
    add("place_in_cities", "place", "india", 800, [q_places_pop(["Q515", "Q1549591", "Q3957", "Q200250"], "Q668", p, 800) for p in (30000, 100000)])
    add("place_in_states", "place", "india", 80, [q_typed(["Q12443800", "Q467745"], None, 1, 80)])   # state of India + union territory of India (v1 used Q131541, a list article)
    add("place_world_cities", "place", "world", 400, [q_places_pop(["Q515", "Q1549591"], None, p, 400) for p in (1000000, 2000000)])
    add("place_countries", "place", "world", 250, [q_typed(["Q3624078", "Q6256"], None, s, 250) for s in (40, 80)])
    add("place_in_landmarks", "place", "india", 150,
        [q_typed(["Q4022", "Q570116", "Q8502", "Q23397", "Q839954", "Q44539", "Q16560", "Q12280"], "Q668", s, 150) for s in (10, 20)])
    add("org_in_companies", "org", "india", 400,
        [q_typed(["Q4830453", "Q891723", "Q6881511", "Q783794", "Q161726"], "Q668", s, 400) for s in (10, 20)])
    add("org_global", "brand", "world", 400,
        [q_typed(["Q4830453", "Q891723", "Q431289", "Q783794"], None, s, 400, exclude_country="Q668") for s in (60, 90)])
    add("org_in_edu", "org", "india", 200,
        [q_typed(["Q3918", "Q875538", "Q2385804", "Q1664720", "Q15936437"], "Q668", s, 200) for s in (4, 8)])
    add("org_in_gov", "org", "india", 150,
        [q_typed(["Q327333", "Q192350", "Q2659904", "Q11424001", "Q1752346"], "Q668", s, 150) for s in (3, 6)])
    add("org_intl", "org", "world", 100, [q_typed(["Q484652", "Q245065", "Q1127126"], None, s, 100) for s in (40, 70)])
    # space agencies (Q17505024; ISRO and NASA are typed so, not as "government agency") and a ranked world list of government / space agencies
    add("org_in_space", "org", "india", 30, [q_typed(["Q17505024"], "Q668", s, 30) for s in (1, 5)])
    add("org_world_gov", "org", "world", 250,
        [q_typed(["Q327333", "Q17505024", "Q1752939", "Q2659904"], None, s, 250) for s in (60, 100)])
    add("work_in_films", "work", "india", 300,
        [q_typed(["Q11424"], None, s, 300, prop="wdt:P364", extra_body="") for s in (0,)])  # replaced below (language filter)
    out[-1]["queries"] = [_select(f"  VALUES ?lang {{ wd:Q1568 wd:Q5885 }}\n  ?item wdt:P31 wd:Q11424 ; wdt:P364 ?lang .\n  FILTER(?sl >= {s})",
                                  "DESC(?sl)", 300) for s in (8, 14)]
    add("work_global", "work", "world", 100,
        [q_typed(["Q7725634", "Q571", "Q5398426", "Q1004"], None, s, 100, prop="wdt:P31") .replace("?item wdt:P31 ?t .  ", "?item wdt:P31 ?t .")
         for s in (60, 90)])
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# fetching

class Timeout(Exception):
    pass


def run_query(query: str, retries: int = 4) -> list[dict]:
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=75) as r:
                return json.load(r)["results"]["bindings"]
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = min(int(e.headers.get("Retry-After", "30")), 1200) + 5 * attempt
                print(f"    429, sleeping {wait}s", file=sys.stderr)
                time.sleep(wait)
                continue
            if e.code in (500, 502, 503, 504):
                raise Timeout(f"HTTP {e.code}")
            raise
        except (TimeoutError, urllib.error.URLError, json.JSONDecodeError) as e:
            raise Timeout(str(e))
    raise Timeout("429 retries exhausted")


_COMMON: set[str] | None = None


def _common_words() -> tuple[set[str], set[str]]:
    en = {w.strip().lower() for w in (FRONTEND_DATA / "en_words.txt").read_text(encoding="utf-8").splitlines()
          if w.strip() and not w.startswith("#")}
    fw = set()
    for line in (FRONTEND_DATA / "function_words.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and not line.startswith("roman\t"):
            fw.add(line.split("\t")[0].lower())
    return en, fw


def keep_label(en: str, en_words: set[str], fw: set[str]) -> bool:
    if len(en) < 3 or re.search(r"[()\[\]{}<>]", en) or re.fullmatch(r"Q\d+", en) or re.search(r"\d{4,}", en):
        return False
    if en.islower() and en in en_words:                       # a common lower-case word, not a name
        return False
    return not (" " not in en and en.lower() in fw)           # a function word (Hindi / English chat spelling) is dropped


_BRACKET = re.compile(r"[()\[\]]")
_SCRIPT = {"hi": "devanagari", "ta": "tamil"}
SRC_ORDER = {"hi": ("label", "alias", "wiki", "mr", "ne"), "ta": ("label", "alias", "wiki")}


def _usable(text: str, lang: str) -> bool:
    return bool(text) and not _BRACKET.search(text) and script_of(text) == _SCRIPT[lang]


def _strip_disambiguation(title: str) -> str:
    """a Wikipedia article title `Name (disambiguator)` -> `Name` (the title itself, not a new spelling)"""
    return re.sub(r"\s*\([^()]*\)\s*$", "", title).strip()


def pick_spelling(cands: dict[str, list[str]], lang: str, en: str) -> tuple[str, str]:
    """(spelling, source) from `cands` = {source: [texts]}; sources tried in SRC_ORDER[lang]; within a source the text whose word count is
    closest to the English label's (then the shorter, then alphabetical) so the choice is deterministic. ("", "") when nothing fits."""
    n = len(en.split())
    for src in SRC_ORDER[lang]:
        texts = {_strip_disambiguation(t) if src == "wiki" else t.strip() for t in cands.get(src, [])}
        good = sorted((t for t in texts if _usable(t, lang)), key=lambda t: (abs(len(t.split()) - n), len(t), t))
        if good:
            return good[0], src
    return "", ""


def rows_from(bindings: list[dict], spec: dict) -> list[list[str]]:
    """v2 rows: qid en hi ta sitelinks category country hi_src ta_src. The hi / ta labels are taken as `label` when they are in the
    right script and unbracketed; the other sources are filled by `fill_spellings`."""
    en_words, fw = _common_words()
    seen, rows = set(), []
    for b in bindings:
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        en = b["en"]["value"].strip()
        if qid in seen or not keep_label(en, en_words, fw):
            continue
        seen.add(qid)
        hi, ta = (b.get(k, {}).get("value", "").strip() for k in ("hi", "ta"))
        hi_src = "label" if _usable(hi, "hi") else ""
        ta_src = "label" if _usable(ta, "ta") else ""
        rows.append([qid, en, hi if hi_src else "", ta if ta_src else "", b["sl"]["value"], spec["category"], spec["country"], hi_src, ta_src])
    return rows


def q_enrich(qids: list[str]) -> str:
    """aliases, hi / ta Wikipedia article titles and mr / ne labels for the given items (one light VALUES query)"""
    vals = " ".join(f"wd:{q}" for q in qids)
    parts = []
    for lang in ("hi", "ta"):
        parts.append(f'{{ ?item skos:altLabel ?val . FILTER(LANG(?val) = "{lang}") BIND("alias_{lang}" AS ?kind) }}')
        parts.append(f'{{ ?art schema:about ?item ; schema:isPartOf <https://{lang}.wikipedia.org/> ; schema:name ?val . BIND("wiki_{lang}" AS ?kind) }}')
    for lang in ("mr", "ne"):
        parts.append(f'{{ ?item rdfs:label ?val . FILTER(LANG(?val) = "{lang}") BIND("{lang}_hi" AS ?kind) }}')
    return f"{_PREFIX}SELECT ?item ?kind ?val WHERE {{\n  VALUES ?item {{ {vals} }}\n  " + "\n  UNION ".join(parts) + "\n}"


def fill_spellings(rows: list[list[str]], bindings: list[dict]) -> None:
    """fill the empty hi / ta cells of v2 `rows` in place from `q_enrich` bindings (alias / wiki / mr / ne), recording the source"""
    cands: dict[str, dict[tuple[str, str], list[str]]] = {}
    for b in bindings:
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        src, _, lang = b["kind"]["value"].partition("_")
        cands.setdefault(qid, {}).setdefault((lang, src), []).append(b["val"]["value"])
    for r in rows:
        c = cands.get(r[0], {})
        for lang, col in (("hi", 2), ("ta", 3)):
            if r[col]:
                continue
            r[col], r[col + 5] = pick_spelling({src: c.get((lang, src), []) for src in SRC_ORDER[lang]}, lang, r[1])


def enrich(rows: list[list[str]], name: str) -> None:
    """second pass: for the rows still missing a hi or ta spelling, ask for aliases / Wikipedia titles / mr, ne labels in light batches"""
    todo = [r[0] for r in rows if not (r[2] and r[3])]
    bindings: list[dict] = []
    for i in range(0, len(todo), ENRICH_BATCH):
        time.sleep(SLEEP)
        try:
            bindings += run_query(q_enrich(todo[i:i + ENRICH_BATCH]))
        except Timeout as e:
            print(f"{name}: enrich batch {i // ENRICH_BATCH} failed ({e}); those rows keep what they have", file=sys.stderr)
    fill_spellings(rows, bindings)
    print(f"{name}: spellings after enrich: hi {sum(bool(r[2]) for r in rows)}, ta {sum(bool(r[3]) for r in rows)} of {len(rows)}", file=sys.stderr)


def fetch(out_dir: Path, dry: bool = False, only: str | None = None, force: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for spec in specs():
        if only and only not in spec["name"]:
            continue
        path = out_dir / f"{spec['name']}.tsv"
        if dry:
            print(f"# {spec['name']} (limit {spec['limit']})\n{spec['queries'][0]}\n")
            continue
        if path.exists() and not force:
            with open(path, encoding="utf-8") as _fh:
                n = sum(1 for _ in _fh) - 1
            report.append((spec, n, "kept", 0))
            continue
        rows, used, status = [], None, "failed"
        for step, q in enumerate(spec["queries"]):
            time.sleep(SLEEP)
            try:
                bindings = run_query(q)
            except Timeout as e:
                print(f"{spec['name']}: step {step} failed ({e})", file=sys.stderr)
                continue
            rows, used, status = rows_from(bindings, spec), step, "ok"
            print(f"{spec['name']}: {len(rows)} rows (step {step})", file=sys.stderr)
            break
        if status == "ok":
            enrich(rows, spec["name"])
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None, escapechar="\\")
                w.writerow(COLUMNS_V2)
                w.writerows([[c.replace("\t", " ") for c in r] for r in rows])
        report.append((spec, len(rows), status, used))
    if not dry:
        write_sources(out_dir, report)


def write_sources(out_dir: Path, report: list) -> None:
    lines = ["# Gazetteer sources", "",
             (f"Fetched {dt.date.today().isoformat()} from the Wikidata Query Service ({ENDPOINT}), read-only GET queries. Licence: Wikidata "
             "structured data is CC0 1.0. GeoNames is not used. Labels filtered: en label shorter than 3 characters, bracketed, a "
             "lower-case word in `frontend/data/en_words.txt`, a single-word `function_words.tsv` spelling, or a bare QID. "
             "Rows are in query order: persons / works / organisations by sitelinks (descending), cities by population. "
             "hi / ta spellings: the item's own label, else an alias, else the hi / ta Wikipedia article title (a sitelink), for hi also the mr then "
             "ne label (Devanagari only); `hi_src` / `ta_src` record which. No transliteration. "
             "Rebuild: `python -m dataset_generation.data.final_v7.gazetteer fetch`."), "",
             "| file | status | rows | hi | ta | hi by source | ta by source | threshold step |", "|---|---|---|---|---|---|---|---|"]
    for spec, n, status, step in report:
        hi = ta = 0
        by = {"hi": {}, "ta": {}}
        p = out_dir / f"{spec['name']}.tsv"
        if p.exists():
            for r in load_file(p):
                hi += bool(r["hi"]); ta += bool(r["ta"])
                for lang in by:
                    if r[lang]:
                        by[lang][r[f"{lang}_src"] or "?"] = by[lang].get(r[f"{lang}_src"] or "?", 0) + 1
        fmt = lambda d: " ".join(f"{k}:{v}" for k, v in sorted(d.items()))
        lines.append(f"| {spec['name']} | {status} | {n} | {hi} | {ta} | {fmt(by['hi'])} | {fmt(by['ta'])} | {step} |")
    lines += ["", "## Queries (first threshold step; later steps raise the sitelinks / population threshold after a timeout)", ""]
    for spec in specs():
        lines += [f"### {spec['name']}", "```sparql", spec["queries"][0], "```", ""]
    (out_dir / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------------------
# loaders

def load_file(path: Path) -> list[dict]:
    """rows as dicts with all of COLUMNS_V2: a 7-column v1 file gets empty hi_src / ta_src, extra columns are ignored"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f.read().splitlines()[1:]:
            cells = (line.split("\t") + [""] * len(COLUMNS_V2))[:len(COLUMNS_V2)]
            rows.append(dict(zip(COLUMNS_V2, cells)))
    return rows


def load(gaz_dir: Path | str, prefix: str = "") -> dict[str, list[dict]]:
    """file stem -> rows (best first), for files starting with `prefix`."""
    return {p.stem: load_file(p) for p in sorted(Path(gaz_dir).glob(f"{prefix}*.tsv"))}


ORG_WORLD = ("org_intl", "org_world_gov")       # organisation files outside the `org_in_` prefix that the org group also draws
GROUPS = {"person": "person_", "place": "place_", "org": "org_in_", "brand": "org_global", "work": "work_"}
_LABEL_KEY = {"latin": "en", "devanagari": "hi", "tamil": "ta"}


def script_of(text: str) -> str | None:
    if re.search("[ऀ-ॿ]", text):
        return "devanagari"
    if re.search("[஀-௿]", text):
        return "tamil"
    return "latin" if re.search("[A-Za-z]", text) else None


def group_files(category: str, gaz_dir: Path) -> list[Path]:
    prefix = GROUPS[category]
    extra = ORG_WORLD if category == "org" else ()
    return [p for p in sorted(gaz_dir.glob("*.tsv")) if p.stem.startswith(prefix) or p.stem in extra]


@functools.lru_cache(maxsize=256)
def _rows_cached(path: str, mtime_ns: int) -> tuple[dict, ...]:
    """load_file, read once per (path, mtime): slot_values runs once per brief slot. Callers must not mutate the rows."""
    return tuple(load_file(Path(path)))


def _rows(path: Path) -> tuple[dict, ...]:
    return _rows_cached(str(path), path.stat().st_mtime_ns)


def _is_v1(path: Path) -> bool:
    with open(path, encoding="utf-8") as f:
        return len(f.readline().rstrip("\n").split("\t")) == len(COLUMNS)


def slot_values(category: str, script: str, rng, gaz_dir: Path | str | None = None, top: int | None = 400) -> str:
    """One gazetteer value for a brief slot. category: person | place | org | brand | work (org also draws the world government / space
    agencies and international bodies); script: latin | devanagari | tamil (falls back to the English label when no entry has a native one).
    A folder of v2 (9-column) files: every entry of the category has the same chance; the `top` most popular entries of each file
    of the group (all of them when `top` is None) are pooled and one is drawn uniformly, so a long list is drawn more often than a
    short one. A folder of v1 (7-column) files keeps the v1 draw (a file first, then an entry of it), so the C3 training data
    reproduce. Entries with a label in `script` are preferred; seeded by the caller's rng."""
    gaz_dir = Path(gaz_dir) if gaz_dir else DEFAULT_DIR
    files = group_files(category, gaz_dir)
    if not files:
        raise FileNotFoundError(f"no gazetteer files for {category} in {gaz_dir}")
    key = _LABEL_KEY[script]
    if all(_is_v1(p) for p in files):
        for _ in range(20):
            rows = _rows(rng.choice(files))[:top]
            have = [r for r in rows if r[key]] or list(rows)
            if have:
                r = rng.choice(have)
                return r[key] or r["en"]
        raise ValueError(f"empty gazetteer for {category}")
    pool = [r for p in files for r in _rows(p)[:top]]
    have = [r for r in pool if r[key]] or pool
    if not have:
        raise ValueError(f"empty gazetteer for {category}")
    r = rng.choice(have)
    return r[key] or r["en"]


def stats(out_dir: Path) -> None:
    for name, rows in load(out_dir).items():
        print(f"{name:24s} {len(rows):5d}  hi {sum(bool(r['hi']) for r in rows):5d}  ta {sum(bool(r['ta']) for r in rows):5d}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["fetch", "stats"])
    ap.add_argument("out_dir", nargs="?", default=str(DEFAULT_DIR))
    ap.add_argument("--dry", action="store_true", help="print the first query of every category and exit")
    ap.add_argument("--only", help="only categories whose file stem contains this")
    ap.add_argument("--force", action="store_true", help="refetch files that already exist")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(Path(a.out_dir), a.dry, a.only, a.force)
    else:
        stats(Path(a.out_dir))


if __name__ == "__main__":
    main()
