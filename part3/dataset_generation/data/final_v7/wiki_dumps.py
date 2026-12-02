"""Proper-noun gazetteer from the Wikipedia SQL dumps (no WDQS, no w/api.php): list membership picks and types the entities.

    python -m dataset_generation.data.final_v7.wiki_dumps download [--wikis en ta hi]   # plain GETs of the public dump files, resumable, sha1-checked
    python -m dataset_generation.data.final_v7.wiki_dumps parse                        # SQL dumps -> compact TSVs under outputs/wiki_dumps/parsed
    python -m dataset_generation.data.final_v7.wiki_dumps links [--tier3]              # list pages -> linked ns-0 articles
    python -m dataset_generation.data.final_v7.wiki_dumps classify                     # type, India, labels (rules in this file)
    python -m dataset_generation.data.final_v7.wiki_dumps write [--tier3]              # outputs/wiki_lists/gazetteer_wd/*.tsv + SOURCES.md
    python -m dataset_generation.data.final_v7.wiki_dumps all

Only plain GET downloads from dumps.wikimedia.org (at most 2 connections, generic User-Agent, `curl -C -`). Nothing is sent to
query.wikidata.org or any api.php. The list pages (from `wiki_lists.py`) choose and type the entities (CC BY-SA 4.0); the values
are article titles, hi / ta from the langlinks (or the ta / hi article itself). No transliteration, no model (PS section 9).
Output files are the 9-column gazetteer v2 format `qid en hi ta sitelinks category country hi_src ta_src`.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import shutil
from sys import intern
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WIKIS = ("en", "ta", "hi")
TABLES = ("page", "page_props", "langlinks", "pagelinks", "linktarget", "redirect")
HOST = "https://dumps.wikimedia.org"
UA = "Mozilla/5.0 (compatible; dump-fetch/1.0)"
OUT = Path("outputs/wiki_dumps")
LISTS = Path("outputs/wiki_lists")
GAZ_OUT = LISTS / "gazetteer_wd"
COLUMNS_V2 = ["qid", "en", "hi", "ta", "sitelinks", "category", "country", "hi_src", "ta_src"]
MAX_CONN = 2


def raw_dir(out: Path = OUT) -> Path:
    return out / "raw"


def dump_path(wiki: str, table: str, out: Path = OUT) -> Path:
    return raw_dir(out) / f"{wiki}wiki-latest-{table}.sql.gz"


# ---------------------------------------------------------------------------------------------------------------------------
# 1. download

def _curl(args: list[str]) -> bytes:
    return subprocess.run(["curl", "-sSfL", "-A", UA, *args], check=True, capture_output=True).stdout


def read_sums(wiki: str, algo: str = "sha1") -> tuple[str, dict[str, str]]:
    """-> (dump date, {table: hex digest}) from `<wiki>wiki-latest-<algo>sums.txt` (its names carry the dump date, not `latest`)"""
    text = _curl([f"{HOST}/{wiki}wiki/latest/{wiki}wiki-latest-{algo}sums.txt"]).decode()
    sums, date = {}, ""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        m = re.fullmatch(rf"{wiki}wiki-(\d{{8}})-([a-z_]+)\.sql\.gz", parts[1])
        if m and m.group(2) in TABLES:
            date = m.group(1)
            sums[m.group(2)] = parts[0]
    return date, sums


def file_digest(path: Path, algo: str = "sha1") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def remote_size(url: str) -> int:
    head = _curl(["-I", url]).decode().lower()
    m = re.search(r"content-length:\s*(\d+)", head)
    return int(m.group(1)) if m else 0


MIRROR = "https://ftp.acc.umu.se/mirror/wikimedia.org/dumps"      # listed official mirror (Umea University); same files, ~5x faster
MIRROR_HOST = "ftp.acc.umu.se"


def source_url(wiki: str, table: str, date: str, mirror: bool) -> str:
    if mirror:
        return f"{MIRROR}/{wiki}wiki/{date}/{wiki}wiki-{date}-{table}.sql.gz"
    return f"{HOST}/{wiki}wiki/latest/{wiki}wiki-latest-{table}.sql.gz"


def fetch_one(wiki: str, table: str, out: Path, sums: dict[str, str], date: str, mirror: bool) -> str:
    final = dump_path(wiki, table, out)
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists() and file_digest(final) == sums[table]:
        return f"{final.name} ok (cached)"
    part = final.with_suffix(final.suffix + ".part")
    for use_mirror in ([True, False] if mirror else [False]):
        url = source_url(wiki, table, date, use_mirror)
        for attempt in range(6):
            r = subprocess.run(["curl", "-sSfL", "-C", "-", "-A", UA, "--retry", "3", "-o", str(part), url], capture_output=True)
            if r.returncode in (0, 33):                  # 33: range not satisfiable = the .part is complete (the checksum decides)
                break
            if r.returncode == 22 and use_mirror:        # 404 on the mirror: fall back to the official host
                break
            time.sleep(10 * (attempt + 1))
        if part.exists() and file_digest(part) == sums[table]:
            part.rename(final)
            return f"{final.name} ok ({'mirror' if use_mirror else 'official'})"
        if part.exists() and use_mirror:
            part.unlink()
    raise RuntimeError(f"{final.name}: checksum or download failed")


def download(out: Path, wikis=WIKIS, mirror_wikis=("en", "ta")) -> None:
    """The mirror carries the 2026-11-01 dumps (en, ta); hi (2026-12-01) is not mirrored yet, so it comes from the official host.
    Two connections per host; the two hosts run side by side. Every file is checked against the official sha1sums."""
    jobs, meta = [], {}
    for w in wikis:
        date, sums = read_sums(w)
        meta[w] = {"date": date, "sha1": sums}
        for t in TABLES:
            jobs.append((w, t, sums, date, w in mirror_wikis))
    sizes = {(j[0], j[1]): remote_size(f"{HOST}/{j[0]}wiki/latest/{j[0]}wiki-latest-{j[1]}.sql.gz") for j in jobs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "dumps.json").write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
    print(f"download: {len(jobs)} files, {sum(sizes.values()) / 1e9:.1f} GB ({MAX_CONN} connections per host: {MIRROR_HOST} for "
          f"{', '.join(mirror_wikis)}, dumps.wikimedia.org for the rest); dump dates " + ", ".join(f"{w}={m['date']}" for w, m in meta.items()),
          file=sys.stderr, flush=True)
    t0 = time.time()
    def run(group):
        with ThreadPoolExecutor(MAX_CONN) as pool:
            for msg in pool.map(lambda j: fetch_one(j[0], j[1], out, j[2], j[3], j[4]), sorted(group, key=lambda j: -sizes[j[0], j[1]])):
                print(f"  {msg}  [{(time.time() - t0) / 60:.1f} min]", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(2) as hosts:
        list(hosts.map(run, ([j for j in jobs if j[4]], [j for j in jobs if not j[4]])))
    print("download: done", file=sys.stderr)


# ---------------------------------------------------------------------------------------------------------------------------
# 2. parse: stream the gz dumps; MySQL `INSERT INTO t VALUES (..),(..);` lines; strings are '...' with \' \\ escapes

PARSED = "parsed"
STR = rb"'((?:[^'\\]|\\.)*)'"
_ESC = re.compile(rb"\\(.)", re.S)
_ESC_MAP = {110: 10, 114: 13, 116: 9, 48: 0, 90: 26, 98: 8}
EXPECTED_COLUMNS = {      # the leading column order each parser relies on (checked against the dump's own CREATE TABLE)
    "page": ["page_id", "page_namespace", "page_title", "page_is_redirect"],
    "page_props": ["pp_page", "pp_propname", "pp_value"],
    "langlinks": ["ll_from", "ll_lang", "ll_title"],
    "pagelinks": ["pl_from", "pl_from_namespace", "pl_target_id"],
    "linktarget": ["lt_id", "lt_namespace", "lt_title"],
    "redirect": ["rd_from", "rd_namespace", "rd_title", "rd_interwiki"],
}


def unescape(raw: bytes) -> str:
    """a MySQL string body (bytes, escapes still in) -> str"""
    if b"\\" in raw:
        raw = _ESC.sub(lambda m: bytes([_ESC_MAP.get(m.group(1)[0], m.group(1)[0])]), raw)
    return raw.decode("utf-8", "replace")


def open_stream(path: Path):
    """-> Popen whose stdout is the decompressed SQL (pigz if installed, else gzip)"""
    tool = "pigz" if shutil.which("pigz") else "gzip"
    return subprocess.Popen([tool, "-dc", str(path)], stdout=subprocess.PIPE, bufsize=1 << 24)


def table_columns(path: Path) -> list[str]:
    """column names, in order, from the CREATE TABLE header of a dump"""
    p = open_stream(path)
    cols, started = [], False
    for line in p.stdout:
        if line.startswith(b"INSERT"):
            break
        if line.startswith(b"CREATE TABLE"):
            started = True
        elif started:
            m = re.match(rb"\s+`(\w+)`", line)
            if m:
                cols.append(m.group(1).decode())
            elif line.startswith((b")", b"  PRIMARY", b"  KEY", b"  UNIQUE")):
                break
    p.kill()
    p.wait()
    return cols


def check_columns(path: Path, table: str) -> list[str]:
    cols = table_columns(path)
    want = EXPECTED_COLUMNS[table]
    if cols[:len(want)] != want:
        raise RuntimeError(f"{path.name}: columns {cols} do not start with {want}; fix the parser before trusting it")
    return cols


def inserts(path: Path):
    """the row lines (bytes) of a dump: either one long `INSERT INTO t VALUES (..),(..);` line (old format) or `INSERT ... VALUES` followed
    by one `(..),` line per row (current format)"""
    p = open_stream(path)
    for line in p.stdout:
        if line.startswith((b"INSERT INTO", b"(")):
            yield line
    p.stdout.close()
    if p.wait() != 0:
        raise RuntimeError(f"{path}: decompression failed")


def clean(s: str) -> str:
    return s.replace("\t", " ").replace("\n", " ").replace("\r", " ")


def pdir(out: Path) -> Path:
    d = out / PARSED
    d.mkdir(parents=True, exist_ok=True)
    return d


def parse_page(wiki: str, out: Path) -> int:
    """ns-0 pages: `id <tab> is_redirect <tab> title` (underscores kept)"""
    src = dump_path(wiki, "page", out)
    check_columns(src, "page")
    rx = re.compile(rb"\((\d+),0," + STR + rb",([01]),")
    n = 0
    tmp = pdir(out) / f"{wiki}_page.tsv.part"
    with open(tmp, "w", encoding="utf-8") as f:
        for line in inserts(src):
            for m in rx.finditer(line):
                f.write(f"{m.group(1).decode()}\t{m.group(3).decode()}\t{clean(unescape(m.group(2)))}\n")
                n += 1
    os.replace(tmp, pdir(out) / f"{wiki}_page.tsv")
    return n


def parse_redirect(wiki: str, out: Path) -> int:
    """redirects to a local ns-0 title: `from_id <tab> target_title`"""
    src = dump_path(wiki, "redirect", out)
    check_columns(src, "redirect")
    rx = re.compile(rb"\((\d+),0," + STR + rb",(?:NULL|''),")
    n = 0
    tmp = pdir(out) / f"{wiki}_redirect.tsv.part"
    with open(tmp, "w", encoding="utf-8") as f:
        for line in inserts(src):
            for m in rx.finditer(line):
                f.write(f"{m.group(1).decode()}\t{clean(unescape(m.group(2)))}\n")
                n += 1
    os.replace(tmp, pdir(out) / f"{wiki}_redirect.tsv")
    return n


def _grouped(src: Path, rx, update, new, row) -> int:
    """rows come in primary-key order, so a page is complete once the ids have moved on; `update(entry, match)` folds a row in"""
    cur: dict[int, list] = {}
    n, last = 0, 0
    tmp = pdir(src.parent.parent) / (src.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        def flush(upto):
            nonlocal n
            for k in [k for k in cur if upto is None or k < upto]:
                f.write(row(k, cur.pop(k)))
                n += 1
        for line in inserts(src):
            for m in rx.finditer(line):
                pid = int(m.group(1))
                if pid > last + 100000:
                    flush(pid - 100000)
                    last = pid
                update(cur.setdefault(pid, new()), m)
        flush(None)
    return n, tmp


def parse_props(wiki: str, out: Path) -> int:
    """`id <tab> qid <tab> shortdesc <tab> disambiguation(0/1)` for every page that has a wikibase_item, a short description or the flag"""
    src = dump_path(wiki, "page_props", out)
    check_columns(src, "page_props")
    rx = re.compile(rb"\((\d+),'(wikibase_item|wikibase-shortdesc|disambiguation)'," + STR + rb",")

    def update(e, m):
        prop = m.group(2)
        if prop == b"wikibase_item":
            e[0] = unescape(m.group(3))
        elif prop == b"wikibase-shortdesc":
            e[1] = unescape(m.group(3))
        else:
            e[2] = 1
    n, tmp = _grouped(src, rx, update, lambda: ["", "", 0], lambda k, e: f"{k}\t{e[0]}\t{clean(e[1])}\t{e[2]}\n")
    os.replace(tmp, pdir(out) / f"{wiki}_props.tsv")
    return n


def parse_langlinks(wiki: str, out: Path) -> int:
    """en: `id <tab> n_langlinks <tab> hi_title <tab> ta_title`; ta / hi: `id <tab> n <tab> en_title <tab> ` (the en article)"""
    src = dump_path(wiki, "langlinks", out)
    check_columns(src, "langlinks")
    rx = re.compile(rb"\((\d+),'([A-Za-z0-9-]+)'," + STR + rb"\)")
    want = (b"hi", b"ta") if wiki == "en" else (b"en",)

    def update(e, m):
        e[0] += 1
        lang = m.group(2)
        if lang in want:
            e[1 if lang in (b"hi", b"en") else 2] = unescape(m.group(3))
    n, tmp = _grouped(src, rx, update, lambda: [0, "", ""], lambda k, e: f"{k}\t{e[0]}\t{clean(e[1])}\t{clean(e[2])}\n")
    os.replace(tmp, pdir(out) / f"{wiki}_langlinks.tsv")
    return n


PARSERS = {"page": parse_page, "redirect": parse_redirect, "props": parse_props, "langlinks": parse_langlinks}


def _run_parser(kind: str, wiki: str, out: Path) -> int:
    return PARSERS[kind](wiki, out)


PLFILTER_C = r"""
/* reads a pagelinks SQL dump on stdin; prints `from<TAB>target_id` for every `(from,ns,target)` row whose `from` is in the id file */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#define NBITS (1ULL << 28)
static uint8_t bm[NBITS >> 3];
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "r"); unsigned long long id;
    if (!f) return 2;
    while (fscanf(f, "%llu", &id) == 1) if (id < NBITS) bm[id >> 3] |= 1 << (id & 7);
    fclose(f);
    static unsigned char buf[1 << 22];
    int state = 0; unsigned long long a = 0, c = 0; size_t n;
    while ((n = fread(buf, 1, sizeof buf, stdin)) > 0) {
        for (size_t i = 0; i < n; i++) {
            unsigned char ch = buf[i];
            switch (state) {
            case 0: if (ch == '(') { state = 1; a = 0; } break;
            case 1: if (ch >= '0' && ch <= '9') a = a * 10 + (ch - '0'); else if (ch == ',') state = 2; else state = 0; break;
            case 2: if (ch >= '0' && ch <= '9') ; else if (ch == ',') { state = 3; c = 0; } else state = 0; break;
            case 3: if (ch >= '0' && ch <= '9') c = c * 10 + (ch - '0');
                    else { if (ch == ')' && a < NBITS && (bm[a >> 3] >> (a & 7) & 1)) printf("%llu\t%llu\n", a, c); state = 0; if (ch == '(') { state = 1; a = 0; } }
                    break;
            }
        }
    }
    return 0;
}
"""


def build_plfilter(out: Path) -> Path:
    exe = out / "bin" / "plfilter"
    if not exe.exists():
        exe.parent.mkdir(parents=True, exist_ok=True)
        src = exe.with_suffix(".c")
        src.write_text(PLFILTER_C, encoding="utf-8")
        subprocess.run(["gcc", "-O2", "-o", str(exe), str(src)], check=True)
    return exe


def pagelinks_pairs(wiki: str, ids: set[int], out: Path, tag: str = "pl") -> Path:
    """`from_id <tab> linktarget_id` for every pagelinks row whose source page is in `ids` (one streaming pass, C filter)"""
    dest = pdir(out) / f"{wiki}_{tag}_pairs.tsv"
    if dest.exists():
        return dest
    src = dump_path(wiki, "pagelinks", out)
    check_columns(src, "pagelinks")            # (pl_from, pl_from_namespace, pl_target_id): the filter reads the 1st and 3rd integers
    idfile = pdir(out) / f"{wiki}_{tag}_ids.txt"
    idfile.write_text("\n".join(map(str, sorted(ids))) + "\n")
    exe = build_plfilter(out)
    tmp = dest.with_suffix(".part")
    with open(tmp, "wb") as f:
        dec = open_stream(src)
        r = subprocess.run([str(exe), str(idfile)], stdin=dec.stdout, stdout=f)
        dec.stdout.close()
        if r.returncode or dec.wait():
            raise RuntimeError(f"pagelinks filter failed for {wiki}")
    os.replace(tmp, dest)
    return dest


def linktarget_titles(wiki: str, need: set[int], out: Path) -> dict[int, str]:
    """{lt_id: title} for the wanted ids, namespace 0 only (a pagelinks row carries a linktarget id, not a title)"""
    src = dump_path(wiki, "linktarget", out)
    check_columns(src, "linktarget")
    rx = re.compile(rb"\((\d+),0," + STR + rb"\)")
    res: dict[int, str] = {}
    for line in inserts(src):
        for m in rx.finditer(line):
            i = int(m.group(1))
            if i in need:
                res[i] = clean(unescape(m.group(2)))
    return res


def page_index(wiki: str, titles: set[str], out: Path) -> dict[str, tuple[int, int]]:
    """{title: (page_id, is_redirect)} for the wanted ns-0 titles (underscore form)"""
    res = {}
    with open(pdir(out) / f"{wiki}_page.tsv", encoding="utf-8") as f:
        for line in f:
            pid, red, title = line.rstrip("\n").split("\t", 2)
            if title in titles:
                res[title] = (int(pid), int(red))
    return res


def redirect_targets(wiki: str, ids: set[int], out: Path) -> dict[int, str]:
    res = {}
    with open(pdir(out) / f"{wiki}_redirect.tsv", encoding="utf-8") as f:
        for line in f:
            i, t = line.rstrip("\n").split("\t", 1)
            if int(i) in ids:
                res[int(i)] = t
    return res


def resolve_titles(wiki: str, titles: set[str], out: Path, hops: int = 2) -> dict[str, tuple[int, str]]:
    """{title: (page_id, final_title)} following redirects (up to `hops`) to a real page; titles that do not resolve are absent"""
    idx = page_index(wiki, titles, out)
    done = {t: (pid, t) for t, (pid, red) in idx.items() if not red}
    pending = {t: pid for t, (pid, red) in idx.items() if red}
    for _ in range(hops):
        if not pending:
            break
        tg = redirect_targets(wiki, set(pending.values()), out)
        idx2 = page_index(wiki, set(tg.values()), out)
        nxt = {}
        for t, pid in pending.items():
            tt = tg.get(pid)
            if tt in idx2:
                tid, red = idx2[tt]
                if red:
                    nxt[t] = tid
                else:
                    done[t] = (tid, tt)
        pending = nxt
    return done


def _list_rows(wiki: str, lists_dir: Path):
    from dataset_generation.data.final_v7.wiki_lists import read_lists
    return read_lists(lists_dir, wiki)


def build_edges(wiki: str, out: Path, lists_dir: Path = LISTS) -> Path:
    """list pages -> the ns-0 articles they link to, redirects resolved, mapped to an enwiki page id:
    `en_id <tab> wiki <tab> list_title <tab> rule <tab> tier <tab> india <tab> native_title`  (native_title = the ta / hi article; empty for en)"""
    dest = pdir(out) / f"edges_{wiki}.tsv"
    if dest.exists():
        return dest
    lists = _list_rows(wiki, lists_dir)
    lt = {l["title"].replace(" ", "_"): l for l in lists}
    got = resolve_titles(wiki, set(lt), out)       # many "List of ..." titles are redirects to the real page, which holds the links
    id2lists = collections.defaultdict(list)
    for t, (pid, _) in got.items():
        id2lists[pid].append(lt[t])
    print(f"links {wiki}: {len(got)} of {len(lists)} list pages found in the dump", file=sys.stderr, flush=True)
    pairs = pagelinks_pairs(wiki, set(id2lists), out)
    edges = collections.defaultdict(set)         # list id -> linktarget ids
    with open(pairs, encoding="utf-8") as f:
        for line in f:
            a, c = line.split("\t")
            edges[int(a)].add(int(c))
    need = set().union(*edges.values()) if edges else set()
    print(f"links {wiki}: {sum(map(len, edges.values()))} list links, {len(need)} distinct targets", file=sys.stderr, flush=True)
    ltt = linktarget_titles(wiki, need, out)
    res = resolve_titles(wiki, set(ltt.values()), out)
    if wiki == "en":
        native = {}
    else:       # ta / hi article -> its enwiki article (the langlinks `en` title), then the enwiki page (redirects resolved)
        ids = {pid for pid, _ in res.values()}
        en_title = {}
        with open(pdir(out) / f"{wiki}_langlinks.tsv", encoding="utf-8") as f:
            for line in f:
                i, _, t, _ = line.rstrip("\n").split("\t")
                if t and int(i) in ids:
                    en_title[int(i)] = t.replace(" ", "_")
        en_res = resolve_titles("en", set(en_title.values()), out)
        native = {pid: en_res[t] for pid, t in en_title.items() if t in en_res}
    n = 0
    with open(dest.with_suffix(".part"), "w", encoding="utf-8") as f:
        for lid, targets in edges.items():
          for l in id2lists[lid]:
            seen = set()
            for tid in sorted(targets):
                t = ltt.get(tid)
                if t not in res:
                    continue
                pid, ftitle = res[t]
                if wiki == "en":
                    en_id, nat = pid, ""
                elif pid in native:
                    en_id, nat = native[pid][0], ftitle.replace("_", " ")
                else:
                    continue
                if (en_id in seen) or en_id == lid:
                    continue
                seen.add(en_id)
                f.write(f"{en_id}\t{wiki}\t{l['title']}\t{l['rule']}\t{l['tier']}\t{l['india']}\t{nat}\n")
                n += 1
    os.replace(dest.with_suffix(".part"), dest)
    print(f"links {wiki}: {n} (list, article) edges", file=sys.stderr, flush=True)
    return dest


FOREIGN_SEEDS = ("List of sovereign states", "List of adjectivals and demonyms for countries and nations",
                 "List of states and territories of the United States", "Provinces and territories of Canada",
                 "States and territories of Australia", "List of countries and dependencies by population")


def build_foreign(out: Path) -> Path:
    """Foreign country names and demonyms taken from the dump itself: the articles linked from the enwiki pages in FOREIGN_SEEDS, kept when
    their short description says country / state / province / territory / dependency (names) or when the title is `X people` (demonym X)."""
    dest = pdir(out) / "foreign_names.txt"
    if dest.exists():
        return dest
    got = resolve_titles("en", {t.replace(" ", "_") for t in FOREIGN_SEEDS}, out)
    ids = {pid for pid, _ in got.values()}
    pairs = pagelinks_pairs("en", ids, out, tag="foreign")
    need = {int(l.split("\t")[1]) for l in open(pairs, encoding="utf-8") if l.strip()}
    titles = set(linktarget_titles("en", need, out).values())
    res = resolve_titles("en", titles, out)
    pid_of = {t: pid for t, (pid, _) in res.items()}
    props = load_by_id(pdir(out) / "en_props.tsv", set(pid_of.values()))
    place_desc = re.compile(r"\b(?:country|nation|state|territory|province|dependency|republic|kingdom|sovereign|emirate|sultanate)\b", re.I)
    names = set()
    for t, pid in pid_of.items():
        name = _PAREN_END.sub("", t.replace("_", " ")).strip()
        desc = props.get(pid, ["", ""])[1]
        if name.endswith(" people") and len(name) > 11:
            names.add(name[:-len(" people")])
        elif place_desc.search(desc) and not re.search(r"\b(?:list|history|politics|demographics|geography|economy|culture)\b", name, re.I):
            names.add(name)
    names = {n for n in names if len(n) >= 4 and not re.search(r"\d|India|Tamil|Hindi", n)}
    dest.write_text("\n".join(sorted(names)) + "\n", encoding="utf-8")
    print(f"foreign names: {len(names)} from {len(got)} seed pages, {len(titles)} linked titles", file=sys.stderr)
    return dest


def parse_all(out: Path, wikis=WIKIS, workers: int = 6) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = [(k, w) for w in wikis for k in PARSERS if not (pdir(out) / f"{w}_{k}.tsv").exists()]
    jobs.sort(key=lambda j: (j[1] != "en", j[0]))
    print(f"parse: {len(jobs)} jobs", file=sys.stderr, flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(_run_parser, k, w, out): (k, w) for k, w in jobs}
        for fu in as_completed(futs):
            print(f"  {futs[fu][1]} {futs[fu][0]}: {fu.result()} rows [{(time.time() - t0) / 60:.1f} min]", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------------------------------------
# 4. classify: the enwiki short description (`wikibase-shortdesc`) types an entity; list membership only confirms it

def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


OCC = _w("""actor actress singer politician cricketer footballer player writer author poet novelist director producer composer musician rapper
dancer comedian journalist businessman businesswoman entrepreneur scientist physicist chemist mathematician economist historian philosopher
lawyer judge activist saint monk king queen emperor prince princess minister president governor diplomat general officer soldier astronaut
engineer physician surgeon doctor professor teacher painter sculptor photographer architect chef model businessperson athlete wrestler
boxer sprinter swimmer runner golfer cyclist jockey coach manager referee umpire screenwriter lyricist playwright critic editor
cinematographer artist designer guru yogi sage revolutionary reformer philanthropist industrialist banker investor billionaire executive
pilot explorer inventor bureaucrat youtuber streamer influencer presenter anchor personality songwriter vocalist guitarist pianist
violinist drummer instrumentalist conductor cartoonist illustrator animator choreographer sportsperson sportswoman sportsman
shooter archer weightlifter gymnast mayor commissioner chairman chairperson secretary leader nominee spy mystic preacher missionary
theologian linguist anthropologist sociologist psychologist biologist botanist zoologist geologist astronomer statistician pharmacist
nurse dentist veterinarian scholar academic educator lecturer sheikh nawab maharaja maharani raja rani zamindar sultan caliph pharaoh
tsar chancellor senator congressman congresswoman legislator lawmaker mla mp trader merchant farmer sailor navigator captain admiral
commander marshal colonel lieutenant brigadier sergeant constable detective cosmonaut climber mountaineer skier skater snowboarder
fencer rower bowler batter batsman goalkeeper striker midfielder defender forward quarterback pitcher catcher trainer stuntman
impersonator magician mime clown dj""")
PLACE = _w("""village town city district taluk taluka tehsil neighbourhood neighborhood locality suburb station airport river temple mall road
highway street state territory country capital municipality ward hamlet block mandal subdistrict division region province county island
mountain hill lake dam fort palace stadium park bridge beach port harbour harbor metropolis colony area settlement commune prefecture
canton peninsula valley desert forest sanctuary museum church mosque cathedral gurdwara monastery shrine reserve waterfall canal
junction terminal tunnel avenue square plaza market bazaar bazar township panchayat cantonment borough parish arrondissement oblast
voivodeship governorate emirate sultanate kingdom empire republic dependency archipelago cape bay gulf strait sea ocean glacier cave
cliff plateau plain range massif volcano pass spring ghat ghats dargah megacity conurbation""")
ORG_CO = _w("""company corporation bank airline conglomerate firm retailer manufacturer startup chain publisher studio label enterprise
broadcaster channel newspaper magazine network multinational supermarket hypermarket restaurant cooperative partnership subsidiary
holding fintech shipper carrier railway railroad operator bookmaker brewery distillery winery bakery automaker carmaker dairy""")
ORG_BODY = _w("""agency party university college hospital team club organisation organization institute school association federation council
commission ministry department authority board foundation society union league charity trust bureau court parliament army navy
force police regiment academy seminary institution committee assembly legislature secretariat directorate corps battalion
government administration militia movement alliance coalition front congress syndicate guild fraternity band group
orchestra choir ensemble troupe""")
BRANDS = _w("brand marque trademark")
PRODUCT = _w("""car motorcycle scooter smartphone phone app application software website drug medication medicine console laptop browser
service product model beverage chocolate cryptocurrency tractor truck bus tablet processor chip
engine drink beer whisky whiskey rum vodka cosmetic perfume fragrance cigarette toy
vehicle suv sedan hatchback automobile moped bicycle smartwatch camera os framework portal marketplace""")
CONTAINER = _w("group series collection chain network system complex set list cluster line family franchise range")
WORK = _w("""film movie series album song single novel book game sitcom serial anime manga play poem anthology soundtrack musical opera
documentary comic comics miniseries show telenovela trilogy epic scripture treatise biography autobiography memoir drama
short ep mixtape cartoon sequel prequel remake webseries webcomic podcast""")
PEOPLE_ROLE = _w("minister president governor secretary chief speaker leader head member commissioner director chairman king queen mayor judge justice general chancellor")
_HEAD_CUT = re.compile(r"\s+(?:in|of|from|at|for|by|on|with|near|that|which|whose|who|known|based|headquartered|founded|established|operating|"
                       r"located|between|within|under|during|featuring|starring|owned|run|formerly|part|into|to|about|as|over|among|through|"
                       r"across|using|used|whereby|than|after|before|against|toward|towards)\s|,|;|\s[–—-]\s|\s\(")
# a description that defines a KIND of thing ("Type of ...", "Form of ...") describes a common noun, not a name
_KIND = re.compile(r"^(?:A |An |The )?(?:Type|Form|Kind|Style|Genre|Class|Category|Method|Practice|Process|Concept|Term|Study|Branch|Field|Technique|"
                   r"Variety|Sort|Means|Way|Idea|Theory|Act|Tradition|Principle|Doctrine|Phenomenon|Subgenre|Family|Group of (?:animals|plants|people)|"
                   r"Compulsory|Voluntary)\b", re.I)
_KIND_GROUP = frozenset("ethnic tribal caste religious indigenous social linguistic racial cultural minority".split())
_PUBLIC_SERVICE = frozenset("police fire civil public postal military revenue forest medical health administrative foreign ambulance emergency "
                            "defence defense government civic municipal firefighting rescue enforcement security intelligence".split())
_FOOD_DRINK = frozenset("beverage drink beer whisky whiskey rum vodka chocolate".split())
_GENERIC_OF = frozenset("product service model application process system drink".split())
_SING_S = frozenset("series news chess bus business congress mass class glass canvas gas atlas lotus bias focus analysis basis".split())
_PAREN = re.compile(r"\([^)]*\)")
_PERSON_PAREN = re.compile(r"\((?:born|died|b\.|d\.|c\.)\s*\d|\(\d{3,4}\s*[–-]\s*(?:\d{3,4})?\)|\bborn \d{4}\b")


def classify_desc(desc: str) -> tuple[str, str] | None:
    """(class, sub) from a short description: class person | place | org | product | work; sub = company | body (org),
    brand | product (product), "" otherwise. The head noun is the last word before the first `in / of / from / by ...` or comma."""
    if not desc or _KIND.search(desc):
        return None
    m = _HEAD_CUT.search(desc)
    head = _PAREN.sub(" ", desc[:m.start()] if m else desc)
    cut_of = bool(m and m.group(0).strip().startswith("of"))
    words = re.findall(r"[a-z]+", head.lower())
    paren_person = bool(_PERSON_PAREN.search(desc))
    if not words:
        return ("person", "") if paren_person else None
    last = words[-1]
    if last.endswith("s") and not last.endswith(("ss", "us", "is")) and last not in _SING_S:
        return None                                      # a plural head noun ("Roadside restaurants ...") is a class, not one thing
    if cut_of and last in _GENERIC_OF:
        return None                                      # "Product of an integer with itself", "Service of the National ...": a definition
    if cut_of and last in CONTAINER:                     # "Group of seven Hindu temples", "Chain of supermarkets": the thing it holds
        return classify_desc(desc[m.end():])
    if last == "group" and len(words) > 1 and words[-2] in _KIND_GROUP:
        return None                                      # "Ethnic group": people, not an organisation
    if last == "service" and any(w in _PUBLIC_SERVICE for w in words):
        return "org", "body"                             # "Indian police service", "Fire service": a government body, not a product
    if last in _FOOD_DRINK and not re.search(r"\bbrands?\b|\bmarque\b", desc, re.I):
        return None                                      # a kind of drink ("Alcoholic beverage of Naga origin"), not a brand
    for w in (last,):
        if w in OCC:
            if cut_of and w in PEOPLE_ROLE and not paren_person:
                return None                              # "Minister of Home Affairs": a post, not a person
            return "person", ""
        if w in PLACE:
            return "place", ""
        if w in BRANDS:
            return "product", "brand"
        if w in ORG_CO:
            return "org", "company"
        if w in ORG_BODY:
            return "org", "body"
        if w in WORK:
            return "work", ""
        if w in PRODUCT:
            return "product", "product"
    return ("person", "") if paren_person else None


INDIA_STATES = ("Andhra Pradesh|Arunachal Pradesh|Assam|Bihar|Chhattisgarh|Goa|Gujarat|Haryana|Himachal Pradesh|Jharkhand|Karnataka|Kerala|"
                "Madhya Pradesh|Maharashtra|Manipur|Meghalaya|Mizoram|Nagaland|Odisha|Orissa|Punjab|Rajasthan|Sikkim|Tamil Nadu|Telangana|Tripura|"
                "Uttar Pradesh|Uttarakhand|West Bengal|Andaman and Nicobar|Chandigarh|Dadra and Nagar Haveli|Daman and Diu|Delhi|Jammu (?:and|&) Kashmir|"
                "Ladakh|Lakshadweep|Puducherry|Pondicherry")
INDIA_CITIES = ("Mumbai|Bombay|Chennai|Madras|Kolkata|Calcutta|Bengaluru|Bangalore|Hyderabad|Pune|Ahmedabad|Jaipur|Lucknow|Kanpur|Nagpur|Indore|"
                "Bhopal|Patna|Vadodara|Surat|Coimbatore|Madurai|Kochi|Cochin|Thiruvananthapuram|Trivandrum|Visakhapatnam|Guwahati|Bhubaneswar|"
                "Mysuru|Mysore|Tiruchirappalli|Trichy|Salem|Vijayawada|Noida|Gurgaon|Gurugram|Ranchi|Amritsar|Varanasi|Agra|Ludhiana|Nashik|"
                "Thane|Faridabad|Meerut|Rajkot|Kozhikode|Calicut|Thrissur|Tirunelveli|Erode|Vellore|Thanjavur|Tiruppur|Hosur|Jodhpur|Udaipur|Raipur")
INDIA_DESC = re.compile(r"\b(?:(?<!West )India|(?<!West )Indian(?! Ocean)|Indians|Tamil|Hindi|Bollywood|Kollywood|Tollywood|Mollywood|Telugu|Kannada|Malayalam|Bengali|Marathi|"
                        r"Punjabi|Gujarati|Odia|Assamese|Kashmiri|Rajasthani|Bhojpuri|Hindustani|Carnatic|%s|%s)\b" % (INDIA_STATES, INDIA_CITIES))
_FOREIGN: re.Pattern | None = None
_FOREIGN_NAMES: set[str] = set()
_DEMONYM_END = re.compile(r"(?:an|ian|ean|ese|ish|ch|i|ai|eek|iss|ine)$")


def derive_demonyms(descs: list[str], list_titles: list[str], min_desc: int = 25, min_lists: int = 3) -> set[str]:
    """Foreign demonyms from the dump's own text: a capitalised word that starts at least `min_desc` short descriptions AND follows `List of`
    in at least `min_lists` list titles, ends like a demonym, and is not an Indian word (`Pakistani`, `American`, `Swedish`)."""
    first = collections.Counter(d.split(" ", 1)[0] for d in descs if d)
    after = collections.Counter(m.group(1) for t in list_titles if (m := re.match(r"List of ([A-Z][a-z]+)\b", t)))
    return {w for w, c in first.items() if c >= min_desc and after[w] >= min_lists and _DEMONYM_END.search(w) and re.fullmatch(r"[A-Z][a-z]+", w)
            and not INDIA_DESC.search(w) and w != "Asian"}


def set_foreign(names) -> None:
    """the foreign country names / demonyms (from `build_foreign`, i.e. from the dump) as one regex"""
    global _FOREIGN
    _FOREIGN_NAMES.clear()
    _FOREIGN_NAMES.update(names)
    names = sorted({n for n in names if n and "," not in n and proper_name(n, set())
                    and not re.match(r"(?:Administrative|Flag|Supreme|Chief|Secretary|List|Member|Associated)\b", n)}, key=lambda n: -len(n))
    _FOREIGN = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b|\bU\.S\.|\bUSA\b|\bUK\b")


def add_foreign(names) -> None:
    foreign_re()
    set_foreign(set(_FOREIGN_NAMES) | set(names))


def foreign_re() -> re.Pattern:
    if _FOREIGN is None:
        set_foreign(Path(os.environ.get("WIKI_DUMPS_OUT", OUT), PARSED, "foreign_names.txt").read_text(encoding="utf-8").split("\n"))
    return _FOREIGN


INDIA_LIST_EXTRA = r"Lok Sabha|Rajya Sabha|Padma|Bharat|IPL|BCCI|Filmfare|National Film Awards|Sahitya Akademi|IIT|IIM|AIIMS"
INDIA_LIST = re.compile(INDIA_DESC.pattern[:-3].replace("|Indians", "") + "|" + INDIA_LIST_EXTRA + r")\b")


def india_of(desc: str, en_lists_india: list[bool], has_native_list: bool = False, title: str = "") -> bool:
    """India when the short description (the title when there is none) names an Indian word; world when it names a foreign country;
    with neither cue: with a description, India only when at least one enwiki list links the entity and every enwiki list that does is an
    India list; without a description, when every linking list is an India list (ta / hi lists count as India lists)"""
    text = desc or title.replace("_", " ")
    if text and INDIA_DESC.search(text) and not re.search(r"Azad|Pakistan", text):
        return True
    if text and foreign_re().search(text):
        return False
    if desc:
        return bool(en_lists_india) and all(en_lists_india)
    return all(en_lists_india) and (bool(en_lists_india) or has_native_list)


_PAREN_END = re.compile(r"\s*\([^()]*\)\s*$")
_YEAR_START = re.compile(r"^\d{4}\b")


def clean_en(title: str) -> str:
    """article title -> label: underscores to spaces, a trailing ` (...)` stripped; "" when it cannot be a name"""
    t = _PAREN_END.sub("", title.replace("_", " ")).strip()
    if not re.search(r"[A-Za-z]", t) or len(t.split()) > 6 or _YEAR_START.match(t) or t.startswith("List of "):
        return ""
    return t


_PARTICLES = frozenset("of the and de la le les van von der den het bin ibn al el du des del della di da dos das do y e et a an in on at for to na"
                       " ter ten zu zur für i o & vs v mc".split())
_VS = re.compile(r"\s(?:v\.?|vs\.?)\s", re.I)


def proper_name(en: str, en_words: set[str]) -> bool:
    """every content word is capitalised (an inner capital, as in `iPhone`, counts; particles of / the / de / van ... excepted); not a court case
    (`X v. Y`); a single word that is an ordinary English word is a common noun, not a name"""
    if _VS.search(" " + en + " "):
        return False
    words = en.split()
    for i, w in enumerate(words):
        core = re.sub(r"^[^\w]+|[^\w]+$", "", w)
        if not re.search(r"[^\W\d_]", core) or core.lower() in _PARTICLES and i > 0:
            continue
        if not any(ch.isupper() for ch in core):
            return False
    return not (len(words) == 1 and en.lower() in en_words)


def native_label(title: str, lang: str) -> str:
    """hi / ta article title -> spelling (disambiguator stripped, right script required), "" otherwise"""
    from dataset_generation.data.final_v7 import gazetteer as gz
    t = gz._strip_disambiguation(title.replace("_", " "))
    return t if t and gz._usable(t, lang) and len(t.split()) <= 6 else ""


TOPIC_TITLE = re.compile(r"^(?:Geography|History|Economy|Politics|Demographics|Culture|Transport|Transportation|Tourism|Education|Government|Law enforcement|"
                         r"Local government|Religion|Languages?|Military|Sports?|Healthcare|Media|Mass media|Cinema|Music|Cuisine|Literature|Architecture|"
                         r"Climate|Wildlife|Agriculture|Industry|Communications|Energy|Crime|Human rights|Foreign relations|Administrative divisions|"
                         r"Subdivisions|Legal status|Polygamy|Prostitution|Slavery|Capital punishment|Terrorism|Censorship|LGBT rights|Abortion)\s+(?:of|in|by)\b"
                         r"|\b(?:industry|economy|history|geography|culture|politics|demographics|transport|tourism|media|society) (?:of|in)\b", re.I)
_TOPICISH = re.compile(r"\b(?:in|of|and|the|by|for|on|to|with)\b")      # a title with no short description must look like a bare name
_BODY_KW = re.compile(r"agenc|universit|part(?:y|ies)|college|hospital|ministr|organi[sz]ation|institut|school|team|club|league", re.I)
COMPAT = {"person": {"person"}, "place": {"place"}, "org": {"org", "product"}, "product": {"product", "org"}, "work": {"work"}}


def load_edges(out: Path, wikis=WIKIS, max_tier: int = 2, min_tier: int = 0):
    """{en_id: [(wiki, list_title, group, tier, india, native_title)]}"""
    res = collections.defaultdict(list)
    for w in wikis:
        p = pdir(out) / f"edges_{w}.tsv"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in filter(str.strip, f):
                en_id, wiki, lt, rule, tier, india, nat = line.rstrip("\n").split("\t")
                tier = int(tier)
                if min_tier <= tier <= max_tier:
                    res[int(en_id)].append((intern(wiki), intern(lt), intern(rule.split(":")[0]), tier, int(india), intern(nat) if len(nat) < 3 else nat))
    return res


def load_by_id(path: Path, ids) -> dict[int, list[str]]:
    res = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            i, rest = line.split("\t", 1)
            if int(i) in ids:
                res[int(i)] = rest.rstrip("\n").split("\t")
    return res


def load_titles(out: Path, ids) -> dict[int, str]:
    res = {}
    with open(pdir(out) / "en_page.tsv", encoding="utf-8") as f:
        for line in f:
            i, _, t = line.rstrip("\n").split("\t", 2)
            if int(i) in ids:
                res[int(i)] = t
    return res


FILES = {      # (class, sub, india) -> (file stem, category)
    ("person", "", True): ("person_wd_in", "person"), ("person", "", False): ("person_wd_world", "person"),
    ("place", "", True): ("place_wd_in", "place"), ("place", "", False): ("place_wd_world", "place"),
    ("org", "company", True): ("org_in_wd", "org"), ("org", "body", True): ("org_in_wd", "org"),
    ("org", "body", False): ("org_world_wd", "org"), ("org", "company", False): ("org_global_wd", "brand"),
    ("product", "brand", True): ("org_global_wd_in_brands", "brand"), ("product", "product", True): ("org_global_wd_in_brands", "brand"),
    ("product", "brand", False): ("org_global_wd", "brand"), ("product", "product", False): ("org_global_wd_products", "brand"),
    ("work", "", True): ("work_wd_in", "work"), ("work", "", False): ("work_wd_world", "work"),
}


def classify(out: Path, max_tier: int = 2, min_tier: int = 0, exclude_qids: set[str] | None = None, lists_dir: Path = LISTS):
    """-> (rows by file stem, stats). Each row is a dict with the 9 columns plus `lists` (list titles) and bookkeeping."""
    from dataset_generation.data.final_v7 import gazetteer as gz
    edges = load_edges(out, max_tier=max_tier, min_tier=min_tier)
    ids = set(edges)
    props = load_by_id(pdir(out) / "en_props.tsv", ids)
    lls = load_by_id(pdir(out) / "en_langlinks.tsv", ids)
    titles = load_titles(out, ids)
    stats = collections.Counter()
    stats["entities_linked"] = len(ids)
    cls = {i: (classify_desc(props[i][1]) if i in props else None) for i in ids}
    # the dominant class of each ta / hi list (its group is inferred from what it links to)
    add_foreign(derive_demonyms([props[i][1] for i in props], [l["title"] for l in _list_rows("en", lists_dir)] if (lists_dir / "lists.tsv").exists() else []))
    dom_count: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    for i, es in edges.items():
        if cls[i]:
            for wiki, lt, group, tier, india, nat in es:
                if wiki != "en":
                    dom_count[(wiki, lt)][cls[i][0]] += 1
    dominant = {k: c.most_common(1)[0][0] for k, c in dom_count.items()}

    def key_of(e):
        return e[2] if e[0] == "en" else dominant.get((e[0], e[1]))

    en_words, fw = gz._common_words()
    rows: dict[str, list[dict]] = collections.defaultdict(list)
    seen_qid = set(exclude_qids or ())
    for i in sorted(ids):
        pr, es = props.get(i), edges[i]
        if pr is None or not pr[0]:
            stats["drop_no_qid"] += 1
            continue
        qid, desc, dis = pr[0], pr[1], pr[2] == "1"
        if dis:
            stats["drop_disambiguation"] += 1
            continue
        if qid in seen_qid:
            stats["drop_dup_or_excluded"] += 1
            continue
        title = titles.get(i)
        if title is None or title.startswith("List_of"):
            stats["drop_list_page"] += 1
            continue
        c, nodesc = cls[i], False
        if c:
            kept = [e for e in es if (c[0] in COMPAT[e[2]] if e[0] == "en" else dominant.get((e[0], e[1])) == c[0])]
            if not kept:
                stats["drop_class_mismatch"] += 1
                continue
            use = c
        else:
            if desc:
                stats["drop_untyped_desc"] += 1
                continue
            by = collections.defaultdict(set)         # no short description: at least two lists of one group must link to it
            for e in es:
                if key_of(e):
                    by[key_of(e)].add((e[0], e[1]))
            best = max(by.items(), key=lambda kv: (len(kv[1]), kv[0]), default=None)
            if not best or len(best[1]) < 2:
                stats["drop_no_desc_single_list"] += 1
                continue
            g = best[0]
            kept = [e for e in es if key_of(e) == g]
            if g == "org":
                use = ("org", "body" if any(_BODY_KW.search(e[1]) for e in kept) else "company")
            else:
                use = (g, "product" if g == "product" else "")
            nodesc = True
        if TOPIC_TITLE.search(title.replace("_", " ")) or (not desc and _TOPICISH.search(clean_en(title) or "x")):
            stats["drop_topic_title"] += 1
            continue
        en = clean_en(title)
        if use[0] == "place" and "," in en and len(en.split(",")[0]) >= 3:
            en = en.split(",")[0].strip()                    # "Muscatine, Iowa" -> "Muscatine"
        if not en or not gz.keep_label(en, en_words, fw):
            stats["drop_label"] += 1
            continue
        if not proper_name(en, en_words):
            stats["drop_not_proper_name"] += 1
            continue
        ll = lls.get(i, ["1", "", ""])
        n_ll = int(ll[0])
        hi = native_label(ll[1], "hi") if ll[1] else ""
        ta = native_label(ll[2], "ta") if ll[2] else ""
        for wiki, lt, group, tier, india, nat in kept:      # the ta / hi list article is itself the native spelling
            if wiki == "hi" and nat and not hi:
                hi = native_label(nat, "hi")
            if wiki == "ta" and nat and not ta:
                ta = native_label(nat, "ta")
        if not desc and not (hi or ta):
            stats["drop_no_desc_no_native_title"] += 1          # no description: it must also have a hi or ta article title
            continue
        is_in = india_of(desc, [bool(INDIA_LIST.search(e[1])) for e in es if e[0] == "en"], any(e[0] != "en" for e in es), title)
        fkey = FILES[(use[0], use[1] if use[0] in ("org", "product") else "", is_in)]
        seen_qid.add(qid)
        stats["kept_no_desc_two_lists"] += nodesc
        rows[fkey[0]].append({
            "qid": qid, "en": en, "hi": hi, "ta": ta, "sitelinks": n_ll + 1, "category": fkey[1], "country": "india" if is_in else "world",
            "hi_src": "wiki" if hi else "", "ta_src": "wiki" if ta else "", "desc": desc,
            "lists": sorted({e[1] for e in kept}), "tier": min(e[3] for e in kept), "wikis": sorted({e[0] for e in kept})})
    return rows, stats


def write_gazetteer(rows: dict[str, list[dict]], dest: Path) -> dict[str, int]:
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("*.tsv"):
        old.unlink()
    counts = {}
    for stem, rs in sorted(rows.items()):
        rs = sorted(rs, key=lambda r: (-r["sitelinks"], r["qid"]))
        with open(dest / f"{stem}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None, escapechar="\\")
            w.writerow(COLUMNS_V2)
            for r in rs:
                w.writerow([r[c] for c in COLUMNS_V2])
        counts[stem] = len(rs)
    with open(dest / "provenance.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("qid\tlists\n")
        for stem in sorted(rows):
            for r in sorted(rows[stem], key=lambda r: r["qid"]):
                f.write(f"{r['qid']}\t{' | '.join(r['lists'][:30])}\n")
    return counts


# ---------------------------------------------------------------------------------------------------------------------------
# 5. write: files, provenance, SOURCES.md, spot-check

def list_stats(out: Path, lists_dir: Path = LISTS) -> dict:
    """{wiki: {tier: [lists chosen, lists found as a page (redirects followed), lists with at least one kept link]}}"""
    res = {}
    for w in WIKIS:
        rows = _list_rows(w, lists_dir)
        got = resolve_titles(w, {r["title"].replace(" ", "_") for r in rows}, out)
        with_edges = set()
        p = pdir(out) / f"edges_{w}.tsv"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    with_edges.add(line.split("\t")[2])
        st = collections.defaultdict(lambda: [0, 0, 0])
        for r in rows:
            e = st[r["tier"]]
            e[0] += 1
            e[1] += r["title"].replace(" ", "_") in got
            e[2] += r["title"] in with_edges
        res[w] = {t: v for t, v in sorted(st.items())}
    return res


def spot_check(rows: dict[str, list[dict]], dest: Path, n: int = 30) -> dict[str, list[dict]]:
    """n random rows per file, drawn with `rng_for(..., seed=4)`; written to `dest` (one TSV, all files)"""
    from shared.rng import rng_for
    picks = {}
    for stem in sorted(rows):
        rs = sorted(rows[stem], key=lambda r: r["qid"])
        picks[stem] = rng_for("wiki_dumps", "spot", stem, seed=4).sample(rs, min(n, len(rs)))
    with open(dest, "w", encoding="utf-8") as f:
        f.write("file\tqid\ten\thi\tta\tsitelinks\tcountry\tdesc\tlists\n")
        for stem, rs in picks.items():
            for r in rs:
                f.write(f"{stem}\t{r['qid']}\t{r['en']}\t{r['hi']}\t{r['ta']}\t{r['sitelinks']}\t{r['country']}\t{r['desc']}\t{' | '.join(r['lists'][:3])}\n")
    return picks


def sources_md(rows, stats, counts, meta, lstats, extra: str = "") -> str:
    today = dt.date.today().isoformat()
    out = ["# gazetteer_wd: proper nouns from the Wikipedia SQL dumps\n",
           f"Built {today} by `dataset_generation/data/final_v7/wiki_dumps.py`. No request went to query.wikidata.org or to any api.php; the only "
           "downloads are the public dump files (plain GET, 2 connections per host, generic User-Agent).\n",
           "## Licence and use\n",
           "Wikipedia text and metadata are CC BY-SA 4.0. List membership and short descriptions (`wikibase-shortdesc`) are used only to choose and "
           "type entities; the values in the files are article titles (names): the English title, and the Hindi / Tamil article title found by "
           "the interlanguage link or the native-wiki list page itself. No transliteration, no model, nothing typed by us (PS section 9). "
           "Wikidata labels are NOT used: the Wikidata Query Service was unavailable, so the spelling source is always `wiki` (article title).\n",
           "## Dumps\n", "| wiki | dump date | file | sha1 |", "|---|---|---|---|"]
    for w, m in sorted(meta.items()):
        for t in TABLES:
            out.append(f"| {w}wiki | {m['date']} | {w}wiki-{m['date']}-{t}.sql.gz | {m['sha1'].get(t, '')} |")
    out += ["", "Mirror for enwiki / tawiki: ftp.acc.umu.se (the listed Wikimedia mirror); hiwiki from dumps.wikimedia.org. Every file was checked against "
            "the official `sha1sums`. Columns were read from each dump's CREATE TABLE and asserted (page, page_props, langlinks, pagelinks "
            "`(pl_from, pl_from_namespace, pl_target_id)`, linktarget `(lt_id, lt_namespace, lt_title)`, redirect).\n",
            "## Rules\n",
            "1. Lists: `outputs/wiki_lists/lists.tsv` (enwiki, tiers 0-2; tier 3 only in the `_t3` folder), `lists_ta.tsv`, `lists_hi.tsv`. A list title that "
            "is a redirect is followed to its page. Linked pages: pagelinks of the list page, namespace 0, redirects resolved (2 hops); disambiguation "
            "pages (`page_props disambiguation`) and `List of ...` pages dropped.",
            "2. Type = the enwiki short description's head noun (last word before the first `in / of / from / by / into ...` or comma): person (occupation "
            "word, or `(born 1975)` / `(1920-1990)`), place, org (company | body), product (brand | product), work. A plural head noun, a "
            "description that starts like a definition (`Type of`, `Form of`, `Compulsory ...`), `Ethnic group`, and a drink / food head without "
            "the word brand are dropped (a class, not a name). An entity is kept when its type is compatible with the group of a linking enwiki "
            "list (org and product lists accept each other). For ta / hi lists the group is the list's dominant type over its links.",
            "3. No short description: kept only when at least two lists of one group (or two ta / hi lists of one dominant type) link to it AND it has "
            "a hi or ta article title, and its title is not topic-like (`X of Y`, `X in Y`).",
            "4. India = the description (the title when there is none) names India / Indian (not `West Indian`, `Indian Ocean`) / a language of "
            "India / an Indian state or major city; else world when it names a foreign country (country names and first-level subdivisions come from "
            "the links of the enwiki pages `List of sovereign states`, the demonyms page and three subdivision lists in the dump, see "
            "`parsed/foreign_names.txt`) or a demonym (a capitalised word that starts 25+ descriptions and follows `List of` in 3+ list titles); else, "
            "with a description, india only when at least one enwiki list links it and EVERY enwiki list that links it is an India list; without a "
            "description, india when every linking list is an India list (ta / hi lists count as India lists). The `india` column of `lists.tsv` "
            "is not used (it matches `Indiana`); it is recomputed from the list title. Deviation from the brief: a ta / hi list alone does not make "
            "an entity with a cue-less description India (those lists link many foreign entities).",
            "5. en = the enwiki title, underscores to spaces, a trailing ` (...)` stripped; dropped with no letters, more than 6 words, a leading "
            "year, `List of`, or when `gazetteer.keep_label` rejects it. hi / ta = the hi / ta article title (interlanguage link, or the native "
            "list's own article), disambiguator stripped, right script required; `hi_src` / `ta_src` = `wiki`, empty when none. "
            "sitelinks = number of interlanguage links + 1. country = `india` | `world`.",
            "6. Files: person_wd_{in,world}, place_wd_{in,world}, work_wd_{in,world}; org_in_wd (Indian organisations, companies and bodies); org_world_wd "
            "(world non-company bodies; not yet drawn by the org group); org_global_wd (world companies and brands); org_global_wd_in_brands (Indian "
            "brands and products); org_global_wd_products (world cars, phones, apps, drugs). `category` is person / place / org / brand / work. "
            "Sorted by sitelinks, deduplicated by QID across files. `provenance.tsv` = qid and the lists that link to it.\n",
            "## Counts\n", "| file | rows | hi | ta | both |", "|---|---|---|---|---|"]
    tot = collections.Counter()
    for stem in sorted(rows):
        rs = rows[stem]
        hi, ta = sum(bool(r["hi"]) for r in rs), sum(bool(r["ta"]) for r in rs)
        both = sum(bool(r["hi"] and r["ta"]) for r in rs)
        out.append(f"| {stem} | {len(rs)} | {hi} ({hi / max(len(rs), 1):.0%}) | {ta} ({ta / max(len(rs), 1):.0%}) | {both} |")
        tot.update(rows=len(rs), hi=hi, ta=ta, both=both)
    out.append(f"| total | {tot['rows']} | {tot['hi']} | {tot['ta']} | {tot['both']} |")
    tiers = collections.Counter(r["tier"] for rs in rows.values() for r in rs)
    wk = collections.Counter("+".join(r["wikis"]) for rs in rows.values() for r in rs)
    out += ["", "Entities by the lowest tier of a kept list: " + ", ".join(f"tier {t}: {n}" for t, n in sorted(tiers.items())) + ".",
            "Entities by the wikis whose lists kept them: " + ", ".join(f"{k}: {n}" for k, n in sorted(wk.items())) + ".",
            "", "## Lists", "| wiki | tier | chosen | found in dump | with kept links |", "|---|---|---|---|---|"]
    for w, d in lstats.items():
        for t, (a, b, c) in d.items():
            out.append(f"| {w} | {t} | {a} | {b} | {c} |")
    audit = Path(OUT / "audit.md")
    out += ["", audit.read_text(encoding="utf-8") if audit.exists() else "", "## Filter counters", ", ".join(f"{k} {v}" for k, v in sorted(stats.items())) + ".", extra]
    return "\n".join(out) + "\n"


def write_all(out: Path, tier3: bool = False) -> dict:
    meta = json.loads((out / "dumps.json").read_text(encoding="utf-8"))
    rows, stats = classify(out, max_tier=2)
    counts = write_gazetteer(rows, GAZ_OUT)
    spot_check(rows, out / "spotcheck.tsv")
    lstats = list_stats(out)
    extra = ""
    if tier3:
        main_q = {r["qid"] for rs in rows.values() for r in rs}
        rows3, stats3 = classify(out, max_tier=3, min_tier=3, exclude_qids=main_q)
        dest3 = GAZ_OUT.with_name(GAZ_OUT.name + "_t3")
        c3 = write_gazetteer(rows3, dest3)
        spot_check(rows3, out / "spotcheck_t3.tsv")
        extra = ("\n## Tier 3 (reported separately; folder `gazetteer_wd_t3`, entities not in the main files)\n"
                 + "\n".join(f"- {k}: {v}" for k, v in sorted(c3.items())) + "\n")
        (dest3 / "SOURCES.md").write_text(sources_md(rows3, stats3, c3, meta, lstats), encoding="utf-8")
    (GAZ_OUT / "SOURCES.md").write_text(sources_md(rows, stats, counts, meta, lstats, extra), encoding="utf-8")
    print("write:", json.dumps(counts, sort_keys=True), dict(stats), file=sys.stderr)
    return counts


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["download", "parse", "links", "classify", "write", "all"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--wikis", nargs="+", default=list(WIKIS))
    ap.add_argument("--tier3", action="store_true", help="also write the tier-3 additions to gazetteer_wd_t3")
    a = ap.parse_args(argv)
    if a.cmd in ("download", "all"):
        download(a.out, tuple(a.wikis))
    if a.cmd in ("parse", "all"):
        parse_all(a.out, tuple(a.wikis))
    if a.cmd in ("links", "all"):
        for w in a.wikis:
            build_edges(w, a.out)
    if a.cmd == "classify":
        rows, stats = classify(a.out)
        print({k: len(v) for k, v in rows.items()}, dict(stats))
    if a.cmd in ("write", "all"):
        write_all(a.out, a.tier3)


if __name__ == "__main__":
    main()
