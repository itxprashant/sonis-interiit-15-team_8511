"""Gemma spellings for gazetteer entries that have no Wikidata hi / ta label (PS section 9: Gemma is an open model; Claude writes no names).

    python -m dataset_generation.data.final_v7.spell_names run --in IN_DIR --out OUT_DIR --url http://127.0.0.1:PORT/v1 --model NAME \
        [--snap PATH] [--workers 64] [--batch 25] [--heldout-max 30000] [--limit N] [--top N] [--phase all|gen|merge] [--shard i/n]

IN_DIR holds 7- or 9-column gazetteer TSVs (`qid en hi ta sitelinks category country [hi_src ta_src]`); OUT_DIR gets the same files in the 9-column
format. For every entry whose hi (Devanagari) or ta (Tamil) cell is empty, Gemma is asked for the spelling an Indian speaker would write
(Indian names in their native spelling, foreign names and brands phonetically), many names per request, JSON out, temperature 0, seed 4.
A reply is kept only if a deterministic check passes (pure script, word count within 1 of the English one, sane length ratio); the kept
value is written with `hi_src` / `ta_src` = `gemma`. A Wikidata value is never overwritten, a rejected one leaves the cell empty.

Quality: the same prompt is run on entries that DO have a reference spelling (`hi_src` = label or wiki: a Wikidata label or a Wikipedia
article title; any value in a 7-column file is a label; a seeded
sample of up to `--heldout-max` per script, the few-shot entries excluded). `heldout_{hi,ta}.tsv` (`qid en label gemma`, gemma empty when
rejected) and exact match / CER per script go to OUT_DIR/SOURCES.md. The few-shot examples are reference spellings picked by `rng_for`
from the most-linked entries, not text written by us. `--top N` asks only the N most-linked empty entries of each file (a priority
slice; a later run without it reuses the answers in OUT_DIR/_work). Names are asked most important first (`priority`: the held-out
sample, then India files, then by sitelinks rank within the file, hi and ta interleaved), so a run cut by its walltime has the most-linked
names and a rerun on the same OUT asks only the rest. Stdlib only (runs with the cluster client's python).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import datetime as dt
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from shared.llm import chat_body, post_chat
from shared.rng import rng_for

COLUMNS_V2 = ["qid", "en", "hi", "ta", "sitelinks", "category", "country", "hi_src", "ta_src"]
COL = {"hi": 2, "ta": 3}
SRC = {"hi": 7, "ta": 8}
SCRIPT_NAME = {"hi": "Devanagari (Hindi)", "ta": "Tamil"}
RE_OK = {"hi": re.compile(r"[ऀ-ॣ \-]+"), "ta": re.compile(r"[஀-௥ \-]+")}   # letters, signs, nukta / virama; no danda, digits
RATIO = (0.35, 2.6)                                                   # len(spelling) / len(English label)
SEED = 4
REF_SRC = ("label", "wiki")                                           # reference spellings: a Wikidata label or a Wikipedia article title

SYSTEM = """You write names in Indian scripts for a text-to-speech system.
For each numbered English name, write it in {script} script the way an Indian speaker would say and spell it.
- A name of Indian origin: its usual native spelling.
- A foreign person, place, brand, company or product: the phonetic spelling an Indian speaker would use, not a translation.
- Keep the same number of words as the English name.
- Use only {script} letters, spaces and hyphens: no Latin letters, no digits, no punctuation, no explanation.
Answer with one JSON object that maps each number (as a string) to its spelling."""


# ---------------------------------------------------------------------------------------------------------------------------
# validation, parsing, scoring (pure functions)

def valid(en: str, text: str, script: str) -> tuple[bool, str]:
    """(ok, reason): the deterministic check every Gemma spelling must pass"""
    t = text.strip()
    if not t:
        return False, "empty"
    if not RE_OK[script].fullmatch(t) or t.startswith("-") or t.endswith("-"):
        return False, "script"
    if abs(len(t.split()) - len(en.split())) > 1:
        return False, "words"
    ratio = len(t) / max(1, len(en))
    if not RATIO[0] <= ratio <= RATIO[1]:
        return False, "ratio"
    return True, ""


# first sound of a word, coarse: a transliteration starts every word with a sound its English word can start with, a translation
# does not (Hundred -> के, Foundation -> संस्थान). Tamil letters cover several sounds (க k/g/h, ப p/b/f, ட த t/d, ச s/ch/j).
_FIRST_NATIVE = {
    **{c: "V" for c in "अआइईउऊऋएऐओऔऑ"}, **{c: "K" for c in "कख"}, **{c: "G" for c in "गघ"}, **{c: "C" for c in "चछ"},
    **{c: "J" for c in "जझ"}, **{c: "T" for c in "टठतथ"}, **{c: "D" for c in "डढदध"}, **{c: "N" for c in "णनङञ"}, "प": "P", "फ": "P",
    **{c: "B" for c in "बभ"}, "म": "M", "य": "Y", "र": "R", "ल": "L", "व": "W", **{c: "S" for c in "शषस"}, "ह": "H",
    **{c: "V" for c in "அஆஇஈஉஊஎஏஐஒஓஔ"}, "க": "KGH", "ங": "N", "ச": "SCJ", "ஜ": "J", "ஞ": "N", "ட": "TD", "ண": "N",
    "த": "TD", "ந": "N", "ன": "N", "ப": "PB", "ஃ": "P", "ம": "M", "ய": "Y", "ர": "R", "ற": "R", "ல": "L", "ள": "L", "ழ": "L",
    "வ": "WB", "ஷ": "S", "ஸ": "S", "ஶ": "S", "ஹ": "H",
}
_FIRST_LATIN = {"ch": "CK", "sh": "S", "th": "TD", "ph": "P", "kh": "K", "gh": "G", "bh": "B", "dh": "D", "wh": "WH", "kn": "N",
                "wr": "R", "ps": "SP", "ts": "TS", "a": "V", "e": "VY", "i": "V", "o": "VW", "u": "VY", "b": "B", "c": "KSC",
                "d": "D", "f": "P", "g": "GJ", "h": "HV", "j": "JY", "k": "K", "l": "L", "m": "M", "n": "N", "p": "P", "q": "K",
                "r": "R", "s": "S", "t": "T", "v": "WB", "w": "W", "x": "SJV", "y": "YV", "z": "JS"}


def sounds_alike(en: str, text: str) -> bool:
    """same word count, and every native word starts with a sound its English word can start with"""
    ew, nw = re.split(r"[\s\-]+", en.strip().lower()), re.split(r"[\s\-]+", text.strip())
    if len(ew) != len(nw):
        return False
    for e, n in zip(ew, nw):
        e = re.sub(r"[^a-z]", "", e)
        lat = _FIRST_LATIN.get(e[:2]) or _FIRST_LATIN.get(e[:1])
        nat = _FIRST_NATIVE.get(n[:1])
        if not lat or not nat or not set(lat) & set(nat):
            return False
    return True


def parse_response(text: str, n: int) -> dict[int, str]:
    """{number: spelling} from a reply that should be a JSON object `{"1": "..", ..}`; tolerant of fences / think tags / a list; numbers
    outside 1..n are dropped"""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    out: dict[int, str] = {}
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if re.fullmatch(r"\d+", str(k).strip()) and isinstance(v, str) and 1 <= int(k) <= n:
                        out[int(k)] = v.strip()
                return out
        except json.JSONDecodeError:
            pass
    for line in text.splitlines():                                     # fallback: `1: "..."` / `1. ...` lines
        m2 = re.match(r'\s*"?(\d+)"?\s*[:.)\-]\s*"?(.*?)"?,?\s*$', line)
        if m2 and 1 <= int(m2.group(1)) <= n and m2.group(2):
            out[int(m2.group(1))] = m2.group(2).strip()
    return out


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(pairs: list[tuple[str, str]]) -> dict:
    """pairs = [(wikidata label, gemma spelling or '' when rejected)] -> counts, exact match and CER (corpus and mean) on the accepted ones"""
    acc = [(g, p) for g, p in pairs if p]
    dist = [edit_distance(g, p) for g, p in acc]
    exact = sum(d == 0 for d in dist)
    return {"asked": len(pairs), "accepted": len(acc), "reject_rate": 1 - len(acc) / max(1, len(pairs)),
            "exact_accepted": exact / max(1, len(acc)), "exact_all": exact / max(1, len(pairs)),
            "cer_corpus": sum(dist) / max(1, sum(len(g) for g, _ in acc)),
            "cer_mean": sum(d / max(1, len(g)) for d, (g, _) in zip(dist, acc)) / max(1, len(acc))}


# ---------------------------------------------------------------------------------------------------------------------------
# gazetteer folders

def read_folder(d: Path) -> dict[str, list[list[str]]]:
    """stem -> 9-column rows. A 7-column file's hi / ta values count as Wikidata labels (v1 took labels only)."""
    out = {}
    for p in sorted(d.glob("*.tsv")):
        lines = p.read_text(encoding="utf-8").splitlines()
        if not lines or not lines[0].startswith("qid\ten\thi\tta"):
            continue                                                    # provenance.tsv and the like
        rows = []
        for line in lines[1:]:
            c = (line.split("\t") + [""] * 9)[:9]
            if len(lines[0].split("\t")) < 9:
                c[7], c[8] = ("label" if c[2] else ""), ("label" if c[3] else "")
            rows.append(c)
        out[p.stem] = rows
    return out


def write_folder(d: Path, files: dict[str, list[list[str]]]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for stem, rows in files.items():
        with open(d / f"{stem}.tsv", "w", encoding="utf-8", newline="") as f:
            f.write("\t".join(COLUMNS_V2) + "\n")
            for r in rows:
                f.write("\t".join(c.replace("\t", " ").replace("\n", " ") for c in r) + "\n")


def fewshot(files: dict[str, list[list[str]]], script: str, k: int = 6) -> list[tuple[str, str, str]]:
    """k reference (en, label or title, category) examples for the prompt: per category the most-linked 200 entries that pass `valid`
    and `sounds_alike` (a translated title would teach translating: One Hundred Years of Solitude -> एकांत के सौ वर्ष, Wikimedia
    Foundation -> विकिमीडिया संस्थान), one seeded pick each (person, place, org, brand, work, person) -> a fixed small set; none of
    them is ever a held-out entry"""
    cands: dict[str, list[list[str]]] = collections.defaultdict(list)
    for rows in files.values():
        for r in rows:
            if (r[COL[script]] and r[SRC[script]] in REF_SRC and valid(r[1], r[COL[script]], script)[0] and r[5]
                    and sounds_alike(r[1], r[COL[script]])):
                cands[r[5]].append(r)
    rng = rng_for("spell_names", "fewshot", script, seed=SEED)
    picks = []
    for cat in ("person", "place", "org", "brand", "work", "person")[:k]:
        pool = sorted(cands.get(cat, []), key=lambda r: (-int(r[4] or 0), r[0]))[:200]
        if pool:
            r = rng.choice(pool)
            picks.append((r[1], r[COL[script]], cat))
    return picks


def build_messages(script: str, items: list[tuple[str, str]], shots: list[tuple[str, str, str]]) -> list[dict]:
    sysmsg = SYSTEM.format(script=SCRIPT_NAME[script])
    ex = ""
    if shots:
        ex = ("Examples (English name [kind] -> spelling):\n" + "\n".join(f"{en} [{cat}] -> {sp}" for en, sp, cat in shots) + "\n\n")
    names = "\n".join(f"{i}. {en} [{cat}]" for i, (en, cat) in enumerate(items, 1))
    return [{"role": "system", "content": sysmsg}, {"role": "user", "content": f"{ex}Names:\n{names}"}]


# ---------------------------------------------------------------------------------------------------------------------------
# the Gemma pass

def tasks_for(files: dict[str, list[list[str]]], heldout_max: int, limit: int, shots_by_script: dict,
              top: int = 0) -> tuple[dict, dict]:
    """-> (need[script] = sorted unique (en, cat) to spell, heldout[script] = [(qid, en, cat, label)]);
    top > 0: only the top entries of each file by sitelinks are asked to fill (the held-out sample is drawn from every entry)"""
    need: dict[str, set] = {"hi": set(), "ta": set()}
    cand: dict[str, list] = {"hi": [], "ta": []}
    shot_en = {s: {en for en, _, _ in v} for s, v in shots_by_script.items()}
    for rows in files.values():
        keep = {id(r) for r in sorted(rows, key=lambda r: -int(r[4] or 0))[:top]} if top else None
        for r in rows:
            for s in ("hi", "ta"):
                if not r[COL[s]]:
                    if keep is None or id(r) in keep:
                        need[s].add((r[1], r[5]))
                elif r[SRC[s]] in REF_SRC and r[1] not in shot_en[s]:
                    cand[s].append((r[0], r[1], r[5], r[COL[s]]))
    held: dict[str, list] = {}
    need_out = {}
    for s in ("hi", "ta"):
        c = sorted(set(cand[s]))
        rng_for("spell_names", "heldout", s, seed=SEED).shuffle(c)
        c = c[:heldout_max]
        if limit:                     # smoke: the first limit/2 of the seeded held-out sample (scored), the rest from the fill list
            c = c[:limit // 2]        # (trimming the sorted union kept almost no held-out names: CER on 0 rows, 2 Dec smoke)
        held[s] = sorted(c)
        hk = {(en, cat) for _, en, cat, _ in held[s]}
        fill = sorted(need[s] - hk)
        need_out[s] = sorted(hk | set(fill[:limit - len(hk)] if limit else fill))
    return need_out, held


def priority(files: dict[str, list[list[str]]], held: dict[str, list]) -> dict[str, dict[tuple[str, str], tuple[int, float]]]:
    """script -> (en, cat) -> sort key, most important first: (0) the held-out sample (the quality score needs all of it), (1) a name
    from an India file (`_in` in the file stem), (2) the rest; inside a tier by sitelinks rank within the file as a fraction of the file
    (0 = the most linked), the best row of a name counting. A run cut by its walltime loses the least-linked world names."""
    rank: dict[tuple[str, str], tuple[int, float]] = {}
    for stem, rows in files.items():
        tier = 1 if re.search(r"_in(_|$)", stem) else 2
        for k, r in enumerate(sorted(rows, key=lambda r: -int(r[4] or 0))):
            key, p = (r[1], r[5]), (tier, k / len(rows))
            rank[key] = min(p, rank.get(key, p))
    out = {}
    for s in ("hi", "ta"):
        out[s] = dict(rank)
        out[s].update({(en, cat): (0, 0.0) for _, en, cat, _ in held[s]})
    return out


def run_gen(a, files, shots) -> None:
    work = Path(a.out) / "_work"
    work.mkdir(parents=True, exist_ok=True)
    need, held = tasks_for(files, a.heldout_max, a.limit, shots, a.top)
    pri = priority(files, held)
    si, sn = (int(x) for x in a.shard.split("/"))
    lock = threading.Lock()
    done: dict[str, dict] = {"hi": {}, "ta": {}}
    for p in work.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done[d["s"]][(d["en"], d["cat"])] = d["v"]
    fh = open(work / f"spell.s{si}of{sn}.jsonl", "a", encoding="utf-8")
    batches = []                                                        # most important first (priority), hi and ta interleaved
    for s in ("hi", "ta"):
        todo = sorted((k for i, k in enumerate(need[s]) if i % sn == si and k not in done[s]), key=lambda k: (pri[s][k], k))
        batches += [(pri[s][todo[i]], s, todo[i:i + a.batch]) for i in range(0, len(todo), a.batch)]
    batches = [(s, items) for _, s, items in sorted(batches, key=lambda b: (b[0], b[1]))]
    print(f"gen: {sum(len(need[s]) for s in need)} unique names, {len(batches)} batches to run "
          f"({sum(len(v) for v in done.values())} already done)", flush=True)
    t0, nb = time.time(), [0]

    def one(job):
        s, items = job
        body = chat_body(a.model, build_messages(s, items, shots[s]), max_tokens=60 * len(items) + 100, seed=SEED,
                         response_format={"type": "json_object"})
        try:
            msg, _ = post_chat(a.url, body, timeout=600)
            got = parse_response(msg.get("content") or "", len(items))
        except Exception as e:                                          # noqa: BLE001  recorded as no answer, retried on the next run
            print(f"!!!! batch failed: {repr(e)[:200]}", flush=True)
            return
        with lock:
            for i, (en, cat) in enumerate(items, 1):
                fh.write(json.dumps({"s": s, "en": en, "cat": cat, "v": got.get(i)}, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            nb[0] += 1
            if nb[0] % 50 == 0:
                print(f"gen: {nb[0]}/{len(batches)} batches, {time.time() - t0:.0f}s", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, batches))
    fh.close()
    print(f"gen: done {time.time() - t0:.0f}s", flush=True)


def run_merge(a, files, shots) -> dict:
    out = Path(a.out)
    need, held = tasks_for(files, a.heldout_max, a.limit, shots, a.top)
    got: dict[str, dict] = {"hi": {}, "ta": {}}
    for p in sorted((out / "_work").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                got[d["s"]][(d["en"], d["cat"])] = d["v"]
    stats: dict = {"fill": {}, "heldout": {}}
    reasons: dict[str, collections.Counter] = {"hi": collections.Counter(), "ta": collections.Counter()}
    accepted: dict[str, dict] = {"hi": {}, "ta": {}}
    for s in ("hi", "ta"):                                              # one verdict per unique (en, cat)
        for key in need[s]:
            v = got[s].get(key)
            if v is None:
                reasons[s]["no_answer"] += 1
                continue
            ok, why = valid(key[0], v, s)
            if ok:
                accepted[s][key] = v
            else:
                reasons[s][why] += 1
    filled = {"hi": 0, "ta": 0}
    asked_fill = {"hi": 0, "ta": 0}
    before = {s: sum(bool(r[COL[s]]) for rows in files.values() for r in rows) for s in ("hi", "ta")}
    total = sum(len(rows) for rows in files.values())
    for rows in files.values():
        for r in rows:
            for s in ("hi", "ta"):
                if r[COL[s]]:
                    continue
                asked_fill[s] += 1
                v = accepted[s].get((r[1], r[5]))
                if v:                                                   # never overwrites a Wikidata value (cell empty here)
                    r[COL[s]], r[SRC[s]] = v, "gemma"
                    filled[s] += 1
    write_folder(out, files)
    for s in ("hi", "ta"):
        pairs = [(label, accepted[s].get((en, cat), "")) for _, en, cat, label in held[s]]
        with open(out / f"heldout_{s}.tsv", "w", encoding="utf-8", newline="") as f:
            f.write("qid\ten\tlabel\tgemma\n")
            for (q, en, cat, label), (_, p) in zip(held[s], pairs):
                f.write(f"{q}\t{en}\t{label}\t{p}\n")
        stats["heldout"][s] = score(pairs)
        stats["fill"][s] = {"entries": total, "had_before": before[s], "empty": asked_fill[s], "filled": filled[s],
                            "after": before[s] + filled[s], "unique_names": len(need[s]), "unique_accepted": len(accepted[s]),
                            "rejects": dict(reasons[s])}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True), encoding="utf-8")
    return stats


def write_sources(a, files, shots, stats) -> None:
    snap = os.path.basename(os.path.realpath(a.snap)) if a.snap else "(not recorded)"
    L = ["# Gemma spellings", "",
         f"Run {dt.date.today().isoformat()}. Input `{os.path.basename(os.path.normpath(a.inp))}`, output = the same files in the 9-column format. "
         + (f"The empty hi / ta cells of the {a.top} most-linked entries of each file were asked of Gemma (`--top {a.top}`); "
            if a.top else "Every empty hi / ta cell was asked of Gemma; ")
         + "a Wikidata value is never overwritten; `hi_src` / `ta_src` = `gemma` marks the filled ones.", "",
         f"- Checkpoint: `{a.model}` (Gemma 4 31B-it, vLLM, fp8), snapshot `{snap}`.",
         f"- Sampling: temperature 0, seed {SEED}, thinking off, `response_format` json_object, max_tokens = 60 x names + 100; {a.batch} names per request.",
         "- Validation (deterministic): hi = Devanagari letters / signs / nukta / virama, space, hyphen only; ta = Tamil-block letters, space, hyphen only; word "
         f"count within 1 of the English one; length ratio {RATIO[0]}-{RATIO[1]}; otherwise rejected and the cell stays empty.",
         "- Few-shot examples: reference spellings (Wikidata labels, Wikipedia titles) of the most-linked entries (one seeded pick per kind via `rng_for`), excluded from the held-out sample.", "",
         "## Prompt", "", "System (`{script}` = `Devanagari (Hindi)` or `Tamil`):", "```", SYSTEM, "```", "",
         "User: `Examples (English name [kind] -> spelling):` + the few-shot lines, then `Names:` + `N. English name [kind]` lines. Few-shot shown to the model:", "```"]
    for s in ("hi", "ta"):
        L += [f"[{s}]"] + [f"{en} [{cat}] -> {sp}" for en, sp, cat in shots[s]]
    L += ["```", "", "## Counts", "", "| script | entries | had Wikidata | empty | filled by Gemma | after | unique names asked | accepted | rejects |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in ("hi", "ta"):
        f = stats["fill"][s]
        L.append(f"| {s} | {f['entries']} | {f['had_before']} | {f['empty']} | {f['filled']} | {f['after']} | {f['unique_names']} | "
                 f"{f['unique_accepted']} | {f['rejects']} |")
    L += ["", "## Held-out agreement with Wikidata labels", "",
          "Entries that have a reference spelling (src `label` or `wiki`), asked with the same prompt; `heldout_{hi,ta}.tsv` = `qid en label gemma` (gemma empty = rejected). "
          "CER = edit distance / label length (corpus = summed, mean = per entry), over the accepted answers.", "",
          "| script | asked | accepted | reject rate | exact (accepted) | exact (all asked) | CER corpus | CER mean |", "|---|---|---|---|---|---|---|---|"]
    for s in ("hi", "ta"):
        h = stats["heldout"][s]
        L.append(f"| {s} | {h['asked']} | {h['accepted']} | {h['reject_rate']:.3f} | {h['exact_accepted']:.3f} | {h['exact_all']:.3f} | "
                 f"{h['cer_corpus']:.3f} | {h['cer_mean']:.3f} |")
    (Path(a.out) / "SOURCES.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="")
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--snap", default="", help="the model snapshot path (its folder name is the hash recorded in SOURCES.md)")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--heldout-max", type=int, default=30000, help="held-out entries per script (0 = none)")
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N unique names per script")
    ap.add_argument("--top", type=int, default=0, help="ask only the N most-linked empty entries of each file (0 = all)")
    ap.add_argument("--phase", choices=["all", "gen", "merge"], default="all")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args(argv)
    files = read_folder(Path(a.inp))
    shots = {s: fewshot(files, s) for s in ("hi", "ta")}
    if a.phase in ("all", "gen"):
        run_gen(a, files, shots)
    if a.phase in ("all", "merge"):
        stats = run_merge(a, files, shots)
        write_sources(a, files, shots, stats)
        print(json.dumps(stats["heldout"], indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
