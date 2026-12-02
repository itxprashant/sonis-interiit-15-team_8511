"""Name-swap augmentation: NAME spans in existing training rows -> gazetteer persons of other nationalities.

    python -m dataset_generation.data.final_v7.name_swaps IN.jsonl GAZ_DIR OUT_DIR [--per-family N] [--variants K] [--heldout JSON]

Why: the tagger saw mostly Indian given names under NAME; convention #9 makes NAME any proper noun, so it must also fire on people
of other nationalities (and in the right script). Names come from the Wikidata gazetteer (`gazetteer.py`, CC0), never from us.
Labels stay exact by construction: the span keeps its tag, its leaf and subhead; only the surface and the token count change.

C2 extension (`--categories`): a NAME span whose text the gazetteer knows as a place / organisation / brand / work (any of its en / hi / ta labels)
is replaced by another entry of the SAME category in the span's script (lang: Devanagari hi, Tamil ta, Latin en for world entries and the
pair's native language for Indian ones; only in rows the NAME pass changed (`name_merge.added` > 0) and never for a label that is also a person's
name); a span the gazetteer does not know is swapped as a person only in rows the NAME pass did not touch
(no `name_merge`), and skipped in rows it changed (we cannot tell its category). `--categories-only` writes only rows with a category swap.

Each NAME span of at most 3 tokens, all pure letters in one script, becomes a gazetteer person label in the same script (Latin: en
label; Devanagari: hi; Tamil: ta). Leading / trailing punctuation, glued suffixes (`Kamal-க்கு`, `Priya-ji`, `Rahul's`) and a
lower-case / UPPER-CASE pattern are kept. Output ids `nswap:<orig id>:<k>`, source `name_swap`. `claude*` rows are skipped.
Rng namespace `final_v7_name_swap` (seed 4).
"""
from __future__ import annotations

import argparse
import collections
import json
import unicodedata
from pathlib import Path

from dataset_generation.data.final_v7.gazetteer import load, script_of
from shared.rng import rng_for, seeded_take

_LABEL = {"latin": "en", "devanagari": "hi", "tamil": "ta"}
_GLUE = "-'’"
MAX_SPAN = 3
TOP = 150                                            # persons are drawn from the first TOP rows of each nationality file


# ---------------------------------------------------------------------------------------------------------------------------
# token surgery

def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


def split_token(tok: str) -> tuple[str, str, str]:
    """token -> (leading punctuation, core, tail). The tail is a glued suffix plus trailing punctuation: `Kamal-க்கு.` -> ('', 'Kamal', '-க்கு.')"""
    n = len(tok)
    a = 0
    while a < n and _is_punct(tok[a]):
        a += 1
    rest = tok[a:]
    cut = next((k for k, ch in enumerate(rest) if ch in _GLUE and k > 0), None)
    if cut is not None:
        return tok[:a], rest[:cut], rest[cut:]
    core = rest.rstrip("".join(ch for ch in set(rest) if _is_punct(ch)))
    return tok[:a], core, rest[len(core):]


def pure(core: str) -> bool:
    return bool(core) and all(unicodedata.category(ch)[0] in "LM" for ch in core)


def case_pattern(core: str) -> str:
    if len(core) > 1 and core.isupper():
        return "upper"
    return "lower" if core.islower() else "keep"


def apply_case(label: str, pattern: str) -> str:
    return label.upper() if pattern == "upper" else label.lower() if pattern == "lower" else label


def span_parts(tokens: list[str]) -> dict | None:
    """Decompose the tokens of a NAME span or return None when the span is not safely swappable."""
    parts = [split_token(t) for t in tokens]
    if not (1 <= len(parts) <= MAX_SPAN) or not all(pure(c) for _, c, _ in parts):
        return None
    if any(lead for lead, _, _ in parts[1:]) or any(tail for _, _, tail in parts[:-1]):
        return None                                  # punctuation inside the name: leave it
    scripts = {script_of(c) for _, c, _ in parts}
    if len(scripts) != 1 or None in scripts:
        return None
    return {"lead": parts[0][0], "tail": parts[-1][2], "script": scripts.pop(), "case": case_pattern(parts[0][1]),
            "cores": [c for _, c, _ in parts]}


def surface_tokens(label: str, parts: dict) -> list[str]:
    toks = apply_case(label, parts["case"]).split()
    toks[0] = parts["lead"] + toks[0]
    toks[-1] = toks[-1] + parts["tail"]
    return toks


def replace_span(row: dict, k: int, new_tokens: list[str], lang: str | None = None) -> dict | None:
    """Replace the k-th span's tokens by `new_tokens`, shifting tags, langs and later spans. Returns a new row or None (overlap)."""
    spans = row["spans"]
    s = spans[k]
    i, j = s["i"], s["j"]
    if any(o is not s and not (o["j"] <= i or o["i"] >= j) for o in spans):
        return None
    n = len(new_tokens)
    delta = n - (j - i)
    langs_old = row["langs"][i:j]
    langs_new = [lang or langs_old[min(x, len(langs_old) - 1)] for x in range(n)]
    new = dict(row)
    new["tokens"] = row["tokens"][:i] + new_tokens + row["tokens"][j:]
    new["tags"] = row["tags"][:i] + [row["tags"][i]] * n + row["tags"][j:]
    new["langs"] = row["langs"][:i] + langs_new + row["langs"][j:]
    new["spans"] = [dict(o, i=o["i"] + (delta if o["i"] >= j else 0), j=(i + n) if o is s else o["j"] + (delta if o["j"] > i else 0))
                    for o in spans]
    return new


# ---------------------------------------------------------------------------------------------------------------------------
# gazetteer pool

def heldout_words(path: Path | None) -> set[str]:
    if not path or not Path(path).exists():
        return set()
    out: set[str] = set()

    def walk(x):
        if isinstance(x, str):
            out.add(x.lower())
            out.update(w for w in x.lower().split() if len(w) >= 3)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k); walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(json.loads(Path(path).read_text(encoding="utf-8")))
    return out


def person_pool(gaz_dir: Path, heldout: set[str]) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """script -> nationality -> [(label, qid)]; only persons whose label for that script is 1-4 pure-letter tokens."""
    pool: dict[str, dict[str, list[tuple[str, str]]]] = {s: {} for s in _LABEL}
    for name, rows in load(gaz_dir, "person_").items():
        nat = name[len("person_"):]
        for r in rows[:TOP]:
            for script, key in _LABEL.items():
                label = r[key]
                words = label.split()
                if not label or not 1 <= len(words) <= 4 or script_of(label) != script:
                    continue
                if not all(pure(w.replace(".", "").replace("-", "").replace("'", "")) for w in words):
                    continue
                if heldout and (label.lower() in heldout or any(w.lower() in heldout for w in words)):
                    continue
                pool[script].setdefault(nat, []).append((label, r["qid"]))
    return pool


def draw(pool: dict, script: str, rng, avoid: set[str]) -> tuple[str, str] | None:
    nats = sorted(pool[script])
    if not nats:
        return None
    for _ in range(10):
        nat = rng.choice(nats)
        label, _qid = rng.choice(pool[script][nat])
        if label not in avoid:
            return label, nat
    return None


# ---------------------------------------------------------------------------------------------------------------------------
# non-person categories (places, organisations, brands, works)

def category_of_stem(stem: str) -> str | None:
    if stem.startswith("place_"): return "place"
    if stem.startswith("org_global"): return "brand"            # gazetteer.GROUPS["brand"]: org_global, org_global_wd, org_global_wd_in_brands ...
    if stem.startswith("org_"): return "org"
    if stem.startswith("work_"): return "work"
    return None


class Categories:
    """gazetteer lookup for the non-person categories: `lookup(label)` -> (category, stem) | None; `draw(category, script, rng, avoid)` -> (label, stem, lang kind)"""

    def __init__(self, gaz_dir: Path, heldout: set[str], top: int = 300, any_row: bool = False):
        self.any_row = any_row                       # also swap in rows the NAME pass did not touch (local tests; their NAME spans are persons)
        self.persons: set[str] = set()               # labels that are also a person (gazetteer persons, names.tsv given names): ambiguous, never swapped
        for rows in load(gaz_dir, "person_").values():
            for r in rows:
                self.persons.update(r[k].casefold() for k in ("en", "hi", "ta") if r[k])
        try:
            from frontend.common import names as N
            self.persons.update(str(x).casefold() for x in N.table())
        except ImportError:                          # frontend not importable here: the gazetteer persons only
            pass
        self.index: dict[str, tuple[str, str]] = {}
        self.pool: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
        for stem, rows in load(gaz_dir).items():
            cat = category_of_stem(stem)
            if cat is None:
                continue
            for r in rows:
                for key in ("en", "hi", "ta"):
                    if r[key]:
                        self.index.setdefault(r[key].casefold(), (cat, stem))
            for r in rows[:top]:
                for script, key in _LABEL.items():
                    label = r[key]
                    words = label.split()
                    if not label or not 1 <= len(words) <= 4 or script_of(label) != script: continue
                    if not all(pure(x.replace(".", "").replace("-", "").replace("'", "").replace("&", "")) for x in words): continue
                    if heldout and (label.lower() in heldout or any(x.lower() in heldout for x in words)): continue
                    self.pool.setdefault((cat, script), []).append((label, stem, r["country"]))

    def lookup(self, label: str, merged: bool = True) -> tuple[str, str] | None:
        """(category, file stem) when the gazetteer knows `label` as a non-person AND it is not also a person's name; only rows the NAME pass
        changed (`merged`) qualify unless any_row"""
        key = label.casefold()
        if not (merged or self.any_row) or key in self.persons or key.split(" ")[0] in self.persons: return None
        return self.index.get(key)

    def draw(self, category: str, script: str, rng, avoid: set[str]) -> tuple[str, str, str] | None:
        items = self.pool.get((category, script)) or []
        for _ in range(10):
            if not items: return None
            label, stem, country = rng.choice(items)
            if label not in avoid: return label, stem, country
        return None


def category_lang(script: str, country: str, pair: str) -> str:
    """lang of a swapped-in non-person NAME: Devanagari hi, Tamil ta; Latin en for world entries, the pair's native language for Indian ones"""
    if script == "devanagari": return "hi"
    if script == "tamil": return "ta"
    return ("hi" if pair == "hi-en" else "ta") if country.lower() in ("india", "in") else "en"


# ---------------------------------------------------------------------------------------------------------------------------
# row level

def swap_row(row: dict, pool: dict, k: int, cats: Categories | None = None) -> tuple[dict | None, list[dict]]:
    """One swapped variant of `row` (None if it has no swappable NAME span). Second value: info per swap (script, nationality, ...)."""
    rng = rng_for("final_v7_name_swap", row["id"], str(k))
    cur, infos, chosen = row, [], {}
    # replace_span keeps the span list order, so index n stays valid
    order = sorted((n for n, s in enumerate(row["spans"]) if s["leaf"] == "NAME"), key=lambda n: -row["spans"][n]["i"])
    for n in order:
        s = row["spans"][n]
        parts = span_parts(row["tokens"][s["i"]:s["j"]])
        if parts is None:
            continue
        key = (tuple(c.lower() for c in parts["cores"]), parts["script"])
        merged = "name_merge" in row and row["name_merge"].get("added", 0) > 0
        cat = cats.lookup(" ".join(parts["cores"]), merged) if cats is not None else None
        if cats is not None and cat is None and "name_merge" in row:
            continue                                  # a name the NAME pass added and the gazetteer does not know: category unknown, skip
        if key not in chosen:
            if cat is not None:
                got = cats.draw(cat[0], parts["script"], rng, {" ".join(parts["cores"])})
                chosen[key] = (got[0], f"{cat[0]}:{got[1]}", category_lang(parts["script"], got[2], row["pair"])) if got else None
            else:
                got = draw(pool, parts["script"], rng, {" ".join(parts["cores"])})
                chosen[key] = (got[0], got[1], None) if got else None
        pick = chosen[key]
        if pick is None:
            continue
        label, nat, lang = pick
        out = replace_span(cur, n, surface_tokens(label, parts), lang)
        if out is None:
            continue
        cur = out
        infos.append({"script": parts["script"], "nationality": nat, "old": " ".join(parts["cores"]), "new": label,
                      "category": cat[0] if cat else "person"})
    if not infos:
        return None, []
    cur["id"] = f"nswap:{row['id']}:{k}"
    cur["source"] = "name_swap"
    cur["swap"] = {"orig": row["id"], "n": len(infos), "nationalities": sorted({x["nationality"] for x in infos})}
    return cur, infos


def validate(row: dict) -> None:
    assert len(row["tokens"]) == len(row["tags"]) == len(row["langs"])
    last = 0
    for s in sorted(row["spans"], key=lambda s: s["i"]):
        assert last <= s["i"] < s["j"] <= len(row["tokens"])
        assert all(row["tags"][x] == s["leaf"] for x in range(s["i"], s["j"])), (row["id"], s)
        last = s["j"]


def run(inp: Path, gaz_dir: Path, out_dir: Path, per_family: int, variants: int, heldout_path: Path | None, categories: bool = False,
        categories_only: bool = False, any_row: bool = False) -> None:
    held = heldout_words(heldout_path)
    pool = person_pool(gaz_dir, held)
    cats = Categories(gaz_dir, held, any_row=any_row) if categories else None
    cands: list[tuple[tuple, dict, list[dict]]] = []
    skipped_claude = n_in = n_name_rows = 0
    with open(inp, encoding="utf-8") as _fh:
        for line in _fh:
            row = json.loads(line)
            n_in += 1
            if "claude" in str(row.get("source", "")).lower() or "claude" in str(row.get("id", "")).lower():
                skipped_claude += 1
                continue
            if not any(s["leaf"] == "NAME" for s in row["spans"]):
                continue
            n_name_rows += 1
            for k in range(variants):
                new, infos = swap_row(row, pool, k, cats)
                if new is not None and categories_only and all(x["category"] == "person" for x in infos):
                    new = None
                if new is not None:
                    validate(new)
                    cands.append(((row["pair"], infos[0]["script"]), new, infos))
    families: dict[tuple, list] = collections.defaultdict(list)
    for fam, new, infos in cands:
        families[fam].append(new)
    info_by_id = {new["id"]: infos for _, new, infos in cands}
    kept = []
    for fam in sorted(families):
        kept += seeded_take(families[fam], per_family, rng_for("final_v7_name_swap", "family", *fam))
    kept.sort(key=lambda r: r["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "name_swaps.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept)
    write_stats(out_dir / "stats.md", kept, info_by_id, families, pool, n_in, n_name_rows, skipped_claude, held, per_family, variants)


def write_stats(path: Path, kept: list[dict], info_by_id: dict, families: dict, pool: dict, n_in: int, n_name_rows: int,
                skipped_claude: int, held: set[str], per_family: int, variants: int) -> None:
    fam_kept = collections.Counter((r["pair"], info_by_id[r["id"]][0]["script"]) for r in kept)
    nat = collections.Counter(x["nationality"] for r in kept for x in info_by_id[r["id"]])
    scripts = collections.Counter(x["script"] for r in kept for x in info_by_id[r["id"]])
    cat_counts = collections.Counter(x["category"] for r in kept for x in info_by_id[r["id"]])
    cat_ex: dict[str, list[str]] = collections.defaultdict(list)
    for r in kept:
        for x in info_by_id[r["id"]]:
            if len(cat_ex[x["category"]]) < 3: cat_ex[x["category"]].append(f"`{x['old']}` -> `{x['new']}` ({x['script']}, {x['nationality']})")
    lines = ["# name_swaps stats", "",
             (f"Input rows {n_in:,} (claude rows skipped: {skipped_claude}); rows with a NAME span {n_name_rows:,}; variants per row {variants}; "
             f"per-family cap {per_family}; held-out words excluded {len(held)}. Output rows {len(kept):,}, "
             f"name swaps {sum(nat.values()):,}."), "",
             "## Rows per family (pair, script of first swap): candidates -> kept", "", "| pair | script | candidates | kept |", "|---|---|---|---|"]
    for fam in sorted(families):
        lines.append(f"| {fam[0]} | {fam[1]} | {len(families[fam])} | {fam_kept[fam]} |")
    lines += ["", "## Gazetteer persons usable per script (hi / ta label coverage)", "", "| script | nationalities | persons |", "|---|---|---|"]
    for script in _LABEL:
        lines.append(f"| {script} | {len(pool[script])} | {sum(len(v) for v in pool[script].values())} |")
    nats = sorted({n for s in pool.values() for n in s})
    lines += ["", "## Usable persons per nationality (label present in that script)", "", "| nationality | latin | devanagari | tamil |", "|---|---|---|---|"]
    lines += [f"| {n} | " + " | ".join(str(len(pool[s].get(n, []))) for s in _LABEL) + " |" for n in nats]
    lines += ["", "## Swaps by script", "", *(f"- {s}: {n}" for s, n in scripts.most_common()),
              "", "## Swaps by nationality / category source", "", *(f"- {s}: {n}" for s, n in nat.most_common()),
              "", "## Swaps by category (person unless --categories found a gazetteer entry)", "", *(f"- {s}: {n}" for s, n in cat_counts.most_common()),
              "", "## Examples per category", "", *(f"- {c}: " + "; ".join(v) for c, v in sorted(cat_ex.items()))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inp", type=Path)
    ap.add_argument("gaz_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--per-family", type=int, default=4000, help="max output rows per (pair, script) family")
    ap.add_argument("--variants", type=int, default=1, help="swapped variants tried per input row")
    ap.add_argument("--categories", action="store_true", help="also swap NAME spans the gazetteer knows as place / org / brand / work, within their category")
    ap.add_argument("--categories-only", action="store_true", help="with --categories: write only rows that got a non-person swap")
    ap.add_argument("--categories-any-row", action="store_true", help="with --categories: also rows without a `name_merge` marker (local tests only)")
    ap.add_argument("--heldout", type=Path, default=Path("tagger/tests/regress/heldout_vocab.json"),
                    help="names containing a word from this JSON are never used (skipped when the file is missing)")
    a = ap.parse_args(argv)
    run(a.inp, a.gaz_dir, a.out_dir, a.per_family, a.variants, a.heldout, a.categories, a.categories_only, a.categories_any_row)


if __name__ == "__main__":
    main()
