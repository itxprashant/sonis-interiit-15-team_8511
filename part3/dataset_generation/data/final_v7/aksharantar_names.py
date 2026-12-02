"""Native spellings for gazetteer names from Aksharantar (AI4Bharat transliteration pairs; PS "Starting data"), no model.

    python -m dataset_generation.data.final_v7.aksharantar_names lexicon [--raw DIR] [--out DIR]
    python -m dataset_generation.data.final_v7.aksharantar_names heldout GAZ_DIR [GAZ_DIR ...] [--lex DIR] [--out DIR]
    python -m dataset_generation.data.final_v7.aksharantar_names fill IN_DIR OUT_DIR [--lex DIR]
    python -m dataset_generation.data.final_v7.aksharantar_names merge BASE_DIR OUT_DIR [--aks DIR] [--gemma DIR] [--gemma-heldout FILE]
                                                                     [--aks-heldout DIR] [--winner hi=aks,ta=gemma]

`lexicon` reads `hin.zip` / `tam.zip` (default `outputs/aksharantar/raw/`) and writes `lex_{hi,ta}.tsv`
(`latin native count score sources`, best spelling of a Latin word first) plus `name_pairs_{hi,ta}.tsv` (the `Wikidata` subset only: the
one subset that is names) and `lexicon_stats.md`. Filters are those of `spelling_ranker/data/lex.py` (copied, that module needs a
workspace env var at import): the Latin side must be ASCII letters, its first letter must be able to spell the native word's first sound,
and Hindi rows from the `Existing` source are dropped (spot check: हम -> hmm). Licence: CC-BY (manually collected) / CC0 (mined,
existing), per the dataset card.

`fill` composes the native spelling of every entry whose hi / ta is empty, word by word from the `en` label (split on spaces and
hyphens, hyphens kept), only when EVERY word is in the lexicon; an entry with a one-letter word (an initial) or a word with a digit /
accent is left empty. Writes `aks` in hi_src / ta_src, never overwrites a value. Output is the 9-column format.
`heldout` composes entries that have a Wikidata label while ignoring it and scores coverage, exact match and CER against the label.
`merge`: Wikidata value > the fill method with the lower held-out CER (per script) > the other; the loser goes to `hi_alt` / `ta_alt`.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import sys
import unicodedata
import zipfile
from pathlib import Path

from shared.paths import OUTPUTS

AKS_DIR = OUTPUTS / "aksharantar"
LANGS = {"hi": "hin", "ta": "tam"}
NAME_SOURCES = ("Wikidata", "AK-NEF", "AK-NEI")           # the Aksharantar subsets that are named entities
WD_SRC = {"label", "alias", "wiki", "mr", "ne"}              # gazetteer.py: the values that come from Wikidata
SPLITS = ("train", "valid", "test")
LICENCE = "CC-BY (manually collected), CC0 (mined from Samanantar / IndicCorp, existing sources); dataset card of ai4bharat/Aksharantar"
nfc = lambda s: unicodedata.normalize("NFC", s)

# first-letter check copied from spelling_ranker/data/lex.py (same spot check; see its docstring)
FIRST: dict[str, set[str]] = {}
for _chars, _letters in (("கக்ஷ", "kgcqx"), ("ங", "n"), ("ச", "scj"), ("ஜ", "jz"), ("ஞ", "ngj"), ("ட", "td"), ("ணநன", "n"), ("த", "td"),
                         ("ப", "pbf"), ("ம", "m"), ("ய", "yej"), ("ரற", "r"), ("லளழ", "lz"), ("வ", "vw"), ("ஷஸ", "s"), ("ஹ", "h"),
                         ("அஆ", "a"), ("இஈ", "iey"), ("உஊ", "uow"), ("எஏ", "eay"), ("ஐ", "ae"), ("ஒஓ", "ow"), ("ஔ", "ao"), ("ஃ", "afp"),
                         ("कखक़ख़", "kcqx"), ("गघग़", "g"), ("चछ", "c"), ("जझज़", "jzg"), ("टठतथ", "t"), ("डढदधड़ढ़", "d"), ("णनङञ", "n"),
                         ("पफफ़", "pf"), ("बभ", "bv"), ("म", "m"), ("य", "yj"), ("र", "r"), ("ल", "l"), ("वव़", "vw"), ("शषस", "sc"),
                         ("ह", "h"), ("अआ", "au"), ("इई", "iey"), ("उऊ", "uow"), ("एऐ", "aey"), ("ओऔऑ", "oa"), ("ऋ", "r"),
                         ("क्ष", "kx"), ("ज्ञ", "gj")):
    for _c in _chars:
        FIRST[_c] = set(_letters)


def row_ok(lang: str, native: str, roman: str, source: str) -> bool:
    if not native or not roman or not (roman.isascii() and roman.isalpha()):
        return False
    if lang == "hi" and source == "Existing":
        return False
    return roman[0] in FIRST.get(native[0], "abcdefghijklmnopqrstuvwxyz")


# ---------------------------------------------------------------- lexicon

def iter_pairs(zip_path: Path):
    """(native, latin, source, score) from every split of an Aksharantar zip."""
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".json") or not any(f"_{s}." in name for s in SPLITS):
                continue
            with z.open(name) as f:
                for line in f:
                    o = json.loads(line)
                    yield nfc(o["native word"]), o["english word"].lower(), o["source"], o.get("score")


def build_lexicon(pairs, lang: str):
    """-> (table, subsets): table[(latin, native)] = [count, best score (None = human, treated as 0), {source: n}]; subsets = {source: rows read / kept}"""
    table: dict[tuple[str, str], list] = {}
    read, kept = collections.Counter(), collections.Counter()
    for native, roman, source, score in pairs:
        read[source] += 1
        if not row_ok(lang, native, roman, source):
            continue
        kept[source] += 1
        e = table.setdefault((roman, native), [0, None, {}])
        e[0] += 1
        s = 0.0 if score is None else float(score)
        e[1] = s if e[1] is None else max(e[1], s)
        e[2][source] = e[2].get(source, 0) + 1
    return table, read, kept


def pick_key(count: int, score: float, native: str):
    return (-count, -score, native)                      # highest count, then score, then lexicographic


def lex_rows(table) -> list[tuple]:
    rows = [(r, n, c, s, ",".join(f"{k}:{v}" for k, v in sorted(src.items()))) for (r, n), (c, s, src) in table.items()]
    rows.sort(key=lambda x: (x[0], pick_key(x[2], x[3], x[1])))
    return rows


def write_lex(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("latin\tnative\tcount\tscore\tsources\n")
        for r, n, c, s, src in rows:
            f.write(f"{r}\t{n}\t{c}\t{s:.4f}\t{src}\n")


def load_lex(lex_dir: Path, lang: str, min_count: int = 1) -> dict[str, str]:
    """latin -> best native spelling (re-picked here, so file order does not matter)"""
    best: dict[str, tuple] = {}
    with open(Path(lex_dir) / f"lex_{lang}.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            r, n, c, s, _ = line.rstrip("\n").split("\t")
            k = pick_key(int(c), float(s), n)
            if r not in best or k < best[r][0]:
                best[r] = (k, n)
    return {r: v[1] for r, v in best.items() if -v[0][0] >= min_count}


def cmd_lexicon(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Aksharantar lexicon", "", f"Built {dt.date.today()} from `{raw}`. Licence: {LICENCE}.", ""]
    for lang, code in LANGS.items():
        table, read, kept = build_lexicon(iter_pairs(raw / f"{code}.zip"), lang)
        rows = lex_rows(table)
        write_lex(out / f"lex_{lang}.tsv", rows)
        names = [(r, n, s, c) for (r, n), (_, _, src) in sorted(table.items()) for s, c in sorted(src.items()) if s in NAME_SOURCES]
        with open(out / f"name_pairs_{lang}.tsv", "w", encoding="utf-8") as f:
            f.write("latin\tnative\tsource\tcount\n")
            for r, n, s, c in names:
                f.write(f"{r}\t{n}\t{s}\t{c}\n")
        latin = {r for r, *_ in rows}
        lines += [f"## {lang}", "", f"{len(rows)} (latin, native) pairs, {len(latin)} distinct Latin words; {len(names)} name pairs "
                  f"(`Wikidata` subset, `name_pairs_{lang}.tsv`).", "", "| subset | rows read | rows kept |", "|---|---:|---:|"]
        lines += [f"| {s} | {read[s]} | {kept[s]} |" for s in sorted(read)] + [""]
        print(f"{lang}: {len(rows)} pairs, {len(latin)} latin words, {len(names)} name pairs; read {dict(read)} kept {dict(kept)}")
    (out / "lexicon_stats.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- compose

def split_words(en: str) -> list[str]:
    """words and separators of a label: ['Anna', ' ', 'Bell', '-', 'Smith']; edge punctuation of a word is dropped by `compose`"""
    out, cur = [], ""
    for ch in en.strip():
        if ch in " -":
            if cur:
                out.append(cur)
                cur = ""
            out.append(ch)
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


def compose(en: str, lex: dict[str, str]) -> str:
    """native spelling of `en`, word by word, hyphens kept; "" unless every word maps (a one-letter word, an initial, never maps)"""
    parts, mapped = [], 0
    for tok in split_words(en):
        if tok in " -":
            parts.append(tok)
            continue
        w = tok.strip(".,'\"()&:;").lower()
        if len(w) < 2 or w not in lex:
            return ""
        parts.append(lex[w])
        mapped += 1
    s = "".join(parts).strip(" -")
    return " ".join(s.split()) if mapped else ""


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pairs: list[tuple[str, str]]) -> float:
    """micro CER over (label, prediction) pairs"""
    n = sum(len(a) for a, _ in pairs)
    return sum(edit_distance(a, b) for a, b in pairs) / n if n else float("nan")


# ---------------------------------------------------------------- gazetteer files

def read_tsv(path: Path) -> tuple[list[str], list[list[str]]]:
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    header = lines[0].split("\t")
    rows = [(l.split("\t") + [""] * len(header))[:len(header)] for l in lines[1:] if l.strip()]
    return header, rows


def write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    Path(path).write_text("\n".join(["\t".join(header)] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")


def with_cols(header: list[str], rows: list[list[str]], extra: list[str]) -> tuple[list[str], list[list[str]]]:
    """add missing columns (empty) at the end"""
    add = [c for c in extra if c not in header]
    return header + add, [r + [""] * len(add) for r in rows]


def is_label(row: dict, lang: str, v2: bool) -> bool:
    """the held-out set: a Wikidata LABEL (src label in 9 columns, any value in 7); an alias or a wiki title is a weaker reference"""
    return bool(row[lang]) and (row.get(f"{lang}_src", "") == "label" if v2 else True)


def is_wikidata(row: dict, lang: str, v2: bool) -> bool:
    """a value that is Wikidata's own: src in label|alias|wiki|mr|ne (9 columns), any non-empty value (7 columns)"""
    if not row[lang]:
        return False
    return row.get(f"{lang}_src", "") in WD_SRC if v2 else True


def has_native(value: str, lang: str) -> bool:
    lo, hi = {"hi": ("ऀ", "ॿ"), "ta": ("஀", "௿")}[lang]
    return any(lo <= c <= hi for c in value) and not any(c.isascii() and c.isalpha() for c in value)


def dict_rows(header, rows):
    return [dict(zip(header, r)) for r in rows]


def cmd_fill(in_dir: Path, out_dir: Path, lex_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lex = {l: load_lex(lex_dir, l) for l in LANGS}
    report = {}
    for p in sorted(Path(in_dir).glob("*.tsv")):
        header, rows = read_tsv(p)
        header, rows = with_cols(header, rows, ["hi_src", "ta_src"])
        ix = {c: i for i, c in enumerate(header)}
        c = collections.Counter()
        for r in rows:
            for l in LANGS:
                c[f"{l}_before"] += bool(r[ix[l]])
                if not r[ix[l]]:
                    v = compose(r[ix["en"]], lex[l])
                    if v:
                        r[ix[l]], r[ix[f"{l}_src"]] = v, "aks"
                        c[f"{l}_aks"] += 1
                c[f"{l}_after"] += bool(r[ix[l]])
        c["rows"] = len(rows)
        report[p.stem] = c
        write_tsv(out_dir / p.name, header, rows)
    tot = collections.Counter()
    for c in report.values():
        tot.update(c)
    print(f"fill {in_dir} -> {out_dir}: {tot['rows']} rows; hi {tot['hi_before']} -> {tot['hi_after']} (+{tot['hi_aks']}); "
          f"ta {tot['ta_before']} -> {tot['ta_after']} (+{tot['ta_aks']})")
    for k, c in report.items():
        print(f"  {k:26s} rows {c['rows']:5d}  hi {c['hi_before']:5d} -> {c['hi_after']:5d}  ta {c['ta_before']:5d} -> {c['ta_after']:5d}")
    lines = [f"# Aksharantar fill of `{in_dir}`", "", f"Licence of the lexicon: {LICENCE}.", "",
             "| file | rows | hi before | hi after | ta before | ta after |", "|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {k} | {c['rows']} | {c['hi_before']} | {c['hi_after']} | {c['ta_before']} | {c['ta_after']} |" for k, c in report.items()]
    lines += [f"| total | {tot['rows']} | {tot['hi_before']} | {tot['hi_after']} | {tot['ta_before']} | {tot['ta_after']} |"]
    (out_dir / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------- held-out quality

def heldout_rows(gaz_dirs: list[Path], lang: str, lex: dict[str, str]) -> list[tuple]:
    """(file, qid, en, label, aks) for every entry with a Wikidata label in `lang` (native script only), aks = "" if not composable"""
    out = []
    for d in gaz_dirs:
        for p in sorted(Path(d).glob("*.tsv")):
            header, rows = read_tsv(p)
            v2 = "hi_src" in header
            for r in dict_rows(header, rows):
                if is_label(r, lang, v2) and has_native(r[lang], lang):
                    out.append((p.stem, r.get("qid", ""), r["en"], r[lang], compose(r["en"], lex)))
    return out


def score(rows: list[tuple]) -> dict:
    cov = [(lab, aks) for _, _, _, lab, aks in rows if aks]
    return {"n": len(rows), "composable": len(cov), "coverage": len(cov) / len(rows) if rows else float("nan"),
            "exact": sum(a == b for a, b in cov) / len(cov) if cov else float("nan"), "cer": cer(cov)}


def cmd_heldout(gaz_dirs: list[Path], lex_dir: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    res, lines = {}, ["# Aksharantar held-out check", "",
                      "Entries that have a Wikidata hi / ta label, composed from the `en` label while ignoring the label. Coverage = share "
                      "fully composable; exact and CER (micro, characters of the label) over the composable ones.", ""]
    for l in LANGS:
        rows = heldout_rows(gaz_dirs, l, load_lex(lex_dir, l))
        with open(out / f"heldout_{l}.tsv", "w", encoding="utf-8") as f:
            f.write("qid\ten\tlabel\taks\n")
            for _, q, en, lab, aks in rows:
                f.write(f"{q}\t{en}\t{lab}\t{aks}\n")
        res[l] = score(rows)
        lines += [f"## {l}", "", f"{res[l]['n']} labelled entries; coverage {res[l]['coverage']:.3f}, exact {res[l]['exact']:.3f}, "
                  f"CER {res[l]['cer']:.3f}", "", "| file | entries | coverage | exact | CER |", "|---|---:|---:|---:|---:|"]
        for fl in sorted({r[0] for r in rows}):
            s = score([r for r in rows if r[0] == fl])
            lines.append(f"| {fl} | {s['n']} | {s['coverage']:.3f} | {s['exact']:.3f} | {s['cer']:.3f} |")
        lines.append("")
        print(f"heldout {l}: {res[l]}")
    (out / "heldout_stats.md").write_text("\n".join(lines), encoding="utf-8")
    return res


# ---------------------------------------------------------------- merge

def read_heldout(path: Path) -> dict[tuple, tuple]:
    """(qid or en, label) -> prediction from a held-out TSV: header holds `label` and a prediction column (`aks`, `gemma` or `pred`);
    key = (qid if present else en)"""
    header, rows = read_tsv(path)
    pc = next(c for c in ("aks", "gemma", "pred", "prediction") if c in header)
    out = {}
    for r in dict_rows(header, rows):
        out[(r.get("qid") or r["en"], r["label"])] = r[pc]
    return out


def choose_winner(aks_rows: dict, gemma_rows: dict) -> dict:
    """lower CER on the same entries (both predicted) -> 'aks' | 'gemma'; numbers for SOURCES.md"""
    keys = [k for k in aks_rows if aks_rows[k] and gemma_rows.get(k)]
    a = cer([(k[1], aks_rows[k]) for k in keys])
    g = cer([(k[1], gemma_rows[k]) for k in keys])
    return {"n": len(keys), "aks_cer": a, "gemma_cer": g, "winner": "aks" if not g < a else "gemma"}     # ties (and no data) -> aks


def cmd_merge(base: Path, out: Path, aks: Path | None, gemma: Path | None, aks_heldout: Path | None, gemma_heldout: Path | None,
              winner: dict[str, str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    numbers = {}
    for l in LANGS:
        if l in winner:
            numbers[l] = {"winner": winner[l], "forced": True}
        elif gemma and gemma_heldout and aks_heldout:
            numbers[l] = choose_winner(read_heldout(aks_heldout / f"heldout_{l}.tsv"), read_heldout(Path(gemma_heldout) / f"heldout_{l}.tsv")
                                       if Path(gemma_heldout).is_dir() else read_heldout(Path(gemma_heldout)))
        else:
            numbers[l] = {"winner": "aks"}
    count = collections.Counter()
    table = {}
    for p in sorted(Path(base).glob("*.tsv")):
        header, rows = read_tsv(p)
        v2 = "hi_src" in header
        header, rows = with_cols(header, rows, ["hi_src", "ta_src", "hi_alt", "ta_alt"])
        ix = {c: i for i, c in enumerate(header)}
        fills = {}
        for name, d in (("aks", aks), ("gemma", gemma)):
            if d and (Path(d) / p.name).exists():
                h2, r2 = read_tsv(Path(d) / p.name)
                fills[name] = {(r["qid"], r["en"]): r for r in dict_rows(h2, r2)}
        for r in rows:
            key = (r[ix["qid"]], r[ix["en"]])
            for l in LANGS:
                if r[ix[l]]:
                    if is_wikidata({l: r[ix[l]], f"{l}_src": r[ix[f"{l}_src"]]}, l, v2):
                        count[(p.stem, l, "wikidata")] += 1
                    else:
                        count[(p.stem, l, "kept")] += 1
                    continue
                cand = {n: f[key][l] for n, f in fills.items() if key in f and f[key].get(l) and f[key].get(f"{l}_src") == n}
                if not cand:
                    count[(p.stem, l, "empty")] += 1
                    continue
                win = numbers[l]["winner"]
                use = win if win in cand else next(iter(cand))
                r[ix[l]], r[ix[f"{l}_src"]] = cand[use], use
                other = [v for n, v in cand.items() if n != use and v != cand[use]]
                if other:
                    r[ix[f"{l}_alt"]] = other[0]
                    count[(p.stem, l, "alt")] += 1
                count[(p.stem, l, use)] += 1
        table[p.stem] = len(rows)
        write_tsv(out / p.name, header, rows)
    write_merge_sources(out, base, aks, gemma, numbers, count, table)
    tot = collections.Counter()
    for (_, l, k), v in count.items():
        tot[(l, k)] += v
    print(f"merge -> {out}: " + "; ".join(f"{l} {k} {v}" for (l, k), v in sorted(tot.items())))


def write_merge_sources(out: Path, base, aks, gemma, numbers: dict, count, table) -> None:
    lines = ["# Merged gazetteer: Wikidata + Aksharantar + Gemma", "", f"Built {dt.date.today()}. Base (Wikidata, never overwritten): `{base}`; "
             f"aks fill: `{aks}`; gemma fill: `{gemma}`. Aksharantar licence: {LICENCE}.", "",
             "Precedence: a Wikidata value (src label / alias / wiki / mr / ne, or any value of a 7-column file) always wins. For an entry "
             "Wikidata does not have, the fill method with the lower CER on the SAME held-out entries wins per script; the other spelling "
             "is kept in `hi_alt` / `ta_alt`. With no gemma fill, aks only.", "", "| script | winner | entries compared | aks CER | gemma CER |",
             "|---|---|---:|---:|---:|"]
    for l, n in numbers.items():
        lines.append(f"| {l} | {n['winner']}{' (forced)' if n.get('forced') else ''} | {n.get('n', '')} | "
                     f"{n['aks_cer']:.3f} | {n['gemma_cer']:.3f} |" if "aks_cer" in n else f"| {l} | {n['winner']}{' (forced)' if n.get('forced') else ''} | | | |")
    lines += ["", "| file | script | wikidata | aks | gemma | other kept | empty | alt filled |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for f in sorted(table):
        for l in LANGS:
            g = lambda k: count[(f, l, k)]
            lines.append(f"| {f} | {l} | {g('wikidata')} | {g('aks')} | {g('gemma')} | {g('kept')} | {g('empty')} | {g('alt')} |")
    (out / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("lexicon"); a.add_argument("--raw", type=Path, default=AKS_DIR / "raw"); a.add_argument("--out", type=Path, default=AKS_DIR)
    a = sub.add_parser("heldout"); a.add_argument("gaz", type=Path, nargs="+"); a.add_argument("--lex", type=Path, default=AKS_DIR)
    a.add_argument("--out", type=Path, default=AKS_DIR)
    a = sub.add_parser("fill"); a.add_argument("in_dir", type=Path); a.add_argument("out_dir", type=Path); a.add_argument("--lex", type=Path, default=AKS_DIR)
    a = sub.add_parser("merge"); a.add_argument("base", type=Path); a.add_argument("out", type=Path)
    a.add_argument("--aks", type=Path); a.add_argument("--gemma", type=Path); a.add_argument("--aks-heldout", type=Path, default=AKS_DIR)
    a.add_argument("--gemma-heldout", type=Path, help="folder with heldout_{hi,ta}.tsv or one file (qid en label gemma)")
    a.add_argument("--winner", default="", help="force, e.g. hi=aks,ta=gemma")
    args = ap.parse_args(argv)
    if args.cmd == "lexicon":
        cmd_lexicon(args.raw, args.out)
    elif args.cmd == "heldout":
        cmd_heldout(args.gaz, args.lex, args.out)
    elif args.cmd == "fill":
        cmd_fill(args.in_dir, args.out_dir, args.lex)
    else:
        win = dict(kv.split("=") for kv in args.winner.split(",") if kv)
        cmd_merge(args.base, args.out, args.aks, args.gemma, args.aks_heldout, args.gemma_heldout, win)


if __name__ == "__main__":
    main(sys.argv[1:])
