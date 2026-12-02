"""Write the name reader's gazetteer tables (``name_lexicon.tsv``, ``name_phrases.tsv``) from the name-path study's output.

    python -m frontend.experiments.name_path.lexicon --xlit-dir $XLIT_MODEL_DIR --device cuda --world hi   # on the cluster (round.sh, STEPS=lex)
    python -m frontend.data.build_name_lexicon --src outputs/name_path                                     # lexicon.json, phrases.json -> TSV
    python -m frontend.data.build_name_lexicon --src outputs/name_path --gemma     # lexicon_gemma.json, phrases_gemma.json (round 10)

The study votes them from the gazetteer's reference spellings, Wikidata labels (CC0) and Wikipedia article titles (CC BY-SA 4.0) of
``outputs/gazetteer_v1_merged`` and ``outputs/wiki_lists/gazetteer_wd`` (``dataset_generation/data/final_v7/MANIFEST.md``), and
(``--gemma``, round 10) fills the keys they leave out with the Gemma 4 31B-it spellings of ``spell_names``: a reference spelling
always wins. No Aksharantar spelling, no hand-typed name. Every entity counts (the held-out split is for the study's scores only).
The tables hold proper nouns only (Member A, 2 Dec): a common English word (``en_common.txt``: pay, gate, bank) is no lexicon key,
and a phrase of common words only (yours truly) is no phrase; IndicXlit reads them (``proper_only``; Google Pay: Gemma's पाय was
Pay in a foreign name). A Gemma-only word that ``function_words.tsv`` spells otherwise is left out (``gap_guard``: a chat word the
tagger calls NAME, hame, bahar, keeps the reading it had without the fill), and so is a Gemma-only row that spells a word as
``name_audit_drop.tsv`` lists (``audit_drop``: an audit of the fill's English words). Shipped tables: 2 Dec, ``docs/LOGBOOK.md``.
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

from shared.paths import FRONTEND_DATA, ROOT

HEAD = {
    "name_lexicon.tsv": "Latin name word -> its spelling in the reply's script, by majority over the gazetteer's titles",
    "name_phrases.tsv": "a whole gazetteer title of two words or more (key: its words lower-cased, edge dots and apostrophes off)",
}


SOURCES = "Wikidata labels (CC0) and Wikipedia titles (CC BY-SA 4.0)"


def write(table: dict[str, dict[str, str]], name: str, sources: str = SOURCES) -> int:
    rows = sorted((lang, k, unicodedata.normalize("NFC", v)) for lang, d in table.items() for k, v in d.items())
    assert all("\t" not in k + v and "\n" not in k + v for _, k, v in rows)
    lines = [f"# {HEAD[name]}.",
             f"# Built by frontend/data/build_name_lexicon.py from {sources}.",
             "# Reader: frontend/common/name_reader.py. Do not edit by hand: rebuild.",
             "lang\tlatin\tnative"] + ["\t".join(r) for r in rows]
    (FRONTEND_DATA / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


def chat_words() -> dict[str, dict[str, str]]:
    """{lang: {roman: native}}: function_words.tsv, a romanised chat word's own spelling"""
    out: dict[str, dict[str, str]] = {}
    for line in (FRONTEND_DATA / "function_words.tsv").read_text(encoding="utf-8").splitlines():
        c = line.split("\t")
        if not line.startswith("#") and len(c) >= 3 and c[0] != "roman":
            out.setdefault(c[1], {})[c[0].lower()] = unicodedata.normalize("NFC", c[2])
    return out


def common_english() -> frozenset[str]:
    """en_common.txt: the common English words (wordfreq Zipf >= 4; ``build_en_words --common``)"""
    return frozenset(w for w in (FRONTEND_DATA / "en_common.txt").read_text(encoding="utf-8").splitlines() if w and w[0] != "#")


def gap_guard(ref: dict, filled: dict, chat: dict, common: frozenset[str] = frozenset()) -> dict:
    """``filled`` less the keys ``ref`` lacks that ``chat`` spells otherwise (hame: Gemma's name हामे, the chat word हमें) or
    that ``common`` holds (pay: Gemma's पाय, a foreign name's Pay; IndicXlit reads the English word)"""
    nfc = lambda s: unicodedata.normalize("NFC", s)                       # noqa: E731
    return {lang: {k: v for k, v in d.items()
                   if k in ref.get(lang, {}) or (k not in common and nfc(v) == chat.get(lang, {}).get(k, nfc(v)))}
            for lang, d in filled.items()}


def proper_only(table: dict, common: frozenset[str]) -> dict:
    """``table`` less its rows whose every word is a common English word: a lexicon key that is one (pay), a phrase of them only
    (yours truly); Google Pay stays a phrase"""
    return {lang: {k: v for k, v in d.items() if not all(w in common for w in k.split())} for lang, d in table.items()}


def audit_drops() -> frozenset[tuple[str, str, str]]:
    """name_audit_drop.tsv: {(lang, latin word, native spelling)}, the Gemma spellings an audit judged wrong"""
    rows = (line.split("\t") for line in (FRONTEND_DATA / "name_audit_drop.tsv").read_text(encoding="utf-8").splitlines()
            if line and line[0] != "#" and not line.startswith("lang\t"))
    return frozenset((r[0], r[1], unicodedata.normalize("NFC", r[2])) for r in rows)


def audit_drop(ref: dict, filled: dict, drops: frozenset[tuple[str, str, str]]) -> dict:
    """``filled`` less the rows ``ref`` lacks that spell a word as ``drops`` lists (a lexicon key, or one word of a phrase)"""
    nfc = lambda s: unicodedata.normalize("NFC", s)                       # noqa: E731
    return {lang: {k: v for k, v in d.items()
                   if k in ref.get(lang, {}) or not any((lang, w, s) in drops for w, s in zip(k.split(), nfc(v).split()))}
            for lang, d in filled.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "outputs/name_path"), help="folder with the study's lexicon.json and phrases.json")
    ap.add_argument("--gemma", action="store_true", help="the tables with the Gemma fill in their gaps (lexicon_gemma.json, "
                    "phrases_gemma.json)")
    a = ap.parse_args()
    src, sfx = Path(a.src), "_gemma" if a.gemma else ""
    sources = SOURCES + ("; Gemma 4 31B-it spellings (spell_names) where they have none" if a.gemma else "")
    load = lambda name: json.loads((src / name).read_text(encoding="utf-8"))          # noqa: E731
    common = common_english()
    for stem, tsv in (("lexicon", "name_lexicon.tsv"), ("phrases", "name_phrases.tsv")):
        table = load(f"{stem}{sfx}.json")
        steps = [("common English", lambda t: proper_only(t, common))]
        if a.gemma:
            ref = load(f"{stem}.json")
            if stem == "lexicon":
                steps.append(("chat words", lambda t: gap_guard(ref, t, chat_words())))
            steps.append(("audit", lambda t: audit_drop(ref, t, audit_drops())))
        for what, step in steps:
            kept = step(table)
            print(f"{stem}: left out ({what})", {lang: len(table[lang]) - len(kept[lang]) for lang in table})
            table = kept
        print(f"{tsv}: {write(table, tsv, sources)} rows")


if __name__ == "__main__":
    main()
