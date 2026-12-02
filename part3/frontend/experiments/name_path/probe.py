"""The name rule vs the current name path (README): red-team probes, dev-R tune names, gazetteer exposure + audit sample.

    python -m frontend.experiments.name_path.probe --xlit-dir models/indicxlit_dl [--parts probes,devr,gaz] [--out outputs/name_path]

CPU only (IndicXlit; the name path never uses MuRIL). Reads dev-R ``tune`` rows only.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from contextlib import contextmanager
from pathlib import Path

from frontend.experiments.name_path.probes import PROBES
from frontend.experiments.name_path.rule import STEPS, make_current_translit, make_rule_translit, table_without_eval_pool
from shared.paths import ROOT as REPO_ROOT

nfc = lambda s: unicodedata.normalize("NFC", s)
_STRIP = ".,!?;:()\"'“”‘’"


def add_stem_keys(names: dict, nt, lang: str) -> dict:
    """The seam fix: the renderer splits a glued ending off a span (Kamal-kku -> Kamal + kku, ``render.split_ending``) and looks
    the name up by its stem; LiveXlit keys the whole word, so the stem misses and stays Latin. Also key every stem."""
    from frontend.renderer.render import split_ending
    for core in list(names):
        stem, ending = split_ending(core)
        if ending and stem and stem not in names:
            names[stem] = nt(stem, lang)
    return names


@contextmanager
def stem_keys(on: bool):
    """LiveXlit also keys the stem of a word with a glued ending (``add_stem_keys``); off = the shipped LiveXlit"""
    from frontend.renderer import pipeline as P
    orig = P.LiveXlit._one

    def patched(self, words, labels, pair):
        x = orig(self, words, labels, pair)
        add_stem_keys(x["names"], self.name_translit, P.XLIT_AS.get(P.scripts.of_pair(pair), P.scripts.of_pair(pair)))
        return x
    if on:
        P.LiveXlit._one = patched
    try:
        yield
    finally:
        P.LiveXlit._one = orig


def load_lexicon(out: Path, name: str = "lexicon.json") -> dict | None:
    """OUT/lexicon.json or OUT/phrases.json (``lexicon.py``, built from the non-held-out entities), None when absent"""
    p = out / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def add_phrase_keys(names: dict, words, labels, lang: str, phrases: dict) -> dict:
    """Over each run of NAME words (not .en): what the run fixes overrides the per-word reading (``rule.run_readings``: a
    gazetteer phrase, Anna Nagar -> அண்ணா நகர்; St before a name Saint, after one Street; Gate No. 4 -> Number)"""
    from frontend.experiments.name_path.rule import run_readings
    run: list[tuple[str, str]] = []
    for w, lab in list(zip(words, labels)) + [("", "O")]:
        core = w.strip(_STRIP)
        if "NAME" in lab and not lab.endswith(".en") and re.search("[A-Za-z0-9]", core):
            run.append((core, w))
            continue
        if len(run) > 1:
            cores = [c for c, _ in run]
            for core_, reading in zip(cores, run_readings(cores, lang, phrases, [x for _, x in run])):
                if reading and re.search("[A-Za-z]", core_):
                    names[core_] = reading
        run = []
    return names


@contextmanager
def phrase_keys(phrases: dict | None):
    """LiveXlit also reads runs of NAME words (``add_phrase_keys``); None = off"""
    from frontend.renderer import pipeline as P
    orig = P.LiveXlit._one

    def patched(self, words, labels, pair):
        x = orig(self, words, labels, pair)
        add_phrase_keys(x["names"], words, labels, P.XLIT_AS.get(P.scripts.of_pair(pair), P.scripts.of_pair(pair)), phrases)
        return x
    if phrases:
        P.LiveXlit._one = patched
    try:
        yield
    finally:
        P.LiveXlit._one = orig


def run_probes(tl, out):
    from frontend.renderer.pipeline import SpanFrontend, StoredTags
    lex, ph = load_lexicon(out), load_lexicon(out, "phrases.json")
    arms = [("current", None, False, None), ("rule", make_rule_translit(tl), True, None)]
    if lex:
        arms.append(("rule+lex", make_rule_translit(tl, lexicon=lex), True, None))
    if lex and ph:
        arms.append(("+run", make_rule_translit(tl, lexicon=lex), True, ph))
    rows = []
    for raw, labs, pair, what in PROBES:
        assert len(raw.split()) == len(labs), raw
        got = {}
        for arm, nt, on, phr in arms:
            with stem_keys(on), phrase_keys(phr):
                fe = SpanFrontend(StoredTags({0: labs}), translit=tl, name_translit=nt, sanitize=False)
                got[arm] = fe(raw, pair)
        rows.append({"what": what, "raw": raw, "pair": pair, **got})
        mark = "  " if len(set(got.values())) == 1 else "* "
        prev = got["rule"]
        extra = ""
        for arm in [a[0] for a in arms[2:]]:
            if got[arm] != prev:
                extra += f"\n     {arm:8s} {got[arm]}"
            prev = got[arm]
        print(f"{mark}[{what}] {raw}\n     cur  {got['current']}\n     rule {got['rule']}{extra}")
    (out / "probes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def _words_of(core):
    return [w.strip(_STRIP) for w in core.split() if w.strip(_STRIP)]


def run_devr(tl, out):
    """dev-R tune name spans with a Latin surface: current vs rule, table as shipped / without the eval pool"""
    from eval.scoring.p3_score import cer, name_said
    from frontend.common import names
    rows = [json.loads(x) for x in open(REPO_ROOT / "eval/data/devr/final.jsonl", encoding="utf-8")]
    spans = [(r["pair"][:2], n["surface"], nfc(n.get("native") or "")) for r in rows if r.get("split") == "tune"
             for n in r["names"] if re.search("[A-Za-z]", n["surface"]) and n.get("native")]
    print(f"\n== dev-R tune: {len(spans)} Latin name spans")
    res, changed = {}, []
    lex = load_lexicon(out)
    for tname, table in (("shipped", names.native), ("no_eval_pool", table_without_eval_pool())):
        arms = {"current": make_current_translit(tl, table), "rule": make_rule_translit(tl, table)}
        if lex:
            arms["rule+lex"] = make_rule_translit(tl, table, lexicon=lex)
        ph = load_lexicon(out, "phrases.json")
        for arm, nt in arms.items():
            outs = [" ".join(nt(w, lang) for w in _words_of(s)) for lang, s, _ in spans]
            if arm == "rule+lex" and ph:                       # + the phrase table over the span (printed as a separate line)
                from frontend.experiments.name_path.rule import run_readings
                po = [" ".join(r or nt(w, lang) for w, r in zip(_words_of(s), run_readings(_words_of(s), lang, ph)))
                      for lang, s, _ in spans]
                print(f"  table={tname:13s} +run     exact {sum(nfc(o) == g for o, (_, _, g) in zip(po, spans)) / len(spans):.3f}"
                      f"  phrase hits {sum(a != b for a, b in zip(po, outs))}")
            ex = sum(nfc(o) == g for o, (_, _, g) in zip(outs, spans)) / len(spans)
            said = sum(name_said(g, None, o) for o, (_, _, g) in zip(outs, spans)) / len(spans)
            c = sum(cer(g, o) for o, (_, _, g) in zip(outs, spans)) / len(spans)
            res[(tname, arm)] = outs
            print(f"  table={tname:13s} {arm:8s} exact {ex:.3f}  said {said:.3f}  CER {c:5.1f}")
        lx = res.get((tname, "rule+lex"), res[(tname, "rule")])
        for (lang, s, g), a, b, c in zip(spans, res[(tname, "current")], res[(tname, "rule")], lx):
            if len({a, b, c}) > 1:
                changed.append({"table": tname, "lang": lang, "surface": s, "gold": g, "current": a, "rule": b, "rule_lex": c,
                                "said_cur": name_said(g, None, a), "said_rule": name_said(g, None, b),
                                "said_lex": name_said(g, None, c)})
    for c in changed:
        print(f"  changed [{c['table']}] {c['surface']} gold {c['gold']} | cur {c['current']} ({c['said_cur']}) -> rule {c['rule']} "
              f"({c['said_rule']}) -> +lex {c['rule_lex']} ({c['said_lex']})")
    (out / "devr_changed.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in changed), encoding="utf-8")


GAZ_FILES = ("org_in", "place_in", "place_wd_in", "work_wd_in", "work_in", "person_wd_in", "person_india", "org_global_wd_in_brands")


def run_gaz(tl, out, top=2000, sample=40):
    """Indian gazetteer entities: how many read differently under the rule, per step, and an audit sample"""
    from dataset_generation.data.final_v7 import gazetteer as G
    from shared.rng import rng_for
    folders = [REPO_ROOT / "outputs/gazetteer_v1_merged", REPO_ROOT / "outputs/wiki_lists/gazetteer_wd"]
    ents = []
    for fd in folders:
        for p in sorted(fd.glob("*.tsv")):
            if not p.stem.startswith(GAZ_FILES):
                continue
            rows = sorted(G.load_file(p), key=lambda r: -int(r.get("sitelinks") or 0))[:top]
            for r in rows:
                for la in ("hi", "ta"):
                    ents.append((p.stem, la, r["en"], nfc(r.get(la) or "")))
    print(f"\n== gazetteer: {len(ents)} (entity, lang) from {len(folders)} folders")
    cur = make_current_translit(tl)
    words = {(w, la) for _, la, en, _ in ents for w in _words_of(en)}
    for la in ("hi", "ta"):                                     # one batched IndicXlit call per language
        tl.candidates([w for w, l in words if l == la and re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", w)], la)
    full = make_rule_translit(tl)
    cur_out = [" ".join(cur(w, la) for w in _words_of(en)) for _, la, en, _ in ents]
    rule_out = [" ".join(full(w, la) for w in _words_of(en)) for _, la, en, _ in ents]
    diff = [i for i, (a, b) in enumerate(zip(cur_out, rule_out)) if a != b]
    print(f"  changed by the rule: {len(diff)} / {len(ents)}")
    from eval.scoring.p3_score import cer, name_said
    ref = [i for i in diff if ents[i][3]]                       # a Wikipedia / Wikidata spelling to compare with (some are translations)
    if ref:
        for arm, outs in (("current", cur_out), ("rule", rule_out)):
            said = sum(name_said(ents[i][3], None, outs[i]) for i in ref) / len(ref)
            c = sum(cer(ents[i][3], outs[i]) for i in ref) / len(ref)
            print(f"    changed rows with a reference spelling ({len(ref)}): {arm:8s} said {said:.3f}  CER {c:5.1f}")
    for step in STEPS:                                          # exposure per step: the rule with only this step off
        nt = make_rule_translit(tl, steps=tuple(s for s in STEPS if s != step))
        n = sum(" ".join(nt(w, ents[i][1]) for w in _words_of(ents[i][2])) != rule_out[i] for i in diff)   # (was the loop's last la, 2 Dec)
        print(f"    rows step {step:12s} decides: {n}")
    rng = rng_for("name_path", "gaz_audit", seed=4)
    pick = sorted(rng.sample(diff, min(sample, len(diff))))
    audit = [{"file": ents[i][0], "lang": ents[i][1], "en": ents[i][2], "wiki": ents[i][3], "current": cur_out[i],
              "rule": rule_out[i]} for i in pick]
    for a in audit:
        print(f"  [{a['file']} {a['lang']}] {a['en']} | cur {a['current']} | rule {a['rule']} | wiki {a['wiki']}")
    (out / "gaz_audit.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in audit), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlit-dir", required=True)
    ap.add_argument("--device", default="cpu", help="IndicXlit device (cuda on a cluster GPU node)")
    ap.add_argument("--parts", default="probes,devr,gaz")
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs/name_path"))
    a = ap.parse_args()
    from frontend.common.xlit_rerank import Transliterator
    tl = Transliterator(a.xlit_dir, mlm=None, device=a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = a.parts.split(",")
    if "probes" in parts:
        run_probes(tl, out)
    if "devr" in parts:
        run_devr(tl, out)
    if "gaz" in parts:
        run_gaz(tl, out)


if __name__ == "__main__":
    main()
