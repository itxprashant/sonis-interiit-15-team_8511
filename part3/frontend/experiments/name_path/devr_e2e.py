"""dev-R tune, C3 tagger labels (bench run np_C3_devr_tune: items, tag, xlit): (1) what the tagger calls each gold name word
(F4: NAME in the pair's language, NAME.en, plain, other); (2) the names score (name_said per gold name, as the bench) with the
current name path vs the rule, decode (gold labels) and e2e (tagger labels), names table as shipped and without the eval pool.

    python -m frontend.experiments.name_path.devr_e2e --run outputs/name_path/devr_tune_c3 --xlit-dir models/indicxlit_dl
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from frontend.experiments.name_path.probe import add_phrase_keys, add_stem_keys
from frontend.experiments.name_path.rule import make_current_translit, make_rule_translit, table_without_eval_pool


def _cls(lab):
    if "NAME" in lab:
        return "NAME." + lab.rsplit(".", 1)[-1] if "." in lab else "NAME"
    if "-" in lab:
        return "fact:" + lab.split("-", 1)[1].split(".")[0]
    return "plain:" + lab


def tag_stats(items, labels):
    """per gold NAME word: the tagger's class, by pair and by the gold NAME language"""
    c = Counter()
    for it in items:
        tl = labels[it["id"]]
        for g, t in zip(it["gold_labels"], tl):
            if "NAME" not in g:
                continue
            glang = g.rsplit(".", 1)[-1]
            t = _cls(t)
            kind = ("NAME.own" if t in ("NAME.hi", "NAME.ta") else t)
            c[(it["pair"], glang, kind)] += 1
    for pair in ("hi-en", "ta-en"):
        for glang in ("hi", "ta", "en"):
            row = {k[2]: v for k, v in c.items() if k[0] == pair and k[1] == glang}
            n = sum(row.values())
            if n:
                top = ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in sorted(row.items(), key=lambda x: -x[1])[:6])
                print(f"  {pair} gold NAME.{glang}: {n} words -> {top}")


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s or "").replace("़", "").replace("ँ", "ं")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def exact_native(gold: str, surface, text: str) -> bool:
    """the gold native spelling is in the spoken text (nukta and chandrabindu folded): the fuzzy bench score (sound key, partial
    ratio 80) is 0.98+ for every arm and hides spelling changes (run 8)"""
    g = _fold(gold)
    return bool(g) and g in _fold(text)


def score_names(items, label_of, xlit_of, nt, rule_on, scorers, phrases=None):
    from frontend.renderer.pipeline import SpanFrontend, StoredTags, StoredXlit
    from frontend.renderer.pipeline import LiveXlit  # noqa: F401  (the live path recomputes names below)
    ok, n = [0] * len(scorers), 0
    texts = {}
    for it in items:
        if not it["names"]:
            continue
        labs = label_of(it)
        x = dict(xlit_of(it))
        names = {}
        for w, lab in zip(it["words"], labs):
            core = w.strip(".,!?;:()\"'“”‘’")
            if "NAME" in lab and core and any(ch.isascii() and ch.isalpha() for ch in core) and not lab.endswith(".en"):
                names[core] = nt(core, it["pair"][:2])
        x["names"] = add_stem_keys(names, nt, it["pair"][:2]) if rule_on else names
        if phrases:
            add_phrase_keys(x["names"], it["words"], labs, it["pair"][:2], phrases)
        fe = SpanFrontend(StoredTags({it["id"]: labs}), xlit=StoredXlit({it["id"]: x}), sanitize=False)
        text = fe.render_item(it["id"], it["text"], it["pair"])
        texts[it["id"]] = text
        for nm in it["names"]:
            n += 1
            for j, sc in enumerate(scorers):
                ok[j] += sc(nm.get("native") or "", nm.get("surface"), text)
    return [o / max(1, n) for o in ok], n, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--xlit-dir", required=True)
    ap.add_argument("--device", default="cpu", help="IndicXlit device (cuda on a cluster GPU node)")
    ap.add_argument("--lexicon", default="", help="lexicon.json (lexicon.py): adds the rule+lex arm")
    ap.add_argument("--phrases", default="", help="phrases.json (lexicon.py): adds the +run arm (phrases and positional St; with --lexicon)")
    a = ap.parse_args()
    lex = json.loads(Path(a.lexicon).read_text(encoding="utf-8")) if a.lexicon else None
    phr = json.loads(Path(a.phrases).read_text(encoding="utf-8")) if a.phrases else None
    from eval.scoring.p3_score import name_said
    from frontend.common import names
    from frontend.common.xlit_rerank import Transliterator
    run = Path(a.run)
    items = [it for it in json.load(open(run / "items.json", encoding="utf-8"))["items"] if it.get("split") == "tune"]
    labels = json.load(open(run / "labels_tagger.json", encoding="utf-8"))["labels"]
    xl = {k: json.load(open(run / f"xlit_{k}.json", encoding="utf-8"))["xlit"] for k in ("decode", "e2e")}
    print(f"== dev-R tune: {len(items)} replies, {sum(len(i['names']) for i in items)} gold names")
    print("-- what C3 calls the gold name words (F4)")
    tag_stats(items, labels)
    tl = Transliterator(a.xlit_dir, mlm=None, device=a.device)
    native_only = lambda g, s, t: name_said(g, None, t)
    for tname, table in (("shipped", names.native), ("no_eval_pool", table_without_eval_pool())):
        for level, label_of in (("decode", lambda it: it["gold_labels"]), ("e2e", lambda it: labels[it["id"]])):
            res = {}
            arms = [("current", make_current_translit(tl, table), False, None), ("rule", make_rule_translit(tl, table), True, None)]
            if lex:
                arms.append(("rule+lex", make_rule_translit(tl, table, lexicon=lex), True, None))
                if phr:
                    arms.append(("+run", make_rule_translit(tl, table, lexicon=lex), True, phr))
            for arm, nt, on, ph in arms:
                (s_bench, s_nat, s_ex), n, texts = score_names(items, label_of, lambda it, lv=level: xl[lv][it["id"]], nt, on,
                                                               [name_said, native_only, exact_native], ph)
                res[arm] = texts
                print(f"  table={tname:13s} {level:6s} {arm:8s} names said (bench: native or Latin) {s_bench:.3f}  native only {s_nat:.3f}"
                      f"  exact native {s_ex:.3f}  n={n}")
            diff = [k for k in res["current"] if len({res[a][k] for a in res}) > 1]
            print(f"    replies that differ: {len(diff)}")
            for k in diff[:25]:
                print(f"      {k}" + "".join(f"\n        {a:8s} {res[a][k]}" for a in res))


if __name__ == "__main__":
    main()
