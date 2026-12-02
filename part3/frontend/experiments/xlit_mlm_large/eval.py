"""Dakshina dev word exact match of IndicXlit + MuRIL rerank, per MLM and LAM (README.md).

    python -m frontend.experiments.xlit_mlm_large.eval --dakshina DIR --xlit XLIT_DIR --mlm base=PATH --mlm large=PATH [--n 400]
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata

from frontend.common.xlit_rerank import Transliterator

STRIP = re.compile(r"[^\wऀ-ॿ஀-௿]+")
nfc = lambda s: unicodedata.normalize("NFC", s)


def pairs(d, lang, n):
    rom = open(f"{d}/{lang}/romanized/{lang}.romanized.rejoined.dev.roman.txt", encoding="utf-8").read().splitlines()
    nat = open(f"{d}/{lang}/romanized/{lang}.romanized.rejoined.dev.native.txt", encoding="utf-8").read().splitlines()
    out = []
    for r, t in zip(rom, nat):
        rw, tw = r.split(), t.split()
        if len(rw) == len(tw) and 3 <= len(rw) <= 30: out.append((rw, tw))
        if len(out) >= n: break
    return out


def score(tl, data, lang):
    ok = tot = 0; t0 = time.time()
    for rw, tw in data:
        got = tl.reply(rw, [lang] * len(rw))
        for g, w, t in zip(got, rw, tw):
            g = g if g is not None else w
            tot += 1; ok += nfc(STRIP.sub("", g)) == nfc(STRIP.sub("", t))
    return round(100 * ok / max(tot, 1), 2), round(1000 * (time.time() - t0) / max(len(data), 1), 1), tot


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dakshina", required=True); ap.add_argument("--xlit", required=True)
    ap.add_argument("--mlm", action="append", required=True, help="name=path"); ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--lams", default="0.2"); ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = {}
    data = {lang: pairs(a.dakshina, lang, a.n) for lang in ("hi", "ta")}
    for spec in a.mlm:
        name, path = spec.split("=", 1)
        tl = Transliterator(a.xlit, mlm=path)
        for lam in [float(x) for x in a.lams.split(",")]:
            tl.lam = lam
            for lang, d in data.items():
                acc, ms, n = score(tl, d, lang)
                res[f"{name}|lam{lam}|{lang}"] = {"word_exact": acc, "ms_per_sentence": ms, "words": n}
                print(f"{name:6s} lam {lam:<5} {lang}: word exact {acc:6.2f}%  ({n} words, {ms} ms/sentence)", flush=True)
        del tl
    top1 = Transliterator(a.xlit, mlm=None)
    for lang, d in data.items():
        acc, ms, n = score(top1, d, lang)
        res[f"top1|{lang}"] = {"word_exact": acc}; print(f"top1 (no rerank) {lang}: {acc}%", flush=True)
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
