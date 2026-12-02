"""R3: readers written from answers. The questionnaire compiler's case lists (a pack's ``cases``) are emitted as rulebook
``reader(...)`` cases and put in place of the hand readers ``time`` and ``amount`` of Hindi and Tamil; the hand reader
stays, renamed ``*_hand``, as the last case's fallback. The renderer is then scored on gold spans.

    python -m eval.experiments.questionnaire.rulebook_readers --packs P_hi.json P_ta.json --name gemma_v3

Emission (``emit_reader``): conditions become rulebook expressions, the case's seen categories are added to its ``when``,
template atoms become calls of the language's numerals (``cardinal``, ``quantity``), and an atom's validity (an integer
for a cardinal, an idiom existing for a quantity) joins the ``when`` so the first case whose ``when`` holds can always
speak, as in ``Pack.read``. Cases that copy a written word or test written words (``copy``, ``nw``) have no equivalent in
a reader (readers see the value only) and are skipped and counted. Before scoring, every emitted case is run on the facts
of the answers behind it and must give the compiler's reading (``check``).

Runs each rulebook in its own process (``--rules``): the variant lives in a copy of ``frontend/common/reading/rules``.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from frontend.common.reading.verbalisers import tamil as TA

ROOT = Path(__file__).resolve().parents[3]
RULES = ROOT / "frontend" / "common" / "reading" / "rules"
FILE = {"time": "DATETIME.star", "amount": "MONEY.star"}
SCALES = '{"thousand": 1000, "lakh": 100000, "crore": 10000000, "million": 1000000, "billion": 1000000000}'
LETS = {
    "time": {"h12": "h % 12 if h % 12 else 12",
             "h24": "h if (not ap or h > 12) else (h % 12 + (12 if ap == 'pm' else 0))",
             "nh": "(h % 12 if h % 12 else 12) % 12 + 1",
             "hm": "((h % 12 if h % 12 else 12) + m / 60) if m in (0, 15, 30, 45) else None"},
    "amount": {"vv": "v + (paise or sub or 0) / 100",
               "full": "(v + (paise or sub or 0) / 100) * " + SCALES + ".get(scale, 1)"},
}
FIELD = {"time": {"h": "h", "m": "m", "h12": "h12", "h24": "h24", "nh": "nh", "hm": "hm", "h24p": "h24"},
         "amount": {"v": "vv", "full": "full"}}


class Skip(Exception):
    pass


EXTRA: dict = {}                               # let names an emitted case needs beyond LETS (filled by ``atom``)


def inline(expr: str, family: str) -> str:
    """The runtime evaluates ``when`` before ``let``: replace computed names by their expressions in a condition."""
    lets = LETS[family]
    return re.sub(r"\b(" + "|".join(sorted(lets, key=len, reverse=True)) + r")\b", lambda m: "(" + lets[m.group(1)] + ")",
                  expr)


def cond(name: str, family: str) -> str | None:
    """A compiler condition name -> a rulebook expression (None = always)."""
    if name == "true":
        return None
    parts = []
    for p in name.split(" & "):
        if p.startswith("nw"):
            raise Skip("tests written words")
        if family == "time":
            m = re.fullmatch(r"(m|h12)==(\d+)", p)
            if m:
                parts.append(f"{m.group(1)} == {m.group(2)}")
            elif p == "m in q":
                parts.append("m in (15, 30, 45)")
            elif p == "m not in q0":
                parts.append("m not in (0, 15, 30, 45)")
            elif p == "h12 in 1,2":
                parts.append("h12 in (1, 2)")
            elif p in ("ap==am", "ap==pm"):
                parts.append(f'ap == "{p[-2:]}"')
            elif p == "ap none":
                parts.append("not ap")
            elif p == "ap set":
                parts.append("ap")
            elif p in ("h>12", "h<=12"):
                parts.append(p.replace(">", " > ").replace("<=", " <= "))
            elif p.startswith("h24 "):
                lo, hi = p[4:].split("-")
                parts.append(f"({lo} <= h24 and h24 <= {hi})")
            else:
                raise Skip("condition " + p)
        else:
            if p.startswith("scale=="):
                v = p[7:]
                parts.append("not scale" if v == "None" else f'scale == "{v}"')
            elif p.startswith("cur=="):
                v = p[5:]
                parts.append({"INR": '(not cur or cur == "INR")', "None": "False"}.get(v, f'cur == "{v}"'))
            elif p == "cur foreign":
                parts.append('(cur and cur != "INR")')
            elif p == "v int":
                parts.append("is_int(vv)")
            elif p == "v frac":
                parts.append("not is_int(vv)")
            elif p == "v half":
                parts.append("vv % 1 == 0.5")
            elif p == "v quarter":
                parts.append("vv % 1 in (0.25, 0.75)")
            elif p == "v 1dp":
                parts.append("(not is_int(vv) and round(vv, 1) == vv)")
            elif p == "v 2dp":
                parts.append("(round(vv, 1) != vv and round(vv, 2) == vv)")
            elif p == "full int":
                parts.append("is_int(full)")
            else:
                raise Skip("condition " + p)
    return " and ".join(parts)


def seen(env, family) -> str | None:
    """The categories a case's answers covered -> a condition (the case never applies outside them)."""
    if not env:
        return None
    out = []
    order = lambda vals: sorted(vals, key=lambda v: (v is not None, str(v)))   # a stable text: sets have no order
    for k, vals in sorted(env.items()):
        vals = order(vals)
        if family == "time":
            if k == "ap":
                out.append("(" + " or ".join("not ap" if v is None else f'ap == "{v}"' for v in vals) + ")")
            elif k == "mclass":
                m = {"0": "m == 0", "q": "m in (15, 30, 45)", "other": "m not in (0, 15, 30, 45)"}
                out.append("(" + " or ".join(m[v] for v in vals) + ")")
            elif k == "clock":
                c = {"12": "h <= 12", "24": "h > 12"}
                out.append("(" + " or ".join(c[v] for v in vals) + ")")
        else:
            if k == "scale":
                out.append("(" + " or ".join("not scale" if v is None else f'scale == "{v}"' for v in vals) + ")")
            elif k == "cur":
                out.append("(" + " or ".join({"INR": '(not cur or cur == "INR")', None: "False"}.get(v, f'cur == "{v}"')
                                             for v in vals) + ")")
            elif k == "vclass":
                c = {"int": "is_int(vv)", "frac": "not is_int(vv)"}
                out.append("(" + " or ".join(c[v] for v in vals) + ")")
    return " and ".join(out) or None


def atom(item, family, lang):
    """A template atom -> (template text, validity condition)."""
    _, name, arg = item
    f = FIELD[family].get(arg)
    if f is None:
        raise Skip("field " + arg)
    if name == "card":
        return f"{{cardinal(int({f}))}}", f"{f} != None and is_int({f})"
    if name == "qty":
        idx = 1 if lang == "en" else 0
        return (f"{{cardinal(int({f})) if is_int({f}) else quantity({f})[{idx}]}}",
                f"{f} != None and (is_int({f}) or len(quantity({f})) > 1)")
    if name == "dec":
        idx = 0 if lang == "en" else -1
        return f"{{quantity({f})[{idx}]}}", f"{f} != None and not is_int({f})"
    if name == "dp":
        if arg != "h24p" or lang not in ("hi", "ta"):
            raise Skip("part of day outside hi/ta")
        expr = ('daypart(h12, "am" if h24 < 12 else "pm")' if lang == "hi" else "daypart(h24).strip()")
        EXTRA["dp"] = expr
        return "{dp}", "(ap or h > 12)"
    if name in ("hourw", "halfw"):
        if lang != "ta":
            raise Skip(name + " outside Tamil")
        table = TA.HOUR if name == "hourw" else TA.HALF_HOUR
        lit = "{" + ", ".join(f'{k}: "{table[k]}"' for k in range(1, 13)) + "}"
        let = f"{name}_{f}"                       # a let name: say templates cannot hold a dict literal
        EXTRA[let] = f"{lit}[{f}] if {f} != None and 1 <= {f} and {f} <= 12 else None"
        return f"{{{let}}}", f"{f} != None and 1 <= {f} and {f} <= 12"
    raise Skip("atom " + name)


def emit_case(c, family, lang):
    if c["when"].find("@h12") >= 0:
        raise Skip("hour groups")
    texts, valid = [], []
    for it in c["template"]:
        if it[0] == "lit":
            if any(ch in it[1] for ch in '{}"\\'):
                raise Skip("literal with braces")
            texts.append(it[1])
        elif it[0] == "copy":
            raise Skip("copies a written word")
        else:
            t, v = atom(it, family, lang)
            texts.append(t)
            valid.append(v)
    whens = [x for x in (cond(c["when"], family), seen(c["seen"], family), *valid) if x]
    return inline(" and ".join(f"({w})" for w in whens), family) if whens else None, " ".join(texts)


def clock_cases(cases):
    """Time cases that can speak a bare clock time (no am/pm, 12-hour): the ones a `clock` reader can hold."""
    out = []
    for c in cases:
        env = c["seen"] or {}
        if env and (None not in env.get("ap", [None]) or "12" not in env.get("clock", ["12"])):
            continue
        if any(x in c["when"] for x in ("ap==", "ap set", "h>12")):
            continue
        out.append(c)
    return out


def emit_reader(family, lang, cases, source, target=None, fallback=None):
    """Starlark text of the generated reader, its case count, and the skipped cases with reasons."""
    lines, n, skipped = [], 0, []
    for _i, c in enumerate(cases):
        EXTRA.clear()
        try:
            when, say = emit_case(c, family, lang)
        except Skip as e:
            skipped.append((c["when"], c["say"], str(e)))
            continue
        lets = ", ".join(f'"{k}": {json.dumps(v, ensure_ascii=False)}' for k, v in {**LETS[family], **EXTRA}.items())
        n += 1
        lines.append(f"    # from {len(c['answers'])} answers, e.g. {', '.join(c['answers'][:3])}")
        w = f"when = {json.dumps(when, ensure_ascii=False)}, " if when else ""
        lines.append(f"    case({w}let = {{{lets}}}, say = {json.dumps(say, ensure_ascii=False)}),")
    name = target or ("time" if family == "time" else "amount")
    head = (f"\n# ---- generated by eval/experiments/questionnaire/rulebook_readers.py from {source}\n"
            f"# {n} cases from questionnaire answers; anything they do not cover falls back to the hand reader {name}_hand\n")
    if name == "clock":                       # args h (1-12), m: the bare clock time; the hand `time` composes the rest
        fb = fallback or "use('clock_hand', h, m)"
        body = 'reader("clock", args = ["h", "m"], cases = [\n' + "\n".join(lines) + f'\n    case(value = "{fb}"),\n])\n'
    else:
        fb = fallback or f"use('{name}_hand', spec)"
        body = f'reader("{name}", cases = [\n' + "\n".join(lines) + f'\n    case(value = "{fb}"),\n])\n'

    return head + body, n, skipped


def make_variant(packs, out: Path, clock_only=False):
    """A copy of the rules with the hand time/amount readers of each pack's native language replaced."""
    shutil.copytree(RULES, out, ignore=shutil.ignore_patterns("__pycache__"))
    report = {}
    for pk in packs:
        lang = pk["meta"]["pair"][:2]
        for family in ("time", "amount"):
            cases = pk["cases"].get(f"{family}/{lang}", [])
            name = "time" if family == "time" else "amount"
            if clock_only and family == "time":
                name, cases = "clock", clock_cases(cases)
            f = out / lang / FILE[family]
            s = f.read_text(encoding="utf-8")
            if f'reader("{name}", ' not in s:
                raise SystemExit(f"{f}: no reader {name}")
            s = s.replace(f'reader("{name}", ', f'reader("{name}_hand", ', 1)
            text, n, skipped = emit_reader(family, lang, cases, pk["meta"]["source"], target=name)
            f.write_text(s + text, encoding="utf-8")
            report[f"{lang}/{family}"] = {"cases": len(cases), "emitted": n, "skipped": skipped}
        if clock_only:
            continue                              # the hand `time` and `override` compose the clock reading
        # the language's override must not pre-empt a time reading with a hand rule (24-hour times read by the cases)
        lf = out / lang / "language.star"
        s = lf.read_text(encoding="utf-8")
        s = re.sub(r"\n    case\(when = 'type == \"time\"[^\n]*\n[^\n]*\),", "", s)
        lf.write_text(s, encoding="utf-8")
    return report


# ------------------------------------------------------------------------------------------- run inside one rulebook
def worker(a):
    import shared.paths as sp
    sp.READING_RULES = Path(a.rules)
    from eval.experiments.questionnaire import gold as G
    from frontend.common.reading.rulebook import rulebook
    rb = rulebook()
    out = {"check": [], "gold": []}
    if a.packs:
        from frontend.questionnaire.core import normalise_fact
        from frontend.questionnaire.pack import from_json
        for path in a.packs:
            with open(path, encoding="utf-8") as _fh:
                pkj = json.load(_fh)
            pk = from_json(pkj)
            lang = pkj["meta"]["pair"][:2]
            for family, name in (("time", "clock" if a.clock else "time"), ("amount", "amount")):
                for p, _t, sup, _env in pk.cases.get((family, lang), []):
                    for aid in sup[:6]:
                        ans = pkj["answers"][aid]
                        f = normalise_fact(family, ans["meaning"])
                        if f is None:
                            continue
                        hits = pk.written[family].match(ans["written"]) if family in pk.written else []
                        if not hits:
                            continue
                        fact, _ww = hits[0][1], hits[0][2]
                        want = pk.read(ans["written"], family, lang).text
                        spec = ({"type": "time", "h": fact["h"], "m": fact["m"], **({"ap": fact["ap"]} if fact["ap"] else {})}
                                if family == "time" else
                                {"type": "amount", "v": float(fact["v"]) if fact["v"] != int(fact["v"]) else int(fact["v"]),
                                 "scale": fact["scale"], **({"cur": fact["cur"]} if fact["cur"] not in (None, "INR") else {})})
                        if name == "clock" and (fact["ap"] or fact["h"] > 12):
                            continue
                        try:
                            with rb.trace() as ids:
                                got = (rb.reader(lang, name)(fact["h"], fact["m"]) if name == "clock"
                                       else rb.reader(lang, name)(spec))
                        except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
                            got, ids = f"ERR {e}", []
                        gen = any(re.fullmatch(rf"{lang}\.\w+\.{name}#\d+", i) for i in ids) and \
                            not any(f".{name}_hand#" in i for i in ids)
                        out["check"].append({"lang": lang, "family": family, "case": p, "written": ans["written"], "want": want,
                                                 "got": got, "generated": gen})
    for which in a.sets.split(","):
        for g in G.load(which):
            lang = g["lang"] if g["lang"] in ("hi", "ta", "en") else "en"
            name = ("clock" if a.clock else "time") if g["family"] == "time" else "amount"
            from frontend.common.reading import render as R
            t = {}
            try:
                r = R.render(g["surface"], G.span_labels(g), g["pair"], trace=t)
            except Exception:  # noqa: BLE001 - broad catch kept as in the run
                r = None
            ids = [i for x in t.get("rendered", []) for i in (x.get("rules") or [])]
            gen = any(re.fullmatch(rf"{lang}\.\w+\.{name}#\d+", i) for i in ids) and not any(f".{name}_hand#" in i for i in ids)
            out["gold"].append({"set": which, "pair": g["pair"], "family": g["family"], "lang": lang, "id": g["id"], "surface": g["surface"],
                                    "reading": r, "correct": bool(G.correct(r, g)), "generated": gen})
    with open(a.out, "w", encoding="utf-8") as _fh:
        json.dump(out, _fh, ensure_ascii=False)


def run_worker(rules, packs, sets, out):
    cmd = [sys.executable, "-m", "eval.experiments.questionnaire.rulebook_readers", "worker", "--rules", str(rules),
           "--sets", sets, "--out", str(out)] + (["--packs", *packs] if packs else []) + (["--clock"] if CLOCK else [])
    subprocess.run(cmd, check=True, cwd=ROOT)
    return json.load(open(out, encoding="utf-8"))


BARE_WORDS = {"am", "pm", "a", "m", "p"}
LEX: list = []                                 # lexical tables for the compile (--lexical)
CLOCK = False       # words a bare time may hold: they set a value (ap), not a cue or an ending


def bare_pack(pkj):
    """Rebuild a pack JSON whose TIME reading cases come only from answers to bare written forms (digits, separators,
    am/pm). A reader sees the value only; cue words and case endings are the cues' and hooks' work in the rulebook, so
    answers that say a written clock word or ending would teach a reader to say it twice."""
    from frontend.questionnaire.pack import Pack, to_json
    keep = []
    for aid, a in pkj["answers"].items():
        if a["family"] == "time":
            ws = re.findall(r"[^\W\d_]+", (a["written"] or "").lower())
            if any(w not in BARE_WORDS for w in ws):
                continue
        keep.append({"id": aid, "family": a["family"], "lang": a["lang"], "written": a["written"], "meaning": a["meaning"],
                         "spoken": a["spoken"]})
    from frontend.questionnaire.core import lexical
    with lexical(*LEX):
        pk = Pack.build(keep, min_precision=0.7, min_support=2)
    out = to_json(pk, meta=dict(pkj["meta"], source=pkj["meta"]["source"] + " (time cases from bare written forms)"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", nargs="?", default="compare", choices=("compare", "worker"))
    p.add_argument("--packs", nargs="*")
    p.add_argument("--name", default="variant")
    p.add_argument("--rules")
    p.add_argument("--sets", default="validation,devr_hold")
    p.add_argument("--out")
    p.add_argument("--clock_flag", dest="clock_unused", help=argparse.SUPPRESS)
    p.add_argument("--bare", action="store_true", help="time reading cases from answers to bare written forms only")
    p.add_argument("--clock", action="store_true", help="replace only the `clock` reader (h, m); keep the hand `time`")
    p.add_argument("--lexical", default="", help="lexical tables the compile may use, e.g. daypart (needs --bare)")
    a = p.parse_args()
    if a.mode == "worker":
        return worker(a)
    packs = [json.load(open(x, encoding="utf-8")) for x in a.packs]  # noqa: SIM115 - handle kept open or lazy (frozen study)
    work = Path(tempfile.mkdtemp(prefix="qrb_"))
    if a.lexical:
        LEX.extend(a.lexical.split(","))
    global CLOCK
    CLOCK = a.clock
    if a.bare:
        packs = [bare_pack(x) for x in packs]
        paths = []
        for i, x in enumerate(packs):
            q = work / f"bare_{i}.json"
            q.write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
            paths.append(str(q))
        a.packs = paths
    variant = work / "rules"
    report = make_variant(packs, variant, clock_only=a.clock)
    for k, r in report.items():
        print(f"  {k}: {r['emitted']} of {r['cases']} cases emitted; skipped: " +
              "; ".join(f"[{w}] {s} ({why})" for w, s, why in r["skipped"]))
    hand = run_worker(RULES, None, a.sets, work / "hand.json")
    var = run_worker(variant, a.packs, a.sets, work / "variant.json")
    chk = var["check"]
    ok = [c for c in chk if c["generated"] and c["got"] == c["want"]]
    print(f"emitter check on supporting answers: {len(ok)}/{len(chk)} read by a generated case and equal to the compiler's "
          f"reading; not generated {sum(not c['generated'] for c in chk)}")
    for c in [c for c in chk if c["generated"] and c["got"] != c["want"]][:6]:
        print(f"    differs: {c['lang']} {c['case']!r} {c['written']!r}: compiler {c['want']!r} vs rulebook {c['got']!r}")
    H = {(g["set"], g["id"]): g for g in hand["gold"]}
    print(f"{'set':10s} {'group':12s} {'n':>4s} {'hand':>7s} {'variant':>8s} {'by cases':>9s} {'cases right':>12s}")
    for which in a.sets.split(","):
        for pair, fam in (("hi-en", "time"), ("hi-en", "amount"), ("ta-en", "time"), ("ta-en", "amount")):
            native = pair[:2]
            vs = [g for g in var["gold"] if g["set"] == which and (g["pair"], g["family"], g["lang"]) == (pair, fam, native)]
            n = len(vs)
            if not n:
                continue
            hc = sum(H[(which, g["id"])]["correct"] for g in vs)
            vc = sum(g["correct"] for g in vs)
            gen = [g for g in vs if g["generated"]]
            print(f"{which:10s} {native + ' ' + fam:12s} {n:4d} {100*hc/n:6.1f}% {100*vc/n:7.1f}% {100*len(gen)/n:8.1f}% "
                  f"{100*sum(g['correct'] for g in gen)/max(1,len(gen)):11.1f}%")
    with open(ROOT / "outputs" / "questionnaire" / f"rulebook_readers_{a.name}.json", "w", encoding="utf-8") as _fh:
        json.dump({"report": report, "hand": hand["gold"], "variant": var["gold"], "check": chk},
                  _fh,
                  ensure_ascii=False)
    print("variant rules kept in", variant)


if __name__ == "__main__":
    main()
