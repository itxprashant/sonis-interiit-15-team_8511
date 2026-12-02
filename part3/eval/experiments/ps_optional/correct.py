"""Correct a name by its sounds (§4.3): the shared inventory's renderer, driven by the S1 map.

    python -m eval.experiments.ps_optional.correct "bh a r a t" --reply ta
    python -m eval.experiments.ps_optional.correct --from-script तमिऴ --reply hi      # start from a spelling

A user who hears a name said wrong writes it as a sound string in the inventory (``inventory.py``: one ASCII symbol per
sound, close to the Common Label Set: ``bh a r a t``, ``t a m i zh``). The voice reads only script, so the renderer
writes the string in the form that the voice obeys *for the properties the name has*, in the language of the reply:
S1 measured, per reply language and written form, which sound properties the Part 2 voice actually produces
(``inputs/s1_map.json``, the verdicts of ``outputs/ps_optional/s1_report.json``; README, S1 result). The renderer:

  1. lists the properties the name needs (aspiration, voicing, retroflex, vowel length, short/long e and o, ழ, ள, ற);
  2. scores every form by the properties it controls in this reply language (controls = 1, partly = 0.5), skipping a
     form that cannot write a property the name has (the name would be read without it);
  3. returns the best form's text, and says which properties no form controls (the limits: ர/ற everywhere, ல/ள and
     short e/o in a Hindi reply, aspiration in a Tamil reply beyond "partly").

It never chooses among generations: the choice is made from the text and the S1 map, before synthesis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.experiments.ps_optional import inventory as I

HERE = Path(__file__).resolve().parent
MAP = HERE / "inputs" / "s1_map.json"      # the verdicts of outputs/ps_optional/s1_report.json, shipped with the code
                                          # so that jobs (fix_word on the cluster) can render by sounds
FORMS = {"hi": ("D", "L0", "L1", "T1"), "ta": ("T0", "T1", "T2", "D", "L0", "L1")}
SCORE = {"controls": 1.0, "partly": 0.5}


DEASP = {"kh": "k", "gh": "g", "ch": "c", "jh": "j", "txh": "tx", "dxh": "dx", "th": "t", "dh": "d", "ph": "p", "bh": "b"}
DEVOICE = {"g": "k", "gh": "kh", "j": "c", "jh": "ch", "dx": "tx", "dxh": "txh", "d": "t", "dh": "th", "b": "p", "bh": "ph"}
RETRO = {"t": "tx", "th": "txh", "d": "dx", "dh": "dxh", "n": "nx", "tx": "t", "txh": "th", "dx": "d", "dxh": "dh", "nx": "n"}
LENGTH = {"a": "aa", "aa": "a", "i": "ii", "ii": "i", "u": "uu", "uu": "u"}
EOLEN = {"e": "ee", "ee": "e", "o": "oo", "oo": "o"}


def twins(sounds: str) -> list[tuple[str, str]]:
    """(S1 class, one-property twin) for every place in the name where an S1 contrast applies."""
    syms = sounds.split()
    out = []

    def swap(k, x):
        out.append(" ".join(syms[:k] + [x] + syms[k + 1:]))

    for k, s in enumerate(syms):
        before = len(out)
        if s in DEASP:
            swap(k, DEASP[s]); cls = "ASPV" if I.CONSONANTS[s]["voice"] else "ASP"
            out[-1] = (cls, out[-1])
        if s in DEVOICE:
            swap(k, DEVOICE[s]); out[-1] = ("VOI", out[-1])
        if s in RETRO:
            swap(k, RETRO[s]); out[-1] = ("RET", out[-1])
        if s in LENGTH:
            swap(k, LENGTH[s]); out[-1] = ("VLEN", out[-1])
        if s in EOLEN:
            swap(k, EOLEN[s]); out[-1] = ("EO", out[-1])
        if s == "zh":
            swap(k, "l"); out[-1] = ("LIQ:l-zh", out[-1])
            swap(k, "lx"); out[-1] = ("LIQ:lx-zh", out[-1])
        if s == "lx":
            swap(k, "l"); out[-1] = ("LIQ:l-lx", out[-1])
        if s == "rx":
            swap(k, "r"); out[-1] = ("RHO", out[-1])
        del before
    return out


def load_map(path=MAP) -> dict:
    rep = json.loads(Path(path).read_text(encoding="utf-8"))
    return {(row["lang"], row["form"], row["cls"]): row["verdict"] for row in rep["table"]}


NATIVE = {"hi": "D", "ta": "T1"}


def level(smap, reply, form, cls, sounds, twin) -> float:
    """How well ``form`` carries this one property of this name: 0 if the form writes the name and its twin alike;
    otherwise S1's verdict for the class (controls 1, partly 0.5, else 0)."""
    if I.render(sounds, form) == I.render(twin, form):
        return 0.0
    return SCORE.get(smap.get((reply, form, cls)), 0.0)


def render_for(sounds: str, reply: str, smap: dict | None = None) -> dict:
    smap = smap if smap is not None else load_map()
    tw = twins(sounds)
    native = NATIVE[reply]
    # the corrections: properties the reply's own script does not carry for this name
    corrections = [(c, t) for c, t in tw if level(smap, reply, native, c, sounds, t) < 1.0]
    best = None
    for form in FORMS[reply]:
        corr = sum(level(smap, reply, form, c, sounds, t) for c, t in corrections)
        total = sum(level(smap, reply, form, c, sounds, t) for c, t in tw)
        lost = sorted({c for c, t in tw if level(smap, reply, form, c, sounds, t) == 0.0})
        cand = {"form": form, "text": I.render(sounds, form), "corrections_carried": corr, "all_carried": total, "not_carried": lost}
        if best is None or (corr, total) > (best["corrections_carried"], best["all_carried"]):
            best = cand
    limits = sorted({c for c, t in corrections if all(level(smap, reply, f, c, sounds, t) < 1.0 for f in FORMS[reply])})
    return {"sounds": sounds, "reply": reply, "native_form": native, "native_text": I.render(sounds, native),
                "corrections": sorted({c for c, _ in corrections}), "choice": best, "no_form_controls": limits}


def sound_lexicon(lexicon: dict, base=None, smap: dict | None = None):
    """A user's names-by-sounds lexicon as the frontend's opt-in name hook (``Frontend(name_translit=...)``, the callable
    ``name_translit(core, lang)`` that writes a NAME span in the reply's script):

        Frontend(..., name_translit=sound_lexicon({"Gaurav": "g au r a v"}, make_name_translit(tl)))

    A name part the user gave sounds for (keyed by its Latin spelling, any case, or by a native spelling) is written in the
    form the S1 map chooses for the reply's language (``render_for``: e.g. inline Devanagari in a Tamil reply when the
    name needs voicing, Latin ``zh`` for ழ in a Hindi reply); every other part goes to ``base`` (the default names path)
    unchanged. Correction at generation time, before any audio; ``fix_word.py --sounds`` is the same correction inside a
    finished recording. Off unless passed."""
    smap = smap if smap is not None else load_map()
    lex = {}
    for k, v in lexicon.items():
        I.parse(v)                                     # a bad sound string fails here, not mid-reply
        lex[k.lower()] = v
    cache = {}

    def name_translit(core: str, lang: str) -> str:
        out = []
        for part in core.split():
            key = part.strip(".,;:!?").lower()
            if key in lex:
                if (key, lang) not in cache:
                    cache[(key, lang)] = render_for(lex[key], lang, smap)["choice"]["text"]
                out.append(part.replace(part.strip(".,;:!?"), cache[(key, lang)]))
            else:
                out.append(base(part, lang) if base else part)
        return " ".join(out)
    return name_translit


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sounds", nargs="?", help="a sound string of the inventory, e.g. 'bh a r a t'")
    p.add_argument("--from-script", help="a Devanagari or Tamil spelling to start from (parsed to sounds)")
    p.add_argument("--reply", choices=("hi", "ta"), required=True, help="the language of the reply the name sits in")
    a = p.parse_args(argv)
    sounds = a.sounds
    if a.from_script:
        syms = I.tamil_symbols(a.from_script) if any("஀" <= ch <= "௿" for ch in a.from_script) else I.deva_symbols(a.from_script)
        if not syms:
            raise SystemExit("could not parse the spelling into sounds")
        sounds = " ".join(syms)
    if not sounds:
        raise SystemExit("give a sound string or --from-script")
    I.parse(sounds)
    print(json.dumps(render_for(sounds, a.reply), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
