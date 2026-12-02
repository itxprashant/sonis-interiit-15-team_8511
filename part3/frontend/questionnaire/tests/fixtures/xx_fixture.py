"""TEST FIXTURE, NOT A REAL LANGUAGE: synthetic round 13 answers (and round 12's duration answers) for a made-up language "xx" ("Xish", nonsense written in Kannada
letters), written by hand to exercise the emitter (docs/plans/rules_decoupling.md WP8) end to end, offline:

    answers (5 models, outputs/questionnaire/answers layout)  ->  langgen/emit.emit_cues  ->  rules/xx/*.star + lang/xx/*.tsv
    ->  the engine loads them  ->  langgen/cue_probes.py runs the designed positive and negative replies.

The answers are not a model's. They carry the cases the thresholds must get right: a word given by 5, 3, 2 and 1 models, a word
with a digit, a word in the wrong script, a Latin spelling that is a row of another language's cue set / a function word / an
English word, a word that is also one of the language's own function words, a letter with no majority. ``STYLE`` ("time" or
"measure") decides how the designed duration forms are said, so both ``duration_style`` values can be built.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from eval.experiments.questionnaire.langgen import emit as EM
from eval.experiments.questionnaire.langgen import seeds as SD
from eval.experiments.questionnaire.langgen.ask import FORMS12D
from eval.experiments.questionnaire.langgen.spec import LANGS, Lang
from frontend.questionnaire.tests.fixtures.xx_words import xl, xw

MODELS = ["sarvam", "gemma4_e4b", "qwen27b", "gemma4_31b", "deepseek_v32"]
LG = Lang("xx", "Xish", "Kannada", (0x0C80, 0x0CFF), 0x0CE6)
CORE_MODULE = "frontend.questionnaire.tests.fixtures.xx_core"

CLOCK = xw("clockword")                    # the word after an hour (round 1's sheet.clock_word), also Xish's hour word in "time" style
NEREM = xw("hourtime")                     # the second word of the two-word hours form
HOUR = xw("hours")                         # the separate hours-unit word of "measure" style
MIN = xw("minutes")
OTHER_MIN = xw("minutes:other")
E_AT, E_WITHIN = xw("ending:at", 1) + "ು", xw("ending:within", 2)       # glued endings (the latter is longer: both start with a stem?)
ENDING = "ಗೆ"
FUNC = {cat: [xw(f"fw:{cat}:{i}") for i in range(9)] for cat, _ in SD.FUNCTION_LISTS}
NUM = lambda n: xw(f"num:{n}")
DIGIT_WORDS = {NUM(i) for i in range(10)}
TRUTH_KEY = lambda fam, seed: f"{fam}:{seed}"


def _h(label):
    return hashlib.md5(label.encode()).digest()[0]


# ------------------------------------------------------------------------------------------------------------ KB answers
def truth(fam, seed, style):
    """(script forms, latin forms) every model agrees on for one seed of a family"""
    if fam.key == "hour":
        if seed == "hours":
            return ([CLOCK, f"{CLOCK} {NEREM}", CLOCK + "ಕ್ಕೆ"] if style == "time" else [HOUR, HOUR + ENDING, HOUR + "ಲ್ಲಿ"],
                    [xl("hours"), xl("hrs:chat")])
        return ([], [])
    if fam.key == "minute":
        return ([MIN], [xl("minutes")]) if seed == "minutes" else ([], [])
    if fam.key == "range_closed_by" and seed == "between":
        return ([xw("closer")], [])
    key = TRUTH_KEY(fam.key, seed)
    if fam.kind == "ending":
        return (["-" + xw(key, 1)], [xl(key, 2)])
    if _h(key) % 10 == 0:
        return ([], [])                    # the language has no usual word: the English word is used as it is
    return ([xw(key)], [xl(key)])


def kb_answer(model, fam, seeds, style):
    items = {}
    for seed in seeds:
        sc, lt = truth(fam, seed, style)
        sc, lt = list(sc), list(lt)
        if model == "sarvam":                                      # one vote only: dropped
            sc.append(xw(f"noise:{fam.key}:{seed}"))
        if fam.key == "address" and seed == "address" and model != "sarvam":
            lt.append("address")                                    # redundant: en's cue_address already has it
        if fam.key == "address" and seed == "street" and model in ("gemma4_e4b", "qwen27b"):
            sc.append("ಪತ12")                                       # two votes, but a digit
        if fam.key == "address" and seed == "road" and model in ("qwen27b", "deepseek_v32"):
            sc.append("address")                                    # two votes, but Latin letters in the script list
        if fam.key == "address" and seed == "post office":
            sc = [f"{xw('po1')} {xw('po2')}"] + sc                  # two words where a word is expected
        if fam.key == "product" and seed == "phone" and model in ("gemma4_e4b", "qwen27b", "gemma4_31b"):
            lt.append("balance")                                    # a row of cue_bank (en): a collision
        if fam.key == "head_count" and seed == "people" and model in ("sarvam", "gemma4_e4b", "qwen27b"):
            lt += ["the", "ghar"]                                   # a function word; a row of cue_address (hi)
        if fam.key == "id" and seed == "order" and model in ("qwen27b", "gemma4_31b", "deepseek_v32"):
            sc.append(FUNC["postposition"][0])                      # also one of Xish's own function words
        if fam.key == "total" and seed == "overall" and model in ("qwen27b", "deepseek_v32"):
            sc.append(xw("total:extra"))                            # exactly two votes: kept
        if fam.key == "minute" and seed == "minutes" and model == "deepseek_v32":
            sc = [OTHER_MIN] + sc                                   # 4 : 1 for the minute word
        items[seed] = {"script": sc, "latin": lt}
    return {"items": items}


def sentence_answer(model, style):
    """KB.duration_sent: the words that say wait / takes / delay (a cue word, and a verb form given by 2 models)"""
    base = xw("dur:wait")
    items = {}
    for _i, s in enumerate(SD.DURATION_SENTENCES):
        items[s] = {"script": [base] + ([xw("dur:verb")] if model in ("qwen27b", "deepseek_v32") else []), "latin": [xl("dur:wait")]}
    return {"items": items}


# ------------------------------------------------------------------------------------------------------------ KL
def kl_answer(model, cat):
    ws = FUNC[cat]
    {"sarvam": 6, "gemma4_e4b": 9, "qwen27b": 8, "gemma4_31b": 9, "deepseek_v32": 6}[model]      # words 0-5: 5 models; 6, 7: 3, 2; 8: 1
    pick = [w for i, w in enumerate(ws) if i < 6 or (i == 6 and model in ("gemma4_e4b", "qwen27b", "gemma4_31b"))
            or (i == 7 and model in ("qwen27b", "gemma4_31b")) or (i == 8 and model == "gemma4_e4b")]
    cont = [ws[0], ws[1]] if model in ("gemma4_e4b", "qwen27b", "gemma4_31b") else []
    if model == "sarvam":
        cont = [ws[8]]                                              # a continuer that is no function word: dropped
    return {"words": pick, "continuers": cont}


def corpus_counts():
    """how often each function word is a token in Xish's (made-up) real text: 20 or more, except one two-model word"""
    out = {w: 40 for ws in FUNC.values() for w in ws}
    for cat in FUNC:
        out[FUNC[cat][7]] = 5
    return out


# ------------------------------------------------------------------------------------------------------------ single readings
def letter_readings():
    r = {}
    for ch in SD.LETTERS:
        r[f"LN.{ch}"] = {m: xw(f"letter:{ch}") for m in MODELS}
    r["LN.Q"] = {m: xw(f"letter:Q:{m}") for m in MODELS}                              # five readings: no majority
    r["LN.Z"] = dict(zip(MODELS, [xw("letter:Z:a")] * 2 + [xw("letter:Z:b")] * 2 + [xw("letter:Z:c")]))       # 2 : 2 : 1
    r["LN.J"] = dict(zip(MODELS, [xw("letter:J")] * 3 + [xw("letter:J:b"), xw("letter:J:c")]))                 # 3 : 1 : 1
    r["LN.X"] = {"sarvam": xw("letter:X")}                                           # one model: undecided
    return r


def other_readings(style):
    r = {}
    for k, _short, _ in SD.TITLES:
        r[f"title.{k}"] = {m: xw(f"title:{k}") for m in MODELS}
        r[f"title.{k}.short"] = {m: xw(f"short:{k}", 2) for m in MODELS} if k != "mr" else {"sarvam": xw("short:mr", 2)}
    for k, _sym, _ in SD.SYMBOLS:
        r[f"sym.{k}"] = {m: xw(f"sym:{k}") for m in MODELS} if k != "x" else {m: xw(f"sym:x:{m}") for m in MODELS}
    for key, _ in SD.UNITS11:
        r[f"unit13.{key}"] = {m: xw(f"unit:{key}") for m in MODELS}
        r[f"unit13.{key}.pl"] = {m: xw(f"unit:{key}:pl") for m in MODELS} if _h(key) % 2 else {m: xw(f"unit:{key}") for m in MODELS}
    for c, _ in SD.CURRENCIES11:
        r[f"cur13.{c}"] = {m: xw(f"cur:{c}") for m in MODELS}
    digits = lambda s: " ".join(NUM(int(c)) for c in s)
    ussd_en = "star one two one hash"
    codes = [digits("5512"), digits("4521093"), "M H " + digits("12") + " A B " + digits("1234"), "A B " + digits("12"),
             " ".join([ussd_en] * 1)]
    for i, text in enumerate(codes):
        r[f"CK{i:03d}"] = {m: text for m in MODELS}
    r["CK000"]["sarvam"] = "five five one two"                                           # one model answers in English
    r["CK004"] = {m: (digits("121") if m in ("qwen27b", "gemma4_31b") else ussd_en) for m in MODELS}    # USSD: 2 native models: stays English
    for i, (_, _, mean, _) in enumerate(FORMS12D):                                   # round 12's duration forms (items CD000..)
        h, m_ = mean["h"], mean["m"]
        unit = CLOCK if style == "time" else HOUR
        r[f"CD{i:03d}"] = {m: f"{NUM(h)} {unit} {NUM(m_)} {MIN}" for m in MODELS}
        if i < 2:
            r[f"CD{i:03d}"]["deepseek_v32"] = f"{NUM(h)} {HOUR if style == 'time' else CLOCK} {NUM(m_)} {MIN}"      # one dissenting model
    return r


def abbr_answer(model, seeds):
    items = {}
    for seed in seeds:
        full = [xw(f"full:{seed}")]
        latin = []
        if seed == "please" and model != "sarvam":
            latin = [xl("abbr:please", 2)]                                  # 4 models: always
        if seed == "okay" and model in ("gemma4_e4b", "qwen27b", "gemma4_31b"):
            latin = ["ok"]                                                  # 3 models, an English word: cue_or_num
        if seed == "tomorrow" and model in ("qwen27b", "deepseek_v32"):
            latin = [xl("abbr:tomorrow", 2)]                                # 2 models: dropped (needs 3)
        items[seed] = {"script": full, "latin": latin}
    return {"items": items}


# ------------------------------------------------------------------------------------------------------------ write
def _put(f, key, obj_or_texts, sample=True):
    texts = obj_or_texts if isinstance(obj_or_texts, list) else [json.dumps(obj_or_texts, ensure_ascii=False)]
    f.write(json.dumps({"key": key, "texts": texts[:1]}, ensure_ascii=False) + "\n")
    if sample:
        f.write(json.dumps({"key": key + "|s", "texts": (texts * 3)[:3]}, ensure_ascii=False) + "\n")


def write_answers(run: Path, style="time"):
    """write ``<run>/<model>/answers.jsonl`` for the five models"""
    singles = {**letter_readings(), **other_readings(style)}
    fmt = lambda item: ("LN" if item.startswith("LN.") else "CK" if item.startswith("CK") else "C12" if item.startswith("CD")
                        else "L")
    for m in MODELS:
        (run / m).mkdir(parents=True, exist_ok=True)
        with open(run / m / "answers.jsonl", "w", encoding="utf-8") as f:
            for fam in SD.FAMILIES:
                for k, seeds in enumerate(fam.batches()):
                    _put(f, f"lg.xx|KB|KB.{fam.key}.{k}", kb_answer(m, fam, seeds, style))
            _put(f, "lg.xx|KB|KB.duration_sent.0", sentence_answer(m, style))
            for cat, _ in SD.FUNCTION_LISTS:
                _put(f, f"lg.xx|KL|KL.{cat}", kl_answer(m, cat))
            for k in range(0, len(SD.ABBREVIATIONS), 10):
                _put(f, f"lg.xx|W|W.abbr.{k // 10}", abbr_answer(m, SD.ABBREVIATIONS[k:k + 10]))
            for item, by in singles.items():
                if m in by:
                    _put(f, f"lg.xx|{fmt(item)}|{item}", {"answer": by[m], "alternatives": []})


def fn_data():
    """the generated functions' data of the fixture (what emit.build passes on): part words, hour -> part, marks, joins"""
    words = {"sheet.morning": xw("part:morning"), "part.afternoon": xw("part:afternoon"), "sheet.evening": xw("part:evening"),
             "part.night": xw("part:night"), "sheet.clock_word": CLOCK}
    return EM.functions_data(words, {5: "morning", 12: "afternoon", 17: "evening", 21: "night"}, ["night"], "cardinal", LG.block,
                             {xw("num:5") + ENDING: xw("num:5") + "ಗೆ"}, {"gt": (xw("mark:gt"), "")}, {"gt": ("above", "")})


BASE_LANGUAGE = '''# TEST FIXTURE, NOT A REAL LANGUAGE (frontend/questionnaire/tests/fixtures/xx_fixture.py): the made-up language "xx", written in
# Kannada letters. Only what the round 13 files need to be loaded and read: identity, a number core for 0-99, English readers.
load("//lib/readers.star", "short_sense_reader", "title_reader")
language(
    name = "Xish",
    script = [0x0C80, 0x0CFF],
    digit_zero = 0x0CE6,
    untagged_fact_lang = "en",
    terms = {"plus": "%s"},
)
numerals("%s")
functions("frontend.renderer.codes")
'''


def build_root(tmp: Path, style="time", corpus=False):
    """answers -> emitted files under ``tmp``: ``tmp/answers``, ``tmp/rules`` (the hand rule book plus ``xx/``), ``tmp/lang`` (the data overlay).
    -> (rules root, data root, learned). ``LANGS["xx"]`` is set while building."""
    run, root, data = tmp / "answers", tmp / "rules", tmp / "lang"
    write_answers(run, style)
    shutil.copytree(EM.RULES, root, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "xx").mkdir()
    (root / "xx" / "__init__.py").touch()
    LANGS["xx"] = LG
    try:
        text = BASE_LANGUAGE % (xw("plus"), CORE_MODULE)
        dec_lines, _ = EM.readers("xx", {}, {}, {}, False, named_codes=True)
        text += "\n".join(dec_lines) + "\n"
        (root / "xx" / "language.star").write_text(text + EM.missing_lexicons(root, "xx", text), encoding="utf-8")
        EM.add_to_index(root, "xx")
        learned = EM.emit_cues("xx", MODELS, root, data, words={"sheet.clock_word": CLOCK}, fn_data=fn_data(), digit_words=DIGIT_WORDS,
                               corpus=corpus_counts() if corpus else None, run=run)
    finally:
        LANGS.pop("xx", None)
    return root, data, learned
