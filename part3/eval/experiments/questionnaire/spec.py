"""Writes ``answer_spec.json``: the question types, answer formats and normalised answer records of this study, with
real examples drawn from the answer files (for anyone building rules from the answers).

    python -m eval.experiments.questionnaire.spec
"""
from __future__ import annotations

import json
from pathlib import Path

from eval.experiments.questionnaire import gold as G
from eval.experiments.questionnaire import prompts as P
from eval.experiments.questionnaire.answers import load
from eval.experiments.questionnaire.items import records
from eval.experiments.questionnaire.rules import PLACEHOLDER, QUESTIONS
from shared.paths import OUTPUTS

RUN = OUTPUTS / "questionnaire" / "answers"
OUT = Path(__file__).with_name("answer_spec.json")


def normalised(x):
    m = x["meaning"]
    return {"id": f"{x['model']}:{x['key']}", "family": x["family"], "pair": x["pair"], "lang": x["lang"], "written": x["surface"],
                "meaning": None if m is None else {k: (str(v) if k == "v" else v) for k, v in m.items()},
                "spoken": x["spoken"]}


def checks(x):
    return {k: x[k] for k in ("parsed", "kind_ok", "fact_ok", "digits_ok", "aligned", "script_ok")} | {
        "self_consistency": x.get("self"), "vote": x.get("vote"), "vote_share": x.get("vote_share")}


def main():
    recs = {r["key"]: r for r in records()}
    gold = {g["id"]: g for g in G.load("devr_tune")}
    ans = {m: load(RUN, m, sets={"gold", "pool", "probe"}) for m in ("gemma4_e4b", "sarvam", "qwen4b")}
    raw_rules = {}
    with open(RUN / "sarvam" / "answers.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            x = json.loads(line)
            if x["key"].startswith("rule|"):
                raw_rules[x["key"]] = x["texts"][0]

    # one item asked in every instance format (prompts shown once)
    item = next(g for g in gold.values() if g["surface"] == "2.15")
    fmt_examples = {}
    for fmt in ("I0", "I1", "I2", "I3", "I4", "I5"):
        k = f"gold|{fmt}|{item['id']}"
        x = next((a for a in ans["gemma4_e4b"] if a["key"] == k), None)
        fmt_examples[fmt] = {"prompt": recs[k]["prompt"], "model": "gemma4_e4b", "raw_answer": x["raw"] if x else None,
                                 "gold_accepted": G.correct(x["spoken"], item) if x and x["parsed"] else False}

    def pick(model, cond, n=1):
        return [x for x in ans[model] if cond(x)][:n]

    ex = []
    labelled = [
        ("accepted instance answer, Hindi time", pick("sarvam", lambda x: x["set"] == "gold" and x["fmt"] == "I1" and x["family"] == "time" and x["pair"] == "hi-en" and x["parsed"] and G.correct(x["spoken"], gold[x["item"]]))),
        ("accepted instance answer, Hindi money", pick("sarvam", lambda x: x["set"] == "gold" and x["fmt"] == "I2" and x["family"] == "amount" and x["pair"] == "hi-en" and x["parsed"] and G.correct(x["spoken"], gold[x["item"]]))),
        ("accepted instance answer, Tamil money", pick("sarvam", lambda x: x["set"] == "gold" and x["fmt"] == "I1" and x["family"] == "amount" and x["pair"] == "ta-en" and x["parsed"] and G.correct(x["spoken"], gold[x["item"]]))),
        ("accepted instance answer, Tamil time with a glued case ending", pick("gemma4_e4b", lambda x: x["set"] == "gold" and x["fmt"] == "I0" and x["family"] == "time" and x["pair"] == "ta-en" and "க்கு" in x["surface"] and x["parsed"] and G.correct(x["spoken"], gold[x["item"]]))),
        ("bad: detail added from context (am/pm or part of day not in the written form)", pick("sarvam", lambda x: x["set"] == "gold" and x["fmt"] == "I1" and x["family"] == "time" and x["surface"].lower().endswith("baje") and x["parsed"] and any(w in (x["spoken"] or "") for w in ("शाम", "सुबह", "रात", "दोपहर")))),
        ("bad: wrong script (romanised Hindi asked in Devanagari)", pick("gemma4_e4b", lambda x: x["set"] == "gold" and x["fmt"] == "I2" and x["lang"] == "hi" and x["parsed"] and not x["script_ok"])),
        ("bad: meaning left empty (hour null)", pick("qwen4b", lambda x: x["set"] == "gold" and x["fmt"] == "I2" and x["family"] == "time" and x["obj"] and x["obj"].get("hour") is None)),
        ("bad: unexplained number word (reading does not match the stated meaning)", pick("qwen4b", lambda x: x["set"] == "gold" and x["fmt"] == "I0" and x["parsed"] and x["fact_ok"] and x["digits_ok"] and not x["aligned"])),
        ("corpus (pool) question answer: no gold, checked only by the checks", pick("sarvam", lambda x: x["set"] == "pool" and x["family"] == "amount" and x["pair"] == "hi-en" and x["parsed"] and x["aligned"])),
        ("probe question answer (designed, language-neutral, no context)", pick("sarvam", lambda x: x["set"] == "probe" and x["family"] == "amount" and x["lang"] == "hi" and "lakh" in x["surface"] and x["parsed"])),
    ]
    for label, xs in labelled:
        for x in xs:
            e = {"label": label, "question": {"key": x["key"], "set": x["set"], "format": x["fmt"], "family": x["family"],
                                                "pair": x["pair"], "reading_language": x["lang"], "written": x["surface"]},
                     "model": x["model"], "raw_answer": x["raw"], "normalised": normalised(x), "checks": checks(x)}
            if x["set"] == "gold":
                g = gold[x["item"]]
                e["gold"] = {"accepted": bool(x["parsed"]) and G.correct(x["spoken"], g), "readings": g["readings"],
                                 "forbidden": g["forbidden"]}
            ex.append(e)

    rule_examples = []
    for qid in ("time.half", "amount.lakh", "amount.rupees"):
        k = f"rule|R|hi-en.{qid}.hi"
        rule_examples.append({"key": k, "prompt": recs[k]["prompt"], "model": "sarvam", "raw_answer": raw_rules.get(k)})

    spec = {
        "about": ("Question and answer formats of the questionnaire study (part-3 branch member_c-questionnaire, "
                  "eval/experiments/questionnaire). Generated by spec.py from the real answer files; every example "
                  "is an actual model answer. Answering models: Sarvam-M 24B, Gemma-4-E4B-it, Qwen3-4B-Instruct-2507 "
                  "(Qwen3.8-27B in run 3). Families: clock times and amounts of money; pairs hi-en and ta-en."),
        "families": {
            "time": {"fields": {"h": "int, the hour AS WRITTEN (16 for 16:30, 4 for 4 pm)",
                                "m": "int minutes, 0 when not written",
                                "ap": "'am' | 'pm' | null; only if the written form shows it"},
                     "written_examples": ["4:30", "4.30 baje", "8 बजे", "7:30 PM", "16:30", "4:00-க்கு", "19:50 மணிக்கு"]},
            "amount": {"fields": {"v": "decimal string, the number as written without grouping commas ('2.5', '120000')",
                                  "scale": "null | thousand | lakh | crore | million | billion",
                                  "cur": "ISO-like code ('INR', 'USD', 'GBP', 'EUR' ...) | null"},
                       "written_examples": ["₹500", "₹90,991", "Rs. 54,000", "₹84 Cr", "2.5 lakh", "30k", "$1.5 million"]},
        },
        "reading_languages": {"hi": "Hindi in Devanagari", "ta": "Tamil in Tamil script",
                              "en": "English in Latin letters (English spans inside a hi-en or ta-en reply)"},
        "question_types": {
            "instance": {
                "what": "one written form (optionally in its reply) -> its meaning and its spoken words",
                "sets": {"gold": "devr_tune spans (have gold readings; used to score answers)",
                         "pool": "1,606 corpus forms from gemma_v1 train, up to 3 per frequent written shape (no gold)",
                         "held": "devr_hold + validation spans: the fallback model's run-time reading (never used to build rules)"},
                "formats": {
                    "I0": "bare: the written form only",
                    "I1": "+ the reply it appears in, the form marked «»",
                    "I2": "+ guidance on what a good answer keeps (every value, numbers as words, the script)",
                    "I3": "+ three format examples from the OTHER family",
                    "I4": "written-only: I1 + read only what the written form shows (no part of day / am-pm it does not show; money always with its currency), standard spelling",
                    "I5": "seeded: I4 + four approved same-family answers from other replies (stand-in for native-approved seeds)",
                },
                "answer_json": {"time": json.loads(json.dumps(P.SCHEMA["time"])),
                                "amount": json.loads(json.dumps(P.SCHEMA["amount"]))},
                "same_item_in_every_format": {"written": item["surface"], "reply": item["text"],
                                                  "gold_readings": item["readings"], "formats": fmt_examples},
            },
            "probe": {"what": "designed language-neutral written forms (digits, colon, am/pm, 24-hour, ₹/Rs/INR/$, lakh, crore, k) with no context; format P = I2 wording without the reply",
                      "time_probes": __import__("eval.experiments.questionnaire.probes", fromlist=["x"]).time_probes(),
                      "amount_probes": __import__("eval.experiments.questionnaire.probes", fromlist=["x"]).amount_probes()},
            "rule": {"what": "one case of a family -> a template with placeholders plus exceptions; the question's condition is the rule's condition",
                     "answer_json": {"templates": [{"hours": "[12-hour hours it applies to] or [] for all", "template": "words with {placeholders}"}],
                                     "exceptions": {"<written form>": "<spoken words>"}},
                     "questions": [{"id": q[0], "family": q[1], "condition": q[2], "covers": q[3], "placeholders": q[4]} for q in QUESTIONS],
                     "placeholders": {k: f"{v[1]}({v[2]})" for k, v in PLACEHOLDER.items()},
                     "examples": rule_examples,
                     "finding": "templates were poor (rules from them 0-62% precision) while the concrete exceptions were mostly right"},
        },
        "normalised_answer": {
            "what": "the record the rule compiler consumes, one per answer",
            "fields": {"id": "model:question key", "family": "time | amount", "pair": "hi-en | ta-en",
                       "lang": "reading language", "written": "the written form", "meaning": "family fields (see families), null if malformed",
                       "spoken": "the spoken words"},
            "checks": {
                "parsed": "the answer is one JSON object with a non-empty spoken string",
                "kind_ok": "kind is 'time' (time family) or 'money' (amount family); dates etc. are dropped",
                "fact_ok": "the meaning normalises (hour 0-24, minute 0-59; amount a number, known scale)",
                "digits_ok": "every number run in the written form maps to a meaning field by value (4.30 -> h=4, m=30; 1,20,000 -> v=120000)",
                "aligned": "the spoken words can be built from the meaning's number words plus other words, with no number word left unexplained",
                "script_ok": ">= 80% of the spoken letters are in the reading language's script",
                "self_consistency": "share of 5 sampled answers (T=0.8) with the same spoken words (I2/I5 only)",
                "vote": "majority spoken form over the greedy answer and its samples"},
            "compile_rules_used": ("an answer teaches rules only if parsed, kind_ok, fact_ok, digits_ok, aligned and script_ok, and "
                                   "its meaning is fully carried by its own written form (no context-imported am/pm); a reading "
                                   "case needs >= 2 answers and >= 70% agreement; a word carries a value (pm -> ap=pm, cr -> "
                                   "scale=crore) only with >= 3 answers, P >= 0.75 and 1.25x the base rate"),
        },
        "examples": ex,
        "files": {"answers": "outputs/questionnaire/answers/<model>/answers.jsonl (ignored; {key, texts[]}; texts[0] greedy, more = samples)",
                  "questions": "eval/experiments/questionnaire/items.py records() (key, set, fmt, family, pair, lang, item, surface, prompt)",
                  "loader": "eval.experiments.questionnaire.answers.load(run_dir, model) -> parsed + checked answers",
                  "gold": "eval.experiments.questionnaire.gold.load(set) and gold.correct(reading, gold)"},
    }
    OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(OUT, len(ex), "examples")


if __name__ == "__main__":
    main()
