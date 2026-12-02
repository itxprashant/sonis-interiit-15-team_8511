"""Constructed numeric-invariant diagnostics for a model judge, never labels.

Number words come from the existing explicit verbalizers. These controls check
index handling and obvious value/leading-zero errors; passing does not establish
naturalness, general unit correctness, or human agreement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import (
    judge_request,
    read,
    response_indices,
    write,
)
from frontend.retrieval.constraints import MOD


def make():
    requests, expected = [], []
    for lang in ("en", "hi", "ta"):
        mod = MOD[lang]
        for n in (3, 7, 23, 51, 105, 250, 2003, 12050):
            row = {"id": f"control:{lang}:cardinal:{n}", "orig": str(n), "tag": "CARDINAL", "lang": lang,
                       "pair": "ta-en" if lang == "ta" else "hi-en", "words": ["Quantity:", str(n), "items."]}
            request = judge_request(row, [mod.cardinal(n), mod.cardinal(n+1)])
            requests.append(request)
            expected.append({"id": row["id"], "acceptable": [0], "kind": "one_value_changed", "label_origin": "constructed_invariant_not_training"})
        for digits in ("0012", "0709"):
            row = {"id": f"control:{lang}:phone:{digits}", "orig": digits, "tag": "PHONE", "lang": lang,
                       "pair": "ta-en" if lang == "ta" else "hi-en", "words": ["Dial", digits, "exactly."]}
            correct = " ".join(mod.cardinal(int(c)) for c in digits)
            wrong = " ".join(mod.cardinal(int(c)) for c in digits.lstrip("0"))
            requests.append(judge_request(row, [correct, wrong]))
            expected.append({"id": row["id"], "acceptable": [0], "kind": "leading_zero_lost", "label_origin": "constructed_invariant_not_training"})
    return requests, expected


def extended():
    """Fresh values, both answer orders, and zero/multiple acceptable options."""
    requests, expected = [], []

    def add(lang, name, surface, tag, candidates, acceptable, kind):
        row = {"id": f"extended:{lang}:{name}", "orig": surface, "tag": tag, "lang": lang,
                   "pair": "ta-en" if lang == "ta" else "hi-en", "words": [surface]}
        first = judge_request(row, candidates)
        for reverse in (False, True):
            req = dict(first)
            if reverse:
                order = list(reversed(first["order"]))
                data = json.loads(first["messages"][1]["content"])
                data["candidates"] = [{"candidate_id": chr(65+j), "reading": candidates[i]} for j, i in enumerate(order)]
                req = dict(first, id=first["id"]+":reversed", order=order,
                           messages=[first["messages"][0], {"role": "user", "content": json.dumps(data, ensure_ascii=False, sort_keys=True)}])
            requests.append(req)
            expected.append({"id": req["id"], "group": row["id"], "lang": lang, "acceptable": acceptable,
                                 "kind": kind, "label_origin": "constructed_invariant_not_training"})

    units = {"en": ("kilograms", "kilometres"), "hi": ("किलोग्राम", "किलोमीटर"), "ta": ("கிலோகிராம்", "கிலோமீட்டர்")}
    currency = {"en": ("rupees", "dollars"), "hi": ("रुपये", "डॉलर"), "ta": ("ரூபாய்", "டாலர்")}
    minus = {"en": "minus", "hi": "ऋण", "ta": "மைனஸ்"}
    for lang, mod in MOD.items():
        for n in (11, 47, 109, 7006):
            spoken = mod.cardinal(n)
            add(lang, f"one:{n}", str(n), "CARDINAL", [spoken, mod.cardinal(n+1)], [0], "one_value_changed")
            add(lang, f"none:{n}", str(n), "CARDINAL", [mod.cardinal(n+1), mod.cardinal(n+2)], [], "none_faithful")
            add(lang, f"both:{n}", str(n), "CARDINAL", [spoken, spoken+"."], [0, 1], "both_faithful")
        for digits in ("0023", "0804"):
            spoken = " ".join(mod.cardinal(int(c)) for c in digits)
            wrong = " ".join(mod.cardinal(int(c)) for c in digits.lstrip("0"))
            add(lang, f"phone:{digits}", digits, "PHONE", [spoken, wrong], [0], "leading_zero_lost")
            add(lang, f"phone_none:{digits}", digits, "PHONE", [wrong, wrong+"."], [], "both_lose_leading_zero")
        for n in (5, 18):
            spoken = mod.cardinal(n)
            add(lang, f"sign:{n}", f"-{n}", "CARDINAL", [minus[lang]+" "+spoken, spoken], [0], "minus_lost")
            add(lang, f"unit:{n}", f"{n} kg", "MEASURE", [spoken+" "+u for u in units[lang]], [0], "unit_changed")
            add(lang, f"currency:{n}", f"₹{n}", "MONEY", [spoken+" "+u for u in currency[lang]], [0], "currency_changed")
    return requests, expected


def phone_mutations():
    """Fresh diagnostic values for the general digit-preservation repair."""
    requests, expected = [], []
    for lang, mod in MOD.items():
        for digits in ("0096", "0602", "9120", "5073"):
            speak = lambda value: " ".join(mod.cardinal(int(c)) for c in value)  # noqa: B023 - closure left as written (frozen study)
            correct = speak(digits)
            dropped, added, reordered = speak(digits[1:]), speak(digits+"0"), speak(digits[::-1])
            variants = [("missing", [correct, dropped], [0]), ("added", [added, correct], [1]),
                        ("reordered", [correct, reordered], [0]), ("none", [added, dropped], []),
                        ("both", [correct, correct+"."], [0, 1])]
            for kind, candidates, acceptable in variants:
                row = {"id": f"phone_mutation:{lang}:{digits}:{kind}", "orig": f"({digits[:2]}) {digits[2:]}",
                           "tag": "PHONE", "lang": lang, "pair": "ta-en" if lang == "ta" else "hi-en", "words": ["Dial", digits]}
                first = judge_request(row, candidates)
                for reverse in (False, True):
                    req = dict(first)
                    if reverse:
                        order = list(reversed(first["order"]))
                        data = json.loads(first["messages"][1]["content"])
                        data["candidates"] = [{"candidate_id": chr(65+j), "reading": candidates[i]} for j, i in enumerate(order)]
                        req = dict(first, id=first["id"]+":reversed", order=order,
                                   messages=[first["messages"][0], {"role": "user", "content": json.dumps(data, ensure_ascii=False, sort_keys=True)}])
                    requests.append(req)
                    expected.append({"id": req["id"], "group": row["id"], "lang": lang, "acceptable": acceptable,
                                         "kind": kind, "label_origin": "constructed_invariant_not_training"})
    return requests, expected


def structures():
    """Cover the remaining pilot tags with explicit, unambiguous fact changes."""
    requests, expected = [], []
    for lang, mod in MOD.items():
        dates = {"en": lambda d: f"{mod.ordinal(d)} March {mod.cardinal(2026)}",  # noqa: B023 - closure left as written (frozen study)
                 "hi": lambda d: f"{mod.cardinal(d)} मार्च {mod.cardinal(2026)}",  # noqa: B023 - closure left as written (frozen study)
                 "ta": lambda d: f"{mod.cardinal(d)} மார்ச் {mod.cardinal(2026)}"}  # noqa: B023 - closure left as written (frozen study)
        times = {"en": lambda m: f"eight {mod.cardinal(m)} in the morning",  # noqa: B023 - closure left as written (frozen study)
                 "hi": lambda m: f"सुबह आठ बजकर {mod.cardinal(m)} मिनट",  # noqa: B023 - closure left as written (frozen study)
                 "ta": lambda m: f"காலை எட்டு மணி {mod.cardinal(m)} நிமிடம்"}  # noqa: B023 - closure left as written (frozen study)
        ranges = {"en": lambda n: f"five to {mod.cardinal(n)} kilograms",  # noqa: B023 - closure left as written (frozen study)
                  "hi": lambda n: f"पाँच से {mod.cardinal(n)} किलोग्राम",  # noqa: B023 - closure left as written (frozen study)
                  "ta": lambda n: f"ஐந்து முதல் {mod.cardinal(n)} கிலோகிராம் வரை"}  # noqa: B023 - closure left as written (frozen study)
        fractions = {"en": lambda n: f"{mod.cardinal(n)} quarters",  # noqa: B023 - closure left as written (frozen study)
                     "hi": lambda n: f"{mod.cardinal(n)} बटा चार",  # noqa: B023 - closure left as written (frozen study)
                     "ta": lambda n: f"நான்கில் {mod.cardinal(n)} பங்கு"}  # noqa: B023 - closure left as written (frozen study)
        cases = [("date", "14/03/2026", "DATETIME", dates[lang](14), dates[lang](15)),
                 ("time", "08:17", "DATETIME", times[lang](17), times[lang](18)),
                 ("range", "5–8 kg", "RANGE", ranges[lang](8), ranges[lang](9)),
                 ("ordinal", "21st", "ORDINAL", mod.ordinal(21), mod.ordinal(22)),
                 ("fraction", "3/4", "FRACTION", fractions[lang](3), fractions[lang](2))]
        for name, source, tag, correct, wrong in cases:
            for kind, candidates, gold in [("one", [correct, wrong], [0]),
                                            ("none", [wrong, wrong+"."], []),
                                            ("both", [correct, correct+"."], [0, 1])]:
                row = {"id": f"structure:{lang}:{name}:{kind}", "orig": source, "tag": tag, "lang": lang,
                           "pair": "ta-en" if lang == "ta" else "hi-en", "words": [source]}
                first = judge_request(row, candidates)
                for reverse in (False, True):
                    req = dict(first)
                    if reverse:
                        order = list(reversed(first["order"]))
                        data = json.loads(first["messages"][1]["content"])
                        data["candidates"] = [{"candidate_id": chr(65+j), "reading": candidates[i]} for j, i in enumerate(order)]
                        req = dict(first, id=first["id"]+":reversed", order=order,
                                   messages=[first["messages"][0], {"role": "user", "content": json.dumps(data, ensure_ascii=False, sort_keys=True)}])
                    requests.append(req)
                    expected.append({"id": req["id"], "group": row["id"], "lang": lang, "acceptable": gold,
                                         "kind": f"{name}_{kind}", "label_origin": "constructed_invariant_not_training"})
    return requests, expected


def money_precision():
    """New MONEY contrasts; independent of the proposed literal source reader."""
    requests, expected = [], []
    vocabulary = {
        "en": ("point", "million", "thousand", "dollars", "rupees"),
        "hi": ("दशमलव", "करोड़", "लाख", "डॉलर", "रुपये"),
        "ta": ("புள்ளி", "கோடி", "லட்சம்", "டாலர்", "ரூபாய்"),
    }
    for lang, mod in MOD.items():
        point, scale, other_scale, dollars, rupees = vocabulary[lang]

        def decimal(whole, fractional):
            return mod.cardinal(whole) + " " + point + " " + " ".join(mod.cardinal(int(d)) for d in fractional)  # noqa: B023 - closure left as written (frozen study)

        exact = decimal(17, "062")
        suffix = scale + " " + dollars
        source = "17.062 " + suffix
        other = decimal(23, "407")
        if lang == "en":
            denominator = ("19 rupees per 5 grams", f"{mod.cardinal(19)} rupees per {mod.cardinal(5)} grams",
                           f"{mod.cardinal(19)} rupees per {mod.cardinal(5)} rupees grams")
        elif lang == "hi":
            denominator = ("19 रुपये प्रति 5 ग्राम", f"{mod.cardinal(19)} रुपये प्रति {mod.cardinal(5)} ग्राम",
                           f"{mod.cardinal(19)} रुपये प्रति {mod.cardinal(5)} रुपये ग्राम")
        else:
            denominator = ("5 கிராமுக்கு 19 ரூபாய்", f"{mod.cardinal(5)} கிராமுக்கு {mod.cardinal(19)} ரூபாய்",
                           f"{mod.cardinal(5)} ரூபாய் கிராமுக்கு {mod.cardinal(19)} ரூபாய்")
        cases = [
            ("inserted_currency", source, exact+" "+suffix, exact+" "+rupees+" "+suffix),
            ("lost_fractional_digit", source, exact+" "+suffix, decimal(17, "06")+" "+suffix),
            ("changed_scale", "23.407 "+suffix, other+" "+suffix, other+" "+other_scale+" "+dollars),
            ("denominator_currency", *denominator),
        ]
        for name, surface, correct, wrong in cases:
            for kind, candidates, acceptable in [("one", [correct, wrong], [0]),
                                                 ("none", [wrong, wrong+"."], []),
                                                 ("both", [correct, correct+"."], [0, 1])]:
                row = {"id": f"money_precision:{lang}:{name}:{kind}", "orig": surface, "tag": "MONEY", "lang": lang,
                           "pair": "ta-en" if lang == "ta" else "hi-en", "words": [surface]}
                first = judge_request(row, candidates)
                for reverse in (False, True):
                    req = dict(first)
                    if reverse:
                        order = list(reversed(first["order"]))
                        data = json.loads(first["messages"][1]["content"])
                        data["candidates"] = [{"candidate_id": chr(65+j), "reading": candidates[i]} for j, i in enumerate(order)]
                        req = dict(first, id=first["id"]+":reversed", order=order,
                                   messages=[first["messages"][0], {"role": "user", "content": json.dumps(
                                       data, ensure_ascii=False, sort_keys=True)}])
                    requests.append(req)
                    expected.append({"id": req["id"], "group": row["id"], "lang": lang, "acceptable": acceptable,
                                         "kind": f"{name}_{kind}", "label_origin": "constructed_invariant_not_training"})
    return requests, expected


def surface_variants(*, fresh=False):
    """Equivalent spoken facts under decorative punctuation/phone formatting."""
    requests, expected = [], []
    currency = {"en": "dollars", "hi": "डॉलर", "ta": "டாலர்"}
    suffix = {"en": "th", "hi": "वाँ", "ta": "ஆவது"}
    cardinal, ordinal, amount = (43, 38, 67) if fresh else (31, 27, 29)
    for lang, mod in MOD.items():
        digits = "04172580396" if fresh else "02861490573"
        speak = lambda value: " ".join(mod.cardinal(int(c)) for c in value)  # noqa: B023 - closure left as written (frozen study)
        grouped = lambda value: speak(value[:3])+", "+speak(value[3:])  # noqa: B023 - closure left as written (frozen study)
        changed = digits[:-1]+str((int(digits[-1])+1) % 10)
        money = lambda value: mod.cardinal(value)+" "+currency[lang]  # noqa: B023 - closure left as written (frozen study)
        cases = [
            ("cardinal_comma", str(cardinal)+",", "CARDINAL", "Quantity:", mod.cardinal(cardinal), mod.cardinal(cardinal)+",",
             mod.cardinal(cardinal+1), mod.cardinal(cardinal+1)+","),
            ("ordinal_quote", "'"+str(ordinal)+suffix[lang], "ORDINAL", "Choose the", mod.ordinal(ordinal), "'"+mod.ordinal(ordinal),
             mod.ordinal(ordinal+1), "'"+mod.ordinal(ordinal+1)),
            ("money_comma", str(amount)+" "+currency[lang]+",", "MONEY", "Price:", money(amount), money(amount)+",",
             money(amount+1), money(amount+1)+","),
            ("phone_grouping", digits[:3]+"-"+digits[3:], "PHONE", "Call this telephone number:",
             speak(digits), grouped(digits), speak(changed), grouped(changed)),
        ]
        for name, surface, tag, context, plain, marked, wrong_plain, wrong_marked in cases:
            for kind, candidates, acceptable in [
                ("both", [plain, marked], [0, 1]),
                ("one_plain", [plain, wrong_marked], [0]),
                ("one_marked", [marked, wrong_plain], [0]),
                ("none", [wrong_plain, wrong_marked], []),
            ]:
                prefix = "surface_fresh" if fresh else "surface_variants"
                row = {"id": f"{prefix}:{lang}:{name}:{kind}", "orig": surface, "tag": tag, "lang": lang,
                           "pair": "ta-en" if lang == "ta" else "hi-en",
                           "words": [context, surface]+(["position'."] if tag == "ORDINAL" else [])}
                first = judge_request(row, candidates)
                for reverse in (False, True):
                    req = dict(first)
                    if reverse:
                        order = list(reversed(first["order"]))
                        data = json.loads(first["messages"][1]["content"])
                        data["candidates"] = [{"candidate_id": chr(65+j), "reading": candidates[i]} for j, i in enumerate(order)]
                        req = dict(first, id=first["id"]+":reversed", order=order,
                                   messages=[first["messages"][0], {"role": "user", "content": json.dumps(
                                       data, ensure_ascii=False, sort_keys=True)}])
                    requests.append(req)
                    expected.append({"id": req["id"], "group": row["id"], "lang": lang, "acceptable": acceptable,
                                         "kind": f"{name}_{kind}", "label_origin": "constructed_invariant_not_training"})
    return requests, expected


def composite(*, fresh=False):
    """Separate gates prevent easy controls from masking a failing suite."""
    requests, expected = [], []
    for name, builder in [("core", make), ("extended", extended), ("phone", phone_mutations),
                          ("structures", structures), ("money", money_precision),
                          ("surface", lambda: surface_variants(fresh=fresh))]:
        reqs, rows = builder()
        requests.extend(reqs)
        expected.extend(dict(r, suite=name) for r in rows)
    return requests, expected


def score(requests, expected, predictions, *, constrained=False):
    reqs, preds = {r["id"]: r for r in requests}, {r["id"]: r for r in predictions}
    if (len(reqs) != len(requests) or len(preds) != len(predictions)
            or len({r["id"] for r in expected}) != len(expected)
            or set(reqs) != {r["id"] for r in expected} or set(preds)-set(reqs)):
        raise ValueError("control IDs must be unique and exactly aligned; missing predictions count as failures")
    results = []
    for row in expected:
        pred = preds.get(row["id"])
        got = response_indices(pred, reqs[row["id"]], constrained=constrained)
        results.append(dict(row, got=got, correct=got==row["acceptable"]))
    groups = {}
    for row in results:
        if "group" in row:
            groups.setdefault(row["group"], []).append(row["got"])
    by_language = {}
    for row in results:
        lang = row.get("lang", row["id"].split(":")[1])
        group = by_language.setdefault(lang, {"n": 0, "correct": 0, "false_accepts": 0})
        group["n"] += 1
        group["correct"] += row["correct"]
        group["false_accepts"] += row["got"] is not None and bool(set(row["got"])-set(row["acceptable"]))
    report = {"n": len(results), "correct": sum(r["correct"] for r in results),
                "invalid_or_unusable": sum(r["got"] is None for r in results),
                "false_accepts": sum(r["got"] is not None and bool(set(r["got"])-set(r["acceptable"])) for r in results),
                "by_language": by_language,
                "inconsistent_order_pairs": sum(len(v)==2 and v[0]!=v[1] for v in groups.values()),
                "details": results, "label_origin": "constructed_invariant_not_human_gold_or_training"}
    if any("suite" in r for r in expected):
        if not all(isinstance(r.get("suite"), str) and r["suite"] for r in expected):
            raise ValueError("every control needs a suite when using separate suite gates")
        report["by_suite"] = {}
        for suite in sorted({r["suite"] for r in expected}):
            rows = [{k: v for k, v in r.items() if k != "suite"} for r in expected if r["suite"] == suite]
            ids = {r["id"] for r in rows}
            sub = score([r for r in requests if r["id"] in ids], rows,
                        [r for r in predictions if r["id"] in ids], constrained=constrained)
            report["by_suite"][suite] = {k: v for k, v in sub.items() if k != "details"}
    return report


def passes(report):
    """Predeclared minimum for bulk proxy labeling, not a human-quality gate."""
    return (report["n"] >= 30 and report["false_accepts"] == 0 and report["correct"]/report["n"] >= 0.95
            and all(r["n"] and r["correct"]/r["n"] >= 0.9 for r in report["by_language"].values())
            and all(passes(r) for r in report.get("by_suite", {}).values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "score"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--suite", choices=("core", "extended", "phone_mutations", "structures", "money_precision", "surface_variants", "composite", "composite_fresh"), default="core")
    p.add_argument("--requests", type=Path, help="exact versioned requests for scoring")
    p.add_argument("--expected", type=Path)
    p.add_argument("--constraints", action="store_true", help="score model verdicts after literal rejection checks")
    a = p.parse_args()
    if bool(a.requests) != bool(a.expected):
        p.error("--requests and --expected must be supplied together")
    requests, expected = (read(a.requests), read(a.expected)) if a.requests else {
        "core": make, "extended": extended, "phone_mutations": phone_mutations,
        "structures": structures, "money_precision": money_precision, "surface_variants": surface_variants,
        "composite": composite, "composite_fresh": lambda: composite(fresh=True)}[a.suite]()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "prepare":
        write(a.out/"control_requests.jsonl", requests)
        write(a.out/"control_expected.jsonl", expected)
    else:
        result = score(requests, expected, read(a.predictions), constrained=a.constraints)
        (a.out/"control_results.json").write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
