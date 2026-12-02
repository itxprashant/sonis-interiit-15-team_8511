"""Bounded evidence-backed grammar synthesis, adapted from agentic_renderer.

This pilot adapts the writer -> counterexample -> revision protocol, not its
paid-API adapter or arbitrary Python execution. Open models propose declarative
literal templates; trusted number verbalizers are declared reused components.
There are no hidden-ruler labels in prompts. Unmatched/contradictory rules abstain.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import (
    judge_request,
    parse_object,
    read,
    response_indices,
    write,
)
from frontend.retrieval.bank import provenance_ok
from frontend.retrieval.constraints import MOD, norm
from shared.rng import rng_for

POLICY = """Build a small, evidence-backed declarative reading grammar for the requested language and tag.
Use only the provided eligible examples and feedback; do not memorize particular numeric values.
Return only JSON {"rules": [...]}. Each rule has exactly these fields:
"pattern": a literal written template containing {n} exactly once,
"style": "cardinal", "ordinal", or "digits",
"before": spoken words before the number (usually empty),
"after": spoken words after the number (usually a unit or preserved ending),
"singular_after": words after exactly one (or the same as after),
"evidence_ids": supporting example IDs.
The interpreter already verbalizes numbers in the requested language. Cardinal includes point decimals. Ordinal accepts integers only. Digits preserves leading zeroes. Prefix/suffix text matches literally with normalized spaces and is case sensitive. No regex, code, additional placeholders, sign handling, unit conversion or scale conversion is supported. Never turn grams into kilograms or invent a currency. A rule for English ordinal suffixes must spell its literal suffix. Use ordinal style for ORDINAL and cardinal or digits for MEASURE. English words already in source may remain English. An empty rules array is allowed when the evidence is insufficient. Return at most 24 rules. All rules need supporting evidence. Reading agreement alone does not establish correctness."""
FIELDS = {"pattern", "style", "before", "after", "singular_after", "evidence_ids"}
NUMBER = r"(?P<n>[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)"


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def digit_ascii(text):
    return "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in text)


def rule_array(obj):
    if not isinstance(obj, dict) or not isinstance(obj.get("rules"), list) or len(obj["rules"]) > 24:
        raise ValueError("bounded rules array required")
    return obj["rules"]


def validate_rules(obj, lang, tag, allowed):
    result = []
    for r in rule_array(obj):
        if not isinstance(r, dict) or set(r) != FIELDS:
            raise ValueError("unexpected rule schema")
        if any(not isinstance(r[k], str) or len(r[k]) > 120 for k in FIELDS-{"evidence_ids"}):
            raise ValueError("literal rule fields must be short strings")
        if r["pattern"].count("{n}") != 1 or re.search(r"[{}]", r["pattern"].replace("{n}", "")):
            raise ValueError("exactly one numeric placeholder required")
        if r["style"] not in (("ordinal",) if tag == "ORDINAL" else ("cardinal", "digits")):
            raise ValueError("style inconsistent with tag")
        if any(c.isdecimal() for k in ("pattern", "before", "after", "singular_after") for c in r[k]):
            raise ValueError("rules cannot memorize literal numeric values")
        ids = r["evidence_ids"]
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in allowed for i in ids):
            raise ValueError("rule cites missing or ineligible evidence")
        for k in ("before", "after", "singular_after"):
            if "\n" in r[k] or len(r[k].split()) > 12:
                raise ValueError("spoken affix is not a short span")
        result.append(dict(r, lang=lang, tag=tag))
    return result


def render_one(rule, row):
    if (rule["lang"], rule["tag"]) != (row["lang"], row["tag"]):
        return None
    before, after = normalized(rule["pattern"]).split("{n}")
    match = re.fullmatch(re.escape(before)+NUMBER+re.escape(after), digit_ascii(normalized(row["orig"])))
    if not match:
        return None
    raw = match["n"].replace(",", "")
    if len(raw) > 12 or (raw.startswith("0") and len(raw) > 1 and not raw.startswith("0.") and rule["style"] != "digits"):
        return None
    mod = MOD[row["lang"]]
    if rule["style"] == "digits":
        if "." in raw:
            return None
        number = " ".join(mod.cardinal(int(c)) for c in raw)
    elif "." in raw:
        if rule["style"] != "cardinal":
            return None
        whole, frac = raw.split(".")
        point = {"en": "point", "hi": "दशमलव", "ta": "புள்ளி"}[row["lang"]]
        number = mod.cardinal(int(whole))+" "+point+" "+" ".join(mod.cardinal(int(c)) for c in frac)
    elif rule["style"] == "ordinal":
        value = int(raw)
        if row["lang"] == "en" and after in ("st", "nd", "rd", "th"):
            expected = "th" if 10 <= value % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
            if after != expected:
                return None
        number = mod.ordinal(value)
    else:
        number = mod.cardinal(int(raw))
    suffix = rule["singular_after"] if raw == "1" else rule["after"]
    return " ".join(x for x in (rule["before"], number, suffix) if x).strip()


def render(rules, row):
    answers = {s for r in rules if (s := render_one(r, row))}
    if len(answers) == 1:
        return answers.pop()
    return None  # no coverage or a disagreement between applicable rules


def synthesis_requests(rows, out, previous=None, feedback=None):
    if any(r["split"] != "train" or not provenance_ok(r) for r in rows):
        raise ValueError("synthesis accepts only independently checked training examples")
    cells = collections.defaultdict(list)
    for r in rows:
        if r["tag"] in ("MEASURE", "ORDINAL"):
            cells[r["lang"], r["tag"]].append(r)
    requests, tasks = [], []
    for (lang, tag), examples in sorted(cells.items()):
        rng_for("agentic_grammar", lang, tag).shuffle(examples)
        chosen = examples[:48]
        identity = f"{lang}_{tag.lower()}"
        data = {"lang": lang, "tag": tag, "examples": [{k: r[k] for k in ("id", "orig", "reading")} for r in chosen]}
        if previous is not None:
            data["previous_rules"] = [r for r in previous if (r["lang"], r["tag"]) == (lang, tag)]
            # Feedback may only use training IDs, checked before prompt assembly.
            ids = {r["id"] for r in rows}
            if any(r["id"] not in ids for r in feedback or []):
                raise ValueError("feedback contains a nontraining example")
            data["feedback"] = [r for r in feedback or [] if (r["lang"], r["tag"]) == (lang, tag)][:24]
        allowed = [r["id"] for r in chosen] + [r["id"] for r in data.get("feedback", [])]
        evidence = {r["id"]: {k: r[k] for k in ("orig", "lang", "tag")} for r in rows if r["id"] in allowed}
        request = {"id": identity, "messages": [{"role": "system", "content": POLICY},
                       {"role": "user", "content": json.dumps(data, ensure_ascii=False, sort_keys=True)}]}
        request_sha = hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        tasks.append({"id": identity, "lang": lang, "tag": tag, "allowed_evidence": sorted(set(allowed)),
                          "evidence": evidence, "request_sha256": request_sha})
        requests.append(request)
    write(out / "synthesis_requests.jsonl", requests)
    write(out / "tasks.jsonl", tasks)


def compile_responses(tasks, predictions, out, *, admission="response"):
    if admission not in ("response", "rule"):
        raise ValueError("unknown compiler admission policy")
    preds = {r["id"]: r for r in predictions}
    if admission == "rule":
        if (not tasks or len({t["id"] for t in tasks}) != len(tasks)
                or len(preds) != len(predictions) or set(preds) != {t["id"] for t in tasks}):
            raise ValueError("individual admission requires complete unique task/response sets")
        if any((out/name).exists() for name in ("rules.jsonl", "compile_status.jsonl")):
            raise ValueError("compiled rule versions cannot be overwritten")
    rules, status = [], []
    for task in tasks:
        try:
            pred = preds[task["id"]]
            if pred.get("request_sha256") != task["request_sha256"]:
                raise ValueError("grammar response belongs to a different synthesis request")
            obj = parse_object(pred["texts"][0])

            def checked(value, task=task):
                compiled = validate_rules(value, task["lang"], task["tag"], set(task["allowed_evidence"]))
                for rule in compiled:
                    if not any(render_one(rule, task["evidence"][i]) for i in rule["evidence_ids"]):
                        raise ValueError("none of the cited source examples matches this template")
                return compiled

            if admission == "rule":
                proposed = rule_array(obj)
                compiled, rejected = [], []
                for index, rule in enumerate(proposed):
                    try:
                        compiled.extend(checked({"rules": [rule]}))
                    except (ValueError, KeyError, IndexError) as e:
                        rejected.append({"index": index, "error": str(e)})
                state = ("partially_valid" if compiled else "invalid_rules") if rejected else "valid_schema"
                status.append({"id": task["id"], "rules": len(compiled), "proposed": len(proposed),
                                   "rejected": rejected, "status": state})
            else:
                compiled = checked(obj)
                status.append({"id": task["id"], "rules": len(compiled), "status": "valid_schema"})
            rules.extend(compiled)
        except (ValueError, KeyError, IndexError) as e:
            status.append({"id": task["id"], "rules": 0, "status": "invalid", "error": str(e)})
    write(out / "rules.jsonl", rules)
    write(out / "compile_status.jsonl", status)
    print(json.dumps(status, indent=2))


def probe(rules, rows, out):
    predictions, mutations = [], []
    start = __import__("time").perf_counter()
    for r in rows:
        if r["tag"] not in ("MEASURE", "ORDINAL"):
            continue
        reading = render(rules, r)
        key = hashlib.sha256(json.dumps([rules, r["id"]], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        predictions.append({"id": r["id"], "text": reading, "covered": reading is not None,
                                "texts": [reading] if reading else [], "scores": [0.0] if reading else [], "request_sha256": key})
        if reading:
            # Diagnostic invariance checks, not new labeled training examples.
            surface = digit_ascii(r["orig"])
            m = re.search(r"[0-9]+", surface)
            if m:
                mutated = surface[:m.start()]+str(int(m[0])+1)+surface[m.end():]
                other = render(rules, dict(r, orig=mutated))
                if other and norm(other) == norm(reading):
                    mutations.append({"id": r["id"], "original": r["orig"], "mutation": mutated,
                                          "reading": reading, "issue": "number_changed_but_output_did_not"})
    elapsed = __import__("time").perf_counter()-start
    write(out / "grammar_predictions.jsonl", predictions)
    write(out / "mutation_failures.jsonl", mutations)
    (out / "probe.json").write_text(json.dumps({"n": len(predictions), "covered": sum(r["covered"] for r in predictions),
                  "mutation_failures": len(mutations), "seconds": elapsed, "correctness": "requires_independent_judgments"}, sort_keys=True, indent=2)+"\n")


def critique_requests(rules, rows, out):
    reqs = []
    for row in rows:
        if row["tag"] in ("MEASURE", "ORDINAL") and (reading := render(rules, row)):
            reqs.append(judge_request(row, [reading]))
    write(out / "grammar_judge_requests.jsonl", reqs)


def critique_feedback(rules, rows, requests, predictions, out):
    if any(r["split"] != "train" or not provenance_ok(r) for r in rows):
        raise ValueError("repair feedback must come only from checked training data")
    reqs, preds = {r["id"]: r for r in requests}, {r["id"]: r for r in predictions}
    feedback = []
    for row in rows:
        if row["tag"] not in ("MEASURE", "ORDINAL"):
            continue
        reading = render(rules, row)
        pred, req = preds.get(row["id"]), reqs.get(row["id"])
        indices = response_indices(pred, req, constrained=True) if req else None
        if reading is None or indices == []:
            feedback.append({"id": row["id"], "lang": row["lang"], "tag": row["tag"], "orig": row["orig"],
                         "proposed": reading, "independently_accepted_example": row["reading"],
                         "issue": "uncovered" if reading is None else "independent_judge_rejected"})
    rng_for("agentic_feedback").shuffle(feedback)
    write(out / "feedback.jsonl", feedback)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("requests", "compile", "probe", "judge", "feedback"))
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--rules", type=Path)
    p.add_argument("--feedback", type=Path)
    p.add_argument("--requests", type=Path)
    p.add_argument("--admission", choices=("response", "rule"), default="response")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "requests":
        synthesis_requests(read(a.inputs), a.out, read(a.rules) if a.rules else None, read(a.feedback) if a.feedback else None)
    elif a.mode == "compile":
        compile_responses(read(a.inputs), read(a.predictions), a.out, admission=a.admission)
    elif a.mode == "probe":
        probe(read(a.rules), read(a.inputs), a.out)
    elif a.mode == "judge":
        critique_requests(read(a.rules), read(a.inputs), a.out)
    else:
        critique_feedback(read(a.rules), read(a.inputs), read(a.requests), read(a.predictions), a.out)


if __name__ == "__main__":
    main()
