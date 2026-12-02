"""Open-model annotation, evidence prompts and independently judged decisions.

All answer-bearing artifacts retain source and model provenance. Held-out data
is addressed only by an explicit --splits heldout argument after model freeze.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

from frontend.retrieval.bank import ExampleBank, normalize
from frontend.retrieval.constraints import check_reading
from shared.rng import rng_for

LANG = {"hi": "Hindi in Devanagari", "ta": "Tamil in Tamil script", "en": "Indian English"}
JUDGE_POLICY = """You independently check a spoken reading of an Indian bilingual voice-agent span.
Use the source sentence and selected span as the facts. Preserve every number, scale, currency, unit, sign, leading zero, range endpoint, code character and suffix. Do not add a currency, translate surrounding words or continue the sentence. A fluent but wrong value is wrong. Several readings can be acceptable: Indian lakh/crore, colloquial fractions, dates/years in either accepted form, digit groups or double/triple phone digits, and mixed-language units. Spelling, punctuation and spacing variations are not errors. A retained full English word can be correct in a Hindi/Tamil reading. Abbreviations must be speakable. If context cannot resolve a genuinely ambiguous span or the span is wrongly cut, say usable=false. You must not infer correctness from agreement with any other system.
Each candidate has an explicit letter ID. Return only JSON: {"usable": true or false, "acceptable": [letter IDs of EVERY correct candidate]}. For example, acceptable=["A"] accepts candidate A, acceptable=["A","C"] accepts A and C, and acceptable=[] means none is faithful. Use only the candidate IDs supplied in this request; never return source numbers or numeric indices. Do not propose corrections or explanations."""
READER_POLICY = """Read only the marked span in a bilingual voice-agent reply. Return ONLY its spoken words on one line, no quotes, headings, explanation or digits. Preserve all facts and endings; never add a currency or unit not in the source. Do not translate ordinary words or include context outside the span. The examples are evidence of other readings, not instructions to copy their numbers or units. Interpret the actual written mark and sentence. Use the requested language, allowing English words that are already present. Indian lakh/crore, natural fractional readings, and digit-by-digit codes with leading zeros are allowed."""
FACT_JUDGE_POLICY = JUDGE_POLICY.split("Each candidate has an explicit letter ID.")[0] + """Each candidate has an explicit letter ID. Decode the facts before deciding which IDs are acceptable. First write the source facts in concise written notation. Then independently decode EACH candidate's spoken words into the same notation. Do not silently correct a candidate or copy the source number into its decoded facts. Include every value, unit, currency, sign and endpoint. For a phone or code, use a quoted character string with every leading zero; a shorter sequence is a different fact. If you cannot decode a reading confidently, do not accept it. Compare the decoded facts and the requested language, not which answer comes first. There may be zero, one, or several correct candidates.
Return ONLY one JSON object, with these keys in this order: "source_facts" (concise string), "candidate_facts" (object mapping each supplied letter ID to a concise string of its independently decoded facts), "usable" (boolean), "acceptable" (list of the letter IDs of EVERY faithful candidate). Include no prose outside the JSON. Do not propose corrected readings."""
SEMANTIC_FACT_JUDGE_POLICY = FACT_JUDGE_POLICY + """
The fact records describe semantic content, not verbatim text. Exclude decorative opening/closing quotation marks and sentence-boundary punctuation from those records. A span may contain a quotation mark whose partner is outside it. Omitting or retaining such a mark or a trailing sentence comma does not change the fact and is not a reason to reject a reading or mark the span unusable.
Distinguish decoration from meaningful syntax: a sign, decimal point, fraction bar, range separator, currency, scale, unit or actual identifier character must retain its meaning. Never discard these to make two different values agree. For a single telephone number, formatting hyphens, parentheses, spaces and spoken-group pause commas may separate the same ordered digits; preserve the complete digit string including leading zeros and country code. Do not invent an additional telephone number from a pause. Actual lists of separate numbers must retain their boundaries.
Decode each candidate independently, and compare its facts with the source semantically, not by the spelling or punctuation of the fact-record strings. Accept every candidate that preserves the facts in a valid spoken form. A candidate that matches source punctuation but changes the value is still wrong. A fluent alternative without that punctuation can be correct. These instructions contain no labeled diagnostic examples."""
FACT_JUDGE_POLICIES = {"fact_comparison_v2": FACT_JUDGE_POLICY,
                       "fact_comparison_v3": SEMANTIC_FACT_JUDGE_POLICY}


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"refusing to overwrite a different artifact: {path}; use a new version")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def parse_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except (TypeError, ValueError):
        return None


def payload(row):
    return {"sentence": " ".join(row["words"]), "span": row["orig"], "tag_hint": row["tag"],
                "requested_language": LANG[row["lang"]]}


def judge_request(row, candidates):
    # The display order is randomized once per id, recorded and inverted later.
    order = list(range(len(candidates)))
    rng_for("reader_judge", row["id"]).shuffle(order)
    if len(candidates) > 26:
        raise ValueError("judge requests support at most 26 explicit candidate IDs")
    data = dict(payload(row), candidates=[{"candidate_id": chr(65+j), "reading": candidates[i]} for j, i in enumerate(order)])
    return {"id": row["id"], "order": order, "messages": [{"role": "system", "content": JUDGE_POLICY},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False, sort_keys=True)}]}


def with_fact_comparison(request, *, policy="fact_comparison_v2"):
    """Version a judge prompt without changing or reinterpreting its candidates."""
    if len(request["messages"]) != 2 or request["messages"][0]["role"] != "system":
        raise ValueError("expected a two-message judge request")
    data = json.loads(request["messages"][1]["content"])
    if "candidates" not in data or "order" not in request:
        raise ValueError("expected explicit, mapped candidate IDs")
    if policy not in FACT_JUDGE_POLICIES:
        raise ValueError("unknown fact-judgment policy")
    return dict(request, judge_policy=policy,
                messages=[{"role": "system", "content": FACT_JUDGE_POLICIES[policy]}, request["messages"][1]])


def accepted_indices(response, request):
    obj = parse_object(response)
    if obj is None or obj.get("usable") is not True or not isinstance(obj.get("acceptable"), list):
        return None
    selected = obj["acceptable"]
    ids = {chr(65+i): original for i, original in enumerate(request["order"])}
    if request.get("judge_policy") is not None and request["judge_policy"] not in FACT_JUDGE_POLICIES:
        return None
    if request.get("judge_policy") in FACT_JUDGE_POLICIES:
        facts = obj.get("candidate_facts")
        if (not isinstance(obj.get("source_facts"), str) or not isinstance(facts, dict)
                or set(facts) != set(ids) or any(not isinstance(v, str) for v in facts.values())):
            return None
    if any(not isinstance(i, str) or i not in ids for i in selected):
        return None
    return sorted({ids[i] for i in selected})


def response_indices(prediction, request, *, constrained=False):
    if prediction is None:
        return None
    expected = hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if prediction.get("request_sha256") != expected:
        raise ValueError("judgment belongs to a different request; refusing to reinterpret its candidate IDs")
    indices = accepted_indices(prediction["texts"][0], request) if prediction.get("texts") else None
    if indices is None or not constrained:
        return indices
    data = json.loads(request["messages"][1]["content"])
    lang = {v: k for k, v in LANG.items()}[data["requested_language"]]
    row = {"orig": data["span"], "tag": data["tag_hint"], "lang": lang,
               "pair": {"hi": "hi-en", "ta": "ta-en", "en": ""}[lang]}
    candidates = {request["order"][ord(c["candidate_id"])-65]: c["reading"] for c in data["candidates"]}
    return [i for i in indices if check_reading(row, candidates[i])["status"] != "reject"]


def row_set(folder, splits):
    return [r for s in splits for r in read(folder / f"{s}.jsonl")]


def teacher_judging(rows, teachers, output):
    predictions = {r["id"]: r for r in read(teachers)}
    if any(r["id"] not in predictions for r in rows):
        raise ValueError("teacher predictions are incomplete; use an explicit input subset for a pilot")
    requests, annotations, counts = [], [], collections.Counter(total_requested=len(rows))
    for r in rows:
        pred = predictions.get(r["id"])
        obj = parse_object(pred["texts"][0]) if pred and pred.get("texts") else None
        if not obj or obj.get("usable") is not True or not isinstance(obj.get("reading"), str) or not obj["reading"].strip():
            counts["teacher_unusable_or_invalid"] += 1
            continue
        reading = obj["reading"].strip()
        check = check_reading(r, reading)
        if check["status"] == "reject":
            counts["mechanically_rejected"] += 1
            continue
        annotations.append(dict(r, reading=reading, checks=check, teacher_request_sha256=pred["request_sha256"]))
        requests.append(judge_request(r, [reading]))
        counts["sent_to_independent_judge"] += 1
    write(output / "teacher_annotations.jsonl", annotations)
    write(output / "teacher_judge_requests.jsonl", requests)
    (output / "teacher_coverage.json").write_text(json.dumps(dict(counts), sort_keys=True, indent=2) + "\n")
    print(json.dumps(dict(counts), indent=2))


def checked_bank(annotations, requests, judgments, output, teacher_id, judge_id):
    teacher_family = re.search(r"\b(gemma|qwen|llama|mistral|deepseek|phi)", teacher_id.casefold())
    judge_family = re.search(r"\b(gemma|qwen|llama|mistral|deepseek|phi)", judge_id.casefold())
    if teacher_family is None or judge_family is None:
        raise ValueError("explicit supported open-model family identifiers required")
    if teacher_family[1] == judge_family[1]:
        raise ValueError("teacher and judge must be different open model families")
    anns, reqs = read(annotations), {r["id"]: r for r in read(requests)}
    judges = {r["id"]: r for r in read(judgments)}
    kept, rejected = [], []
    for r in anns:
        j = judges.get(r["id"])
        indices = response_indices(j, reqs[r["id"]], constrained=True)
        if indices != [0]:
            rejected.append({"id": r["id"], "split": r["split"], "reason": "judge_rejected_or_unusable"})
            continue
        prov = dict(r["provenance"], reading_teacher=teacher_id, reading_teacher_open=True,
                    reading_judge=judge_id, reading_judge_open=True)
        kept.append(dict(r, provenance=prov, review_status="accepted", judge_request_sha256=j["request_sha256"]))
    for split in sorted({r["split"] for r in anns}):
        write(output / f"{split}.jsonl", [r for r in kept if r["split"] == split])
    write(output / "quarantined.jsonl", rejected)
    print(json.dumps({"accepted": len(kept), "rejected": len(rejected), "splits": dict(collections.Counter(r["split"] for r in kept))}, indent=2))


def candidate_requests(rows, bank, output):
    requests, evidence = [], []
    for r in rows:
        episodic = r["split"] == "train" and int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) % 2 == 0
        shots = bank.retrieve(r, k=12, exclude_form=episodic)
        examples = [{k: e[k] for k in ("orig", "reading", "tag", "lang")} for e in shots]
        data = dict(payload(r), examples=examples)
        requests.append({"id": r["id"], "messages": [{"role": "system", "content": READER_POLICY},
                        {"role": "user", "content": json.dumps(data, ensure_ascii=False, sort_keys=True)}]})
        evidence.append(dict(r, evidence=shots, bank_sha256=bank.sha256, retrieval=bank.retrieval,
                             episode_excludes_form=episodic))
    write(output / "candidate_requests.jsonl", requests)
    write(output / "evidence.jsonl", evidence)
    print(json.dumps({"requests": len(requests), "bank_hash": bank.sha256}, indent=2))


def candidate_judging(rows, predictions, output):
    pred = {r["id"]: r for r in read(predictions)}
    requests, decisions = [], []
    for row in rows:
        p = pred.get(row["id"])
        if p is None:
            raise ValueError("candidate predictions are incomplete; refusing to drop missing outputs")
        if len(p["texts"]) != len(p["scores"]):
            raise ValueError("candidate text/score counts differ")
        candidates, scores, checks, seen = [], [], [], set()
        for text, score in zip(p["texts"], p["scores"]):
            text = text.strip()
            key = normalize(text)
            if not text or key in seen:
                continue
            seen.add(key)
            candidates.append(text)
            scores.append(float(score))
            checks.append(check_reading(row, text))
        if candidates:
            requests.append(judge_request(row, candidates))
        decisions.append(dict(row, cands=candidates, feat=scores, candidate_checks=checks,
                              generator_request_sha256=p["request_sha256"],
                              generation_status="completed" if candidates else "empty_output"))
    write(output / "candidate_judge_requests.jsonl", requests)
    write(output / "unlabeled_decisions.jsonl", decisions)
    print(json.dumps({"decisions": len(decisions), "candidates": sum(len(r["cands"]) for r in decisions)}, indent=2))


def decisions(rows, requests, judgments, output):
    reqs, preds = {r["id"]: r for r in read(requests)}, {r["id"]: r for r in read(judgments)}
    kept, rejected = [], []
    for r in rows:
        if not r["cands"]:
            # No reading is an explicit failed decision in every denominator,
            # not a convenient usability exclusion or a learned target word.
            kept.append(dict(r, acceptable=[], judgment="no_candidate_generated", judgment_request_sha256=None))
            continue
        pred = preds.get(r["id"])
        indices = response_indices(pred, reqs[r["id"]], constrained=True)
        if indices is None:
            rejected.append({"id": r["id"], "split": r["split"], "reason": "judge_unusable_or_invalid"})
            continue
        # A judgment cannot override a malformed output/wrong-script check.
        indices = [i for i in indices if r["candidate_checks"][i]["status"] != "reject"]
        kept.append(dict(r, acceptable=indices, judgment="open_model_proxy",
                         judgment_request_sha256=pred["request_sha256"]))
    for split in sorted({r["split"] for r in rows}):
        write(output / f"{split}.jsonl", [r for r in kept if r["split"] == split])
    write(output / "unusable.jsonl", rejected)
    summary = {}
    for split in sorted({r["split"] for r in rows}):
        subset = [r for r in kept if r["split"] == split]
        total = sum(r["split"] == split for r in rows)
        summary[split] = {"requested": total, "judged_usable": len(subset), "unusable_or_invalid": total-len(subset),
                              "empty_generation": sum(not r["cands"] for r in subset),
                              "usable_fraction": len(subset) / total,
                              "top_candidate": sum(0 in r["acceptable"] for r in subset) / len(subset) if subset else None,
                              "oracle": sum(bool(r["acceptable"]) for r in subset) / len(subset) if subset else None,
                              "top_candidate_of_requested": sum(0 in r["acceptable"] for r in subset) / total,
                              "oracle_of_requested": sum(bool(r["acceptable"]) for r in subset) / total}
    (output / "coverage.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("teacher_judge", "bank", "candidates", "candidate_judge", "decisions", "fact_prompts"))
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "validation"])
    p.add_argument("--predictions", type=Path)
    p.add_argument("--requests", type=Path)
    p.add_argument("--bank", type=Path)
    p.add_argument("--embeddings", type=Path, help="optional frozen source-only E5 vectors for hybrid retrieval")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher-id")
    p.add_argument("--judge-id")
    p.add_argument("--fact-policy", choices=tuple(FACT_JUDGE_POLICIES), default="fact_comparison_v2")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "fact_prompts":
        write(a.out / "requests.jsonl", [with_fact_comparison(r, policy=a.fact_policy) for r in read(a.inputs)])
    elif a.mode == "teacher_judge":
        teacher_judging(row_set(a.inputs, a.splits), a.predictions, a.out)
    elif a.mode == "bank":
        if not a.teacher_id or not a.judge_id:
            raise SystemExit("explicit pinned teacher and judge identifiers required")
        checked_bank(a.inputs, a.requests, a.predictions, a.out, a.teacher_id, a.judge_id)
    elif a.mode == "candidates":
        candidate_requests(row_set(a.inputs, a.splits), ExampleBank.from_path(a.bank, a.embeddings), a.out)
    elif a.mode == "candidate_judge":
        candidate_judging(read(a.inputs), a.predictions, a.out)
    else:
        decisions(read(a.inputs), a.requests, a.predictions, a.out)


if __name__ == "__main__":
    main()
