"""Source-mined Tamil money expressions: test typed facts and unchanged context."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

from dataset_generation.data.retrieval_research.build import digest
from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.common.reading.parse import parse_fact
from frontend.common.reading.readings import canonical
from frontend.experiments.pronunciation_editor.anchor_boundary_baseline import HASHES
from frontend.experiments.pronunciation_editor.anchored_candidates import (
    candidates,
    execute,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from tagger.rule_chunker import chunk_facts

SCALES = {"கோடி": 10_000_000, "லட்சம்": 100_000}
PATTERN = re.compile(r"(ரூ\.?)(\s*)([0-9][0-9,]*(?:\.[0-9]+)?)(\s*)(கோடி|லட்சம்)")
GROUPED = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})*,[0-9]{3})")
CONTINUES = re.compile(r"(?:[-–—−+/%₹$€£]|[0-9]|to\b|per\b|வரை|முதல்|தொடங்கி|"
                       r"லிருந்து|இலிருந்து|ரூபா|லட்ச|இலட்ச|கோடி|ஆயிர|மில்லி)", re.IGNORECASE)
ARMS = ("editor_chunks", "practical_reader_chunks", "practical_reader_given_span")


def lexical(c):
    return bool(c) and unicodedata.category(c)[0] in "LNM"


def matches(text):
    for m in PATTERN.finditer(text):
        left, right = text[:m.start()], text[m.end():]
        whole, _, frac = m[3].partition(".")
        if (lexical(left[-1:]) or left.rstrip().endswith(("-", "–", "—", "−", "+", "/", "₹", "$", "€", "£"))
                or lexical(right[:1]) or CONTINUES.match(right.lstrip()) or ("," in whole and not GROUPED.fullmatch(whole))
                or len(whole.replace(",", "")) > 9 or len(frac) > 3):
            continue
        yield m


def expected(amount, scale):
    value = Fraction(amount.replace(",", "")) * SCALES[scale]
    return {"kind": "money", "currency": "INR", "numerator": value.numerator, "denominator": value.denominator}


def variants(text, m):
    prefix, left_space, original, right_space, scale = m.groups()
    direction = -1 if original[-1] == "9" else 1
    changed = original[:-1] + str(int(original[-1]) + direction)
    places = len(original.partition(".")[2])
    delta = Fraction(direction * SCALES[scale], 10 ** places)
    facts = [expected(n, scale) for n in (original, changed)]
    numbers = [Fraction(f["numerator"], f["denominator"]) for f in facts]
    if numbers[1] - numbers[0] != delta:
        raise ValueError("wrong mutation in printed units")
    for notation, marker in (("native", prefix), ("symbol", "₹")):
        for j, n in enumerate((original, changed)):
            group = marker + left_space + n + right_space + scale
            reply = text[:m.start()] + group + text[m.end():]
            yield notation, ("original", "changed")[j], reply, (m.start(), m.start() + len(group)), facts[j]


def practical_record(spec):
    # The practical reader documents a missing 'cur' as INR. Refuse extended
    # specs rather than dropping a sign, rate, minor part, or range endpoint.
    multipliers = {"crore": 10_000_000, "lakh": 100_000, None: 1}
    if (not spec or spec.get("type") != "amount" or not set(spec) <= {"type", "v", "scale", "cur"}
            or spec.get("scale") not in multipliers or "v" not in spec):
        return None
    q = Fraction(str(spec["v"])) * multipliers[spec.get("scale")]
    return {"kind": "money", "currency": spec.get("cur") or "INR", "numerator": q.numerator, "denominator": q.denominator}


def evaluate(text, span, fact):
    a, b = span
    found = {arm: [] for arm in ARMS}
    for g in candidates(text, "ta"):
        if (g["start"], g["end"]) == span:
            for plan in g["plans"]:
                if plan["operation"] == "MONEY":
                    found["editor_chunks"].append((plan["fact"], execute(text, "ta", g, plan)))
    chunks = {(c["start"], c["end"]) for c in chunk_facts(text) if c["type"] == "AMT"}
    for arm, offer in (("practical_reader_chunks", span in chunks), ("practical_reader_given_span", True)):
        if offer:
            spec = parse_fact("AMT", text[a:b])
            if spec and (record := practical_record(spec)) is not None:
                spoken = canonical(spec, "ta")
                if not spoken:
                    raise ValueError("missing realization")
                found[arm].append((record, text[:a] + spoken + text[b:]))
    out = {}
    for arm, items in found.items():
        traces = []
        for record, spoken in items:
            middle_end = len(spoken) - len(text[b:])
            if not (spoken[:a] == text[:a] and spoken[middle_end:] == text[b:]
                    and a < middle_end and spoken[a:middle_end] != text[a:b]):
                raise ValueError("execution did not replace only the verified group")
            traces.append({"record": record, "spoken_group": spoken[a:middle_end], "whole_output_sha256": digest(spoken)})
        out[arm] = {"correct": any(t["record"] == fact for t in traces), "candidates": traces}
    return out


def run(source, out):
    replies = {}
    for split, size in (("train", 2400), ("validation", 600)):
        path = source / (split + ".jsonl")
        if sha(path) != HASHES[split]:
            raise ValueError("refusing anything except the pinned train/exposed validation sources")
        raw = read(path)
        if len(raw) != size or {r["split"] for r in raw} != {split}:
            raise ValueError("partition mismatch")
        replies[split] = {}
        for r in raw:
            if r["pair"] == "ta-en":
                text = " ".join(r["words"])
                if digest(text) != r["raw_text_sha256"]:
                    raise ValueError("source hash mismatch")
                replies[split][r["raw_text_sha256"]] = text
    if replies["train"].keys() & replies["validation"].keys():
        raise ValueError("source leakage between partitions")
    evidence, counts = [], {}
    for split, em in replies.items():
        groups, used = 0, set()
        cells = [f"{n}:{v}" for n in ("native", "symbol") for v in ("original", "changed", "both")]
        arm_counts = {k: Counter(dict.fromkeys(cells, 0)) for k in ARMS}
        for h, text in sorted(em.items()):
            for m in matches(text):
                groups += 1
                used.add(h)
                record = {"split": split, "reply_sha256": h, "source_bounds": list(m.span()), "conditions": {}}
                for notation, value, reply, span, fact in variants(text, m):
                    result = evaluate(reply, span, fact)
                    condition = notation + ":" + value
                    record["conditions"][condition] = {"reply_sha256": digest(reply), "bounds": list(span), "fact": fact, "policies": result}
                    for name, outcome in result.items():
                        arm_counts[name][condition] += outcome["correct"]
                for notation in ("native", "symbol"):
                    for arm in ARMS:
                        both = all(record["conditions"][notation + ":" + v]["policies"][arm]["correct"] for v in ("original", "changed"))
                        arm_counts[arm][notation + ":both"] += both
                evidence.append(record)
        counts[split] = {"distinct_replies": len(em), "eligible_replies": len(used), "expressions": groups,
                             "correct": {k: dict(v) for k, v in arm_counts.items()}}
    if out.exists():
        raise ValueError("use a fresh output directory for an independent replay")
    out.mkdir(parents=True)
    trace = out / "decisions.jsonl"
    write(trace, evidence)
    report = {"policy": "source_mined_tamil_scaled_rupees_v1", "source_files": HASHES, "counts": counts,
                  "decisions_sha256": sha(trace), "natural_holdout_opened": False, "trained": False,
                  "real_tagger_evaluated": False, "native_ratings": 0, "condition_unit": "one eligible original expression"}
    write_json(out / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.source_dir, args.out)["counts"], sort_keys=True))
