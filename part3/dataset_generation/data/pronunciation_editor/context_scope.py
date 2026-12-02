"""Controlled role binding with matched words and independently split clauses."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import transform_operation, transform_record
from shared.paths import EDITOR_DATA
from shared.rng import rng_for

from .build import LANGS, _row, record

VERSION = "context_scope_v2"
KINDS = ("context", "identifier", "quantity", "quantity_zero", "identifier_value")
# Programmatic clauses, not collected utterances or human pronunciation gold.
# Each clause contains one positive role, one excluded role and one numeral.
CLAUSES = {
    "en": {
        "train": (
            "The value {x} is the {role}, not the {other}.",
            "The {other} is unknown; the {role} is {x}.",
            "Use {x} for the {role}; leave the {other} blank.",
            "This is the {role} {x}. It is unrelated to the {other}.",
            "For the {role}, enter {x}. Ignore the {other} field.",
            "The {other} field is empty, but the {role} field contains {x}.",
        ),
        "validation": (
            "The {other} entry was removed; {x} belongs to the {role}.",
            "Although the form asks for the {other}, {x} actually gives the {role}.",
        ),
        "confirmation": (
            "It is the {role} that has value {x}; no {other} is provided.",
            "The value {x} should fill the {role} rather than the {other}.",
            "Regarding the {role} and the {other}, only the former has value {x}.",
        ),
    },
    "hi": {
        "train": (
            "यह {other} नहीं, {role} है और इसका मान {x} है।",
            "{other} अज्ञात है; {role} है {x}।",
            "{role} के लिए {x} दर्ज करें; {other} का खाना खाली रखें।",
            "{role} {x} है। इसका {other} से कोई संबंध नहीं है।",
            "{other} को अनदेखा करें। {role} में {x} भरें।",
            "{role} के खाने में {x} है, जबकि {other} का खाना खाली है।",
        ),
        "validation": (
            "{other} की जानकारी हटा दी गई; {x} वास्तव में {role} है।",
            "फ़ॉर्म में {other} पूछा गया था, लेकिन {x} से {role} मिलता है।",
        ),
        "confirmation": (
            "{x} केवल {role} बताता है; {other} की जानकारी नहीं दी गई।",
            "{x} को {other} की जगह {role} समझें।",
            "{role} और {other} में से केवल पहले का मान {x} है।",
        ),
    },
    "ta": {
        "train": (
            "இது {other} அல்ல; {role} என்பது {x}.",
            "{other} தெரியவில்லை; {role} என்பது {x}.",
            "{role} என்ற இடத்தில் {x} எழுதவும்; {other} என்ற இடத்தை காலியாக விடவும்.",
            "{role} என்பது {x}. இதற்கும் {other} என்பதற்கும் தொடர்பு இல்லை.",
            "{other} என்பதை புறக்கணிக்கவும். {role} என்ற இடத்தில் {x} நிரப்பவும்.",
            "{role} என்ற புலத்தில் {x} உள்ளது, ஆனால் {other} என்ற புலம் காலியாக உள்ளது.",
        ),
        "validation": (
            "{other} பற்றிய தகவல் நீக்கப்பட்டது; {x} என்பது {role}.",
            "படிவம் {other} கேட்டாலும், {x} என்பது உண்மையில் {role}.",
        ),
        "confirmation": (
            "{x} என்பது {role} மட்டுமே; {other} தரப்படவில்லை.",
            "{x} என்பதை {other} என்பதற்குப் பதிலாக {role} என எடுத்துக்கொள்ளவும்.",
            "{role}, {other} ஆகியவற்றில் முந்தையதன் மதிப்பு மட்டும் {x} என தரப்பட்டுள்ளது.",
        ),
    },
}
ROLES = {"en": ("reference code", "item count"), "hi": ("पहचान कोड", "कुल गिनती"),
         "ta": ("அடையாளக் குறியீடு", "மொத்த எண்ணிக்கை")}


def word_bag(text):
    # Include Indic combining marks by delimiting on whitespace/punctuation,
    # instead of relying on ASCII words or stripping native vowel signs.
    return Counter(re.findall(r"[^\s.,;:!?।]+", text))


def pair(stem, lang, kind, split, index):
    templates = CLAUSES[lang][split]
    template_id = index % len(templates)
    is_id = kind in ("identifier", "identifier_value")
    if kind == "context":
        is_id = (index // len(templates)) % 2 == 0
    number = stem * 10 + 1
    digits = "0" + str(number)
    other_digits = digits
    other_id = is_id
    if kind == "context":
        other_id = not is_id
        relation = {"kind": "context", "digits": digits}
    elif kind in ("identifier", "quantity_zero"):
        other_digits = "0" + digits
        relation = {"kind": "leading_zero"}
    else:
        other_digits = "0" + str(number + 2)
        relation = {"kind": "value", "ratio": str(Fraction(number + 2, number)), "after_digits": other_digits}
    family = f"{VERSION}:{split}:{lang}:{kind}:{stem}"
    rows = []
    for side, value, identifier in (("original", digits, is_id), ("mutation", other_digits, other_id)):
        positive, negative = ROLES[lang] if identifier else ROLES[lang][::-1]
        template = templates[template_id].format(role=positive, other=negative, x="{x}")
        target = record("identifier", value) if identifier else record("quantity", int(value))
        row = _row(family, side, split, lang, kind, stem, value, target,
                   "DIGITS" if identifier else "QUANTITY", template, "ascii_leading_zero")
        row["provenance"]["spec"] = VERSION
        row["context_template"] = f"{lang}:{split}:{template_id}"
        rows.append(row)
    result = {"id": family, "original": rows[0], "mutation": rows[1], "relation": relation}
    if (transform_record(rows[0]["target_fact"], relation) != rows[1]["target_fact"]
            or transform_operation(rows[0]["target_operation"], relation) != rows[1]["target_operation"]):
        raise ValueError("role or value intervention contradicts its construction")
    if kind == "context" and word_bag(rows[0]["text"]) != word_bag(rows[1]["text"]):
        raise ValueError("context intervention must preserve the complete word multiset")
    return result


def excluded_stems(directory):
    """Only the already evaluated constructed v1, never a natural-corpus holdout."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["version"] != "mechanical_editor_v1":
        raise ValueError("exclusion source must be the already completed constructed v1")
    stems, hashes = set(), {}
    for split in ("train", "validation", "confirmation"):
        path = directory / (split + ".pairs.jsonl")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["files"][split]["sha256"]:
            raise ValueError("changed v1 stem-exclusion source")
        stems.update(int(p["original"]["stem_id"]) for p in read(path))
        hashes[split] = digest
    return stems, hashes


def build(out, exclude_data_dir):
    out = Path(out)
    if out.exists():
        raise ValueError("new immutable context dataset required")
    excluded, hashes = excluded_stems(exclude_data_dir)
    stems = [n for n in range(101, 9999) if n not in excluded]
    rng_for(VERSION, "global_stem_partition").shuffle(stems)
    counts = {"train": 96, "validation": 24, "confirmation": 24}
    needed = sum(counts.values()) * len(KINDS) * len(LANGS)
    if len(stems) < needed:
        raise ValueError("insufficient unseen numerical stems")
    manifest = {"version": VERSION, "seed": 4, "label_origin": "mechanical_not_human_or_model_gold",
                    "excluded_v1_files": hashes, "excluded_stems": len(excluded), "files": {},
                    "scope": "one_anchor_role_binding_controlled_grammar_not_natural_replies"}
    offset = 0
    for split, count in counts.items():
        pairs = []
        for lang in LANGS:
            for kind in KINDS:
                for index in range(count):
                    pairs.append(pair(stems[offset], lang, kind, split, index))
                    offset += 1
        path = out / (split + ".pairs.jsonl")
        write(path, pairs)
        manifest["files"][split] = {"pairs": len(pairs), "rows": 2 * len(pairs),
                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                        "sealed": split == "confirmation",
                                        "templates": len(CLAUSES["en"][split]) * len(LANGS)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=EDITOR_DATA / "out" / VERSION)
    p.add_argument("--exclude-data-dir", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.out, a.exclude_data_dir), indent=2))


if __name__ == "__main__":
    main()
