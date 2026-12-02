"""Create source edits with exact targets and sealed confirmation formats."""
from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import write
from frontend.editor.facts import plans, transform_record
from shared.paths import EDITOR_DATA
from shared.rng import rng_for

VERSION = "mechanical_editor_v1"
KINDS = ("money", "identifier", "context", "quantity", "ordinal")
LANGS = ("en", "hi", "ta")
_CONTEXT = {
    "en": {
        "money": ["The amount is {x} today.", "Please pay {x} now.", "Your budget is {x} overall."],
        "identifier": ["The code is {x} today.", "Please enter {x} as the code.", "Your reference is {x} exactly."],
        "quantity": ["The count is {x} today.", "Please count {x} items.", "Your total is {x} items."],
        "ordinal": ["Choose the {x} position.", "This is the {x} item.", "Use the {x} entry."],
    },
    "hi": {
        "money": ["राशि {x} है।", "कृपया {x} जमा करें।", "आपका बजट {x} है।"],
        "identifier": ["कोड {x} है।", "कृपया कोड {x} दर्ज करें।", "आपका पहचान नंबर {x} है।"],
        "quantity": ["गिनती {x} है।", "कृपया {x} वस्तुएँ गिनें।", "कुल {x} वस्तुएँ हैं।"],
        "ordinal": ["यह {x} स्थान है।", "कृपया {x} विकल्प चुनें।", "यह {x} क्रम है।"],
    },
    "ta": {
        "money": ["தொகை {x} ஆகும்.", "தயவுசெய்து {x} செலுத்துங்கள்.", "உங்கள் செலவு {x} ஆகும்."],
        "identifier": ["குறியீடு {x} ஆகும்.", "குறியீடு {x} என்பதை உள்ளிடுங்கள்.", "உங்கள் அடையாள எண் {x} ஆகும்."],
        "quantity": ["எண்ணிக்கை {x} ஆகும்.", "மொத்தம் {x} பொருட்கள் உள்ளன.", "உங்கள் மொத்த எண்ணிக்கை {x} ஆகும்."],
        "ordinal": ["இது {x} இடம்.", "தயவுசெய்து {x} தேர்வை எடுங்கள்.", "இது {x} வரிசை."],
    },
}
_NATIVE = {"hi": "०१२३४५६७८९", "ta": "௦௧௨௩௪௫௬௭௮௯", "en": "0123456789"}
_CUR = {"INR": ("₹", "rupees", "रुपये", "ரூபாய்"),
        "USD": ("$", "dollars", "डॉलर", "டாலர்"),
        "EUR": ("€", "euros", "यूरो", "யூரோ"),
        "GBP": ("£", "pounds", "पाउंड", "பவுண்டு")}
_SCALE = [(1, ""), (1000, "k"), (100000, "lakh"), (10000000, "cr")]


def record(kind, numerator, denominator=1, *, currency=None):
    """Construction oracle: independent from the runtime surface parser."""
    if kind == "identifier":
        return {"kind": kind, "digits": str(numerator)}
    v = Fraction(numerator, denominator)
    r = {"kind": kind, "numerator": v.numerator, "denominator": v.denominator}
    if currency is not None:
        r["currency"] = currency
    return r


def _row(family, side, split, lang, kind, stem, surface, target, operation, template, fmt):
    before, after = template.split("{x}")
    text = before+surface+after
    start, end = len(before), len(before)+len(surface)
    row = {"id": family+":"+side, "family_id": family, "split": split, "lang": lang,
               "kind": kind, "stem_id": str(stem), "format": fmt, "text": text,
               "target_fact": target, "target_operation": operation, "target_span": [start, end],
               "provenance": {"origin": "mechanical_construction", "spec": VERSION, "human_gold": False,
                               "model_judge": False, "incumbent_reading_target": False}}
    lattice = plans(text, lang)
    if not any(p["fact"] == target and [p["start"], p["end"]] == [start, end]
               and p["operation"] == operation for p in lattice):
        raise ValueError("construction exceeds the declared editor language: "+row["id"])
    return row


def pair(stem, lang, kind, split, index):
    family = f"{VERSION}:{split}:{lang}:{kind}:{stem}"
    context_index = 2 if split == "confirmation" else index % 2
    numerical = stem*10+1
    changed = numerical+2
    template_kind = "identifier" if kind == "context" else kind
    template = _CONTEXT[lang][template_kind][context_index]
    fmt = "ascii"
    if kind == "money":
        currency = tuple(_CUR)[index % len(_CUR)]
        scale, suffix = _SCALE[(index // len(_CUR)) % len(_SCALE)]
        coefficient = f"{numerical//100}.{numerical%100:02d}"
        mutated = f"{changed//100}.{changed%100:02d}"
        names = _CUR[currency]
        native_currency = names[LANGS.index(lang)+1]
        if split == "confirmation":
            render = lambda v: v+(" "+suffix if suffix else "")+" "+currency
            fmt = "iso_after_scale"
        elif split == "validation":
            render = lambda v: names[0]+" "+v+(" "+suffix if suffix else "")
            fmt = "spaced_symbol"
        elif index % 2:
            render = lambda v: v+(" "+suffix if suffix else "")+" "+native_currency
            fmt = "native_currency_after"
        else:
            render = lambda v: names[0]+v+(" "+suffix if suffix else "")
            fmt = "attached_symbol"
        source, other = render(coefficient), render(mutated)
        target = record("money", numerical*scale, 100, currency=currency)
        second = record("money", changed*scale, 100, currency=currency)
        operation = other_op = "MONEY"
        relation = {"kind": "value", "ratio": str(Fraction(changed, numerical))}
    elif kind in ("identifier", "context"):
        digits = "0"+str(numerical) if kind == "identifier" else str(numerical)
        source, other = digits, "0"+digits if kind == "identifier" else digits
        target = record("identifier", source)
        second = record("identifier", other) if kind == "identifier" else record("quantity", int(other))
        operation, other_op = "DIGITS", "DIGITS" if kind == "identifier" else "QUANTITY"
        relation = {"kind": "leading_zero"} if kind == "identifier" else {"kind": "context", "digits": digits}
    else:
        if kind == "ordinal":
            ending = {"en": "st", "hi": "वाँ", "ta": "ஆவது"}[lang]
            changed_ending = {"en": "rd", "hi": "वाँ", "ta": "ஆவது"}[lang]
            # These numbers always end in 01/03, 11/13, ..., 91/93.
            if lang == "en" and numerical % 100 == 11:
                ending = "th"
            if lang == "en" and changed % 100 == 13:
                changed_ending = "th"
            source, other = str(numerical)+ending, str(changed)+changed_ending
            operation = other_op = "ORDINAL"
        else:
            source, other = str(numerical), str(changed)
            operation = other_op = "QUANTITY"
        target, second = record(kind, numerical), record(kind, changed)
        relation = {"kind": "value", "ratio": str(Fraction(changed, numerical)), "after_digits": str(changed)}
    if split == "confirmation" and kind != "money":
        # Hold native digit forms out of both training and model selection.
        table = str.maketrans("0123456789", _NATIVE[lang])
        source, other = source.translate(table), other.translate(table)
        fmt = "native_digits" if lang != "en" else "ascii_new_context"
    left = _row(family, "original", split, lang, kind, stem, source, target, operation, template, fmt)
    other_template = _CONTEXT[lang]["quantity"][context_index] if kind == "context" else template
    right = _row(family, "mutation", split, lang, kind, stem, other, second, other_op, other_template, fmt)
    if transform_record(target, relation) != second:
        raise ValueError("mechanical relation contradicts constructed targets")
    return {"id": family, "original": left, "mutation": right, "relation": relation}


def build(out, train_per_kind=80, validation_per_kind=24, confirmation_per_kind=24):
    out = Path(out)
    if out.exists():
        raise ValueError("use a new immutable dataset version")
    counts = {"train": train_per_kind, "validation": validation_per_kind, "confirmation": confirmation_per_kind}
    if min(counts.values()) < 1 or sum(counts.values())*len(KINDS)*len(LANGS) > 9500:
        raise ValueError("invalid or excessive corpus size")
    stems = list(range(101, 9999))
    rng_for(VERSION, "global_stem_partition").shuffle(stems)
    offset, manifest = 0, {"version": VERSION, "seed": 4, "label_origin": "mechanical_not_human_or_model_gold", "files": {}}
    for split, count in counts.items():
        pairs = []
        for lang in LANGS:
            for kind in KINDS:
                for index in range(count):
                    pairs.append(pair(stems[offset], lang, kind, split, index))
                    offset += 1
        write(out/(split+".pairs.jsonl"), pairs)
        manifest["files"][split] = {"pairs": len(pairs), "rows": 2*len(pairs),
            "sha256": hashlib.sha256((out/(split+".pairs.jsonl")).read_bytes()).hexdigest(),
            "sealed": split == "confirmation"}
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+"\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=EDITOR_DATA/"out"/VERSION)
    p.add_argument("--train-per-kind", type=int, default=80)
    p.add_argument("--validation-per-kind", type=int, default=24)
    p.add_argument("--confirmation-per-kind", type=int, default=24)
    a = p.parse_args()
    print(json.dumps(build(a.out, a.train_per_kind, a.validation_per_kind, a.confirmation_per_kind), indent=2))


if __name__ == "__main__":
    main()
