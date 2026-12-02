"""Build matched construction-family development packs; never open a natural holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import (
    atoms,
    fold_digits,
    plans,
    transform_operation,
    transform_record,
)
from shared.paths import EDITOR_DATA
from shared.rng import rng_for

from .build import _NATIVE, LANGS, record
from .role_frames import DEV, FRAMES, ROLES, TRAIN, VALUE

VERSION = "role_constructions_v1"
COUNTS = {"narrow": 288, "broad": 288, "dev": 144}
HISTORICAL = {s: ("train", "validation", "confirmation") for s in
              ("mechanical_editor_v1", "context_scope_v2", "context_confirmation_v3")}
HISTORICAL.update(context_order_v1=("train", "validation"), group_confirmation_v1=("numeric", "context"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(family, lang, order, first_value, surface, identifier):
    pos, neg = ROLES[lang] if identifier else ROLES[lang][::-1]
    pattern = FRAMES[family][lang][order]
    if (pattern.count("{p}"), pattern.count("{q}")) != (1, 1) or (pattern.index("{p}") > pattern.index("{q}")) != bool(order):
        raise ValueError("both source role phrases required once in the declared order")
    wording = pattern.format(p="«" + pos + "»", q="«" + neg + "»")
    literal = VALUE[lang].format(x=surface)
    return (literal + " " + wording) if first_value else (wording + " " + literal)


def cell(family, slot_family, lang, order, i, number, split):
    native = lang != "en" and (i // 2) % 2
    mutation = "leading_zero" if i % 2 == 0 else "value"
    left = ("0" if (i + i // 2) % 2 else "") + str(number)
    right = "0" + left if mutation == "leading_zero" else left[:-len(str(number))] + str(number + 1)
    digits = (left, right)
    uid = f"{VERSION}:{split}:{slot_family}:{lang}:{i}:{order}"
    relation = {"kind": mutation} if mutation == "leading_zero" else {
        "kind": "value", "ratio": str(Fraction(int(right), int(left))), "after_digits": right}
    # Coordinate order: identifier/original, identifier/mutated,
    # quantity/original, quantity/mutated. Both roles see identical digits.
    rows = []
    for role in ("DIGITS", "QUANTITY"):
        for j, value in enumerate(digits):
            surface = value.translate(str.maketrans("0123456789", _NATIVE[lang])) if native else value
            text = render(family, lang, order, i % 2 == (i // 2) % 2, surface, role == "DIGITS")
            start = text.index(surface)
            rows.append({"id": f"{uid}:{role}:{j}", "lang": lang, "text": text, "kind": "context",
                "format": "native" if native else "ascii", "target_operation": role, "target_span": [start, start + len(surface)],
                "target_fact": record("identifier", value) if role == "DIGITS" else record("quantity", int(value))})
    return {"id": uid, "family": family, "slot_family": slot_family, "lang": lang, "stem": number, "replicate": i, "order": order,
                "split": split, "digits": list(digits), "relation": relation, "rows": rows}


def edges(c):
    return [(0, 1, c["relation"]), (2, 3, c["relation"]),
            (0, 2, {"kind": "context", "digits": c["digits"][0]}),
            (1, 3, {"kind": "context", "digits": c["digits"][1]})]


def exclusions(root):
    taken, sources = set(), {}
    for version, names in HISTORICAL.items():
        d = root / version; manifest = json.loads((d / "manifest.json").read_text())
        if set(manifest["files"]) != set(names) or manifest["version"] != version:
            raise ValueError("unchanged complete previously exposed constructed versions required")
        for name in names:
            file = d / (name + ".pairs.jsonl"); digest = sha(file)
            if digest != manifest["files"][name]["sha256"]:
                raise ValueError("historical exclusion input changed")
            sources[version + "/" + file.name] = digest
            for pair in read(file):
                for side in ("original", "mutation"):
                    nums = [a["text"] for a in atoms(pair[side]["text"]) if a["kind"] == "number"]
                    if len(nums) != 1: raise ValueError("single historical source anchor required")
                    taken.add(int(fold_digits(nums[0]).replace(".", "").replace(",", "")))
    return taken, sources


def generate(excluded):
    groups = {n: [] for n in COUNTS}
    used = set(excluded); rng = rng_for(VERSION, "disjoint_stems")
    for split, families, repeats in (("train", TRAIN, 8), ("dev", DEV, 4)):
        for fi, family in enumerate(families):
            for lang in LANGS:
                for i in range(repeats):
                    while True:
                        number = rng.randrange(12000, 93000)
                        if number not in used and number + 1 not in used: break
                    used.update((number, number + 1))
                    for order in range(2):
                        if split == "train":
                            groups["narrow"].append(cell(TRAIN[fi % 2], family, lang, order, i, number, split))
                        groups["dev" if split == "dev" else "broad"].append(cell(family, family, lang, order, i, number, split))
    return groups


def audit(groups, excluded=()):
    if {k: len(v) for k,v in groups.items()} != COUNTS:
        raise ValueError("complete construction packs required")
    summaries, inventories, texts = {}, {}, {}
    for name, cells in groups.items():
        rows = [r for c in cells for r in c["rows"]]
        if len({r["id"] for r in rows}) != len(rows) or len({r["text"] for r in rows}) != len(rows):
            raise ValueError("duplicate source or identity within one pack")
        families = set(DEV if name == "dev" else TRAIN if name == "broad" else TRAIN[:2])
        if {c["family"] for c in cells} != families: raise ValueError("construction-family partition changed")
        slots = DEV if name == "dev" else TRAIN
        split = "dev" if name == "dev" else "train"
        expected = {(f,l,i,o) for f in slots for l in LANGS for i in range(4 if name=="dev" else 8) for o in (0,1)}
        actual = {(c["slot_family"],c["lang"],c["replicate"],c["order"]) for c in cells}
        if actual != expected: raise ValueError("missing family, language, stem replicate or role order")
        roles, cues, values = Counter(), Counter(), set()
        for c in cells:
            lang = c["lang"]; iv = []
            slot, i, order = c["slot_family"], c["replicate"], c["order"]
            family = TRAIN[TRAIN.index(slot)%2] if name=="narrow" else slot
            if (c["family"]!=family or c["split"]!=split or c["id"]!=f"{VERSION}:{split}:{slot}:{lang}:{i}:{order}"
                    or [r["target_operation"] for r in c["rows"]]!=["DIGITS","DIGITS","QUANTITY","QUANTITY"]):
                raise ValueError("incorrect construction assignment or role crossing")
            for r in c["rows"]:
                source, op = r["text"], r["target_operation"]
                a, b = r["target_span"]; d = fold_digits(source[a:b]); values.add(int(d)); iv.append(d)
                if r["lang"]!=lang or [x["text"] for x in atoms(source) if x["kind"]=="number"]!=[source[a:b]]:
                    raise ValueError("expected one exact language-bound numerical anchor")
                role_positions = [(source.index(term), tag) for term,tag in zip(ROLES[lang], ("DIGITS","QUANTITY"))]
                if any(source.count(term) != 1 for term in ROLES[lang]) or min(x for x,_ in role_positions) < a < max(x for x,_ in role_positions):
                    raise ValueError("invalid role/digit shortcut geometry")
                first,last = sorted(role_positions)
                for key,guess in (("first",first[1]),("last",last[1]),("nearest",first[1] if a < first[0] else last[1])):
                    cues[c["family"],lang,key] += int(guess == op)
                roles[c["family"],lang,op] += 1
                if not any(p["operation"] == op and p["fact"] == r["target_fact"] and
                           [p["start"],p["end"]] == [a,b] for p in plans(source,lang)):
                    raise ValueError("construction target not executable on source")
            if iv[:2] != c["digits"] or iv[2:] != c["digits"]:
                raise ValueError("opposite roles must use identical digits")
            for i,j,rel in edges(c):
                a,b = c["rows"][i], c["rows"][j]
                if transform_record(a["target_fact"],rel) != b["target_fact"] or transform_operation(a["target_operation"],rel) != b["target_operation"]:
                    raise ValueError("incorrect numeric or role intervention")
        for fam in families:
            for lang in LANGS:
                n = roles[fam,lang,"DIGITS"]
                if n == 0 or roles[fam,lang,"QUANTITY"] != n or any(cues[fam,lang,k] != n for k in ("first","last","nearest")):
                    raise ValueError("class/order/nearest shortcut not exactly balanced within family and language")
        inventories[name], texts[name] = values, {r["text"] for r in rows}
        summaries[name] = {"cells": len(cells),"rows": len(rows),"families": sorted(families),"normalized_numbers": len(values),
            "declared_edges": 4*len(cells),"first_last_nearest_accuracy_per_family_language": .5,
            "numeral_only_accuracy_ceiling": .5}
    for a,b in zip(groups["narrow"], groups["broad"],strict=True):
        fields=("id","lang","digits","order","stem","replicate","relation","slot_family")
        if any(a[k]!=b[k] for k in fields) or any(any(x[k]!=y[k] for k in ("id","lang","format","target_fact","target_operation"))
                for x,y in zip(a["rows"],b["rows"],strict=True)):
            raise ValueError("narrow/broad examples or factual supervision unmatched")
    if (inventories["narrow"] != inventories["broad"] or inventories["dev"] & inventories["broad"] or
            (inventories["dev"] | inventories["broad"]) & set(excluded) or texts["dev"] & (texts["narrow"]|texts["broad"]) or set(TRAIN)&set(DEV)):
        raise ValueError("source, value or construction split leakage")
    return summaries


def verify(directory):
    m=json.loads((directory/"manifest.json").read_text())
    if m["version"] != VERSION or set(m["files"]) != set(COUNTS) or m["contains_confirmation"]:
        raise ValueError("declared construction development pack required")
    groups={}
    for n in COUNTS:
        file=directory/(n+".jsonl")
        if sha(file)!=m["files"][n]: raise ValueError("construction input hash changed")
        groups[n]=read(file)
    if audit(groups)!=m["summary"]: raise ValueError("construction audit differs on replay")
    return groups


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--prior-root",type=Path,default=EDITOR_DATA/"out")
    parser.add_argument("--out",type=Path,required=True);a=parser.parse_args()
    excluded, prior=exclusions(a.prior_root); groups=generate(excluded); summary=audit(groups,excluded)
    a.out.mkdir(parents=True,exist_ok=False)
    for n,v in groups.items(): write(a.out/(n+".jsonl"),v)
    m={"version": VERSION,"seed": 4,"contains_confirmation": False,"mechanical_not_human": True,"summary": summary,
        "prior_constructed_exclusion_files": prior,"excluded_prior_numeric_fingerprints": len(excluded),
        "files": {n:sha(a.out/(n+".jsonl")) for n in groups}}
    (a.out/"manifest.json").write_text(json.dumps(m,sort_keys=True,ensure_ascii=False,indent=2)+"\n")
    verify(a.out);print(json.dumps(summary,sort_keys=True))

if __name__=="__main__": main()
