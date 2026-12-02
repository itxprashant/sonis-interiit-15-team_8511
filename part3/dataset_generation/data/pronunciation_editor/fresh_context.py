"""A closed, separately constructed confirmation for the later context readout."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import transform_operation, transform_record
from shared.paths import EDITOR_DATA
from shared.rng import rng_for

from .build import LANGS, _row
from .context_scope import KINDS, ROLES, excluded_stems, pair, word_bag
from .context_scope import VERSION as SOURCE_VERSION

VERSION = "context_confirmation_v3"
CLAUSES = {
    "en": (
        "Read {x} as the {role}; treating it as the {other} would be wrong.",
        "The {role}, whose value is {x}, was supplied without the {other}.",
        "We have the {role} and lack the {other}; the available value is {x}.",
        "For {x}, the label {other} was corrected to {role}.",
    ),
    "hi": (
        "{x} को {role} की तरह पढ़ें; इसे {other} मानना गलत होगा।",
        "{role} का मान {x} दिया गया है, पर {other} उपलब्ध नहीं है।",
        "{role} उपलब्ध है और {other} अनुपलब्ध है; दिया गया मान {x} है।",
        "{x} के लिए {other} का लेबल बदलकर {role} किया गया।",
    ),
    "ta": (
        "{x} என்பதை {role} என படிக்கவும்; {other} என கருதுவது தவறு.",
        "{role} என்பதன் மதிப்பு {x} கொடுக்கப்பட்டுள்ளது, ஆனால் {other} கிடைக்கவில்லை.",
        "{role} கிடைக்கிறது; {other} கிடைக்கவில்லை; கிடைக்கும் மதிப்பு {x}.",
        "{x} என்பதன் பெயர் {other} என்பதிலிருந்து {role} என திருத்தப்பட்டது.",
    ),
}


def fresh_pair(stem, lang, kind, index):
    # Reuse only the independent mechanical mutation/record construction, while
    # balancing role direction over the NEW four-template inventory.
    old = pair(stem, lang, kind, "confirmation", (index//4)*3)
    family = f"{VERSION}:confirmation:{lang}:{kind}:{stem}"
    result = {"id": family, "relation": old["relation"]}
    for side in ("original", "mutation"):
        previous = old[side]
        surface = previous["text"][slice(*previous["target_span"])]
        roles = ROLES[lang] if previous["target_operation"] == "DIGITS" else ROLES[lang][::-1]
        template = CLAUSES[lang][index % 4].format(role=roles[0], other=roles[1], x="{x}")
        row = _row(family, side, "confirmation", lang, kind, stem, surface,
                   previous["target_fact"], previous["target_operation"], template, "ascii_leading_zero")
        row["provenance"]["spec"] = VERSION
        row["context_template"] = f"{lang}:{VERSION}:{index % 4}"
        result[side] = row
    if kind == "context" and word_bag(result["original"]["text"]) != word_bag(result["mutation"]["text"]):
        raise ValueError("fresh role intervention changed its word multiset")
    return result


def build(out, source_data_dir, exclude_data_dir):
    out, source = Path(out), Path(source_data_dir)
    if out.exists():
        raise ValueError("new immutable fresh-confirmation version required")
    previous = json.loads((source/"manifest.json").read_text())
    if previous["version"] != SOURCE_VERSION:
        raise ValueError("unchanged v2 training/validation parent required")
    excluded, v1_hashes = excluded_stems(exclude_data_dir)
    v2_hashes = {}
    for split in ("train", "validation", "confirmation"):
        path = source/(split+".pairs.jsonl")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != previous["files"][split]["sha256"]:
            raise ValueError("parent data changed")
        excluded.update(int(p["original"]["stem_id"]) for p in read(path))
        v2_hashes[split] = digest
    stems = [n for n in range(101, 9999) if n not in excluded]
    rng_for(VERSION, "global_stem_partition").shuffle(stems)
    if len(stems) < 360:
        raise ValueError("insufficient globally new stems")
    pairs, offset = [], 0
    for lang in LANGS:
        for kind in KINDS:
            for index in range(24):
                pairs.append(fresh_pair(stems[offset], lang, kind, index)); offset += 1
    # Construction checks consult no model. Evaluation still requires a
    # separate complete frozen-model contract.
    for p in pairs:
        a, b = p["original"], p["mutation"]
        if (transform_record(a["target_fact"], p["relation"]) != b["target_fact"]
                or transform_operation(a["target_operation"], p["relation"]) != b["target_operation"]):
            raise ValueError("fresh mutation contradicts its absolute targets")
    write(out/"confirmation.pairs.jsonl", pairs)
    manifest = {"version": VERSION, "seed": 4, "source_version": SOURCE_VERSION,
        "excluded_stems": len(excluded), "excluded_v1_files": v1_hashes, "excluded_v2_files": v2_hashes,
        "label_origin": "mechanical_not_human_or_model_gold", "model_predictions_consulted": False,
        "files": {"confirmation": {"pairs": 360, "rows": 720, "templates": 12, "sealed": True,
            "sha256": hashlib.sha256((out/"confirmation.pairs.jsonl").read_bytes()).hexdigest()}}}
    for split in ("train", "validation"):
        shutil.copyfile(source/(split+".pairs.jsonl"), out/(split+".pairs.jsonl"))
        manifest["files"][split] = dict(previous["files"][split])
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+"\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=EDITOR_DATA/"out"/VERSION)
    p.add_argument("--source-data-dir", type=Path, required=True)
    p.add_argument("--exclude-data-dir", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.out, a.source_data_dir, a.exclude_data_dir), indent=2))


if __name__ == "__main__":
    main()
