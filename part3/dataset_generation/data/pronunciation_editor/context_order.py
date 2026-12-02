"""Balance asserted-role order using paired views of exposed v2 development data."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from shared.paths import EDITOR_DATA

from .build import _row
from .context_scope import CLAUSES, ROLES
from .context_scope import VERSION as PARENT_VERSION

VERSION = "context_order_v1"
VIEWS = ("as_written", "reordered")
# Programmatic semantic-preserving clause rewrites, not human fluency judgments.
# Each corresponds to the parent template at the same index and reverses which
# role phrase occurs first. Neither v2 confirmation nor fresh v3 is read.
REORDERED = {
    "en": {
        "train": (
            "The value {x} is not the {other}; it is the {role}.",
            "The {role} is {x}; the {other} is unknown.",
            "Leave the {other} blank; use {x} for the {role}.",
            "The {other} is unrelated to this; this is the {role} {x}.",
            "Ignore the {other} field. For the {role}, enter {x}.",
            "The {role} field contains {x}, but the {other} field is empty.",
        ),
        "validation": (
            "{x} belongs to the {role}; the {other} entry was removed.",
            "{x} actually gives the {role}, although the form asks for the {other}.",
        ),
    },
    "hi": {
        "train": (
            "इसका मान {x} है और यह {role} है, {other} नहीं।",
            "{role} है {x}; {other} अज्ञात है।",
            "{other} का खाना खाली रखें; {role} के लिए {x} दर्ज करें।",
            "इसका {other} से कोई संबंध नहीं है; {role} {x} है।",
            "{role} में {x} भरें; {other} को अनदेखा करें।",
            "{other} का खाना खाली है, जबकि {role} के खाने में {x} है।",
        ),
        "validation": (
            "{x} वास्तव में {role} है; {other} की जानकारी हटा दी गई।",
            "{x} से {role} मिलता है, हालाँकि फ़ॉर्म में {other} पूछा गया था।",
        ),
    },
    "ta": {
        "train": (
            "{role} என்பது {x}; இது {other} அல்ல.",
            "{role} என்பது {x}; {other} தெரியவில்லை.",
            "{other} என்ற இடத்தை காலியாக விடவும்; {role} என்ற இடத்தில் {x} எழுதவும்.",
            "இதற்கும் {other} என்பதற்கும் தொடர்பு இல்லை; {role} என்பது {x}.",
            "{role} என்ற இடத்தில் {x} நிரப்பவும்; {other} என்பதை புறக்கணிக்கவும்.",
            "{other} என்ற புலம் காலியாக உள்ளது, ஆனால் {role} என்ற புலத்தில் {x} உள்ளது.",
        ),
        "validation": (
            "{x} என்பது {role}; {other} பற்றிய தகவல் நீக்கப்பட்டது.",
            "{x} என்பது உண்மையில் {role}, படிவம் {other} கேட்டாலும்.",
        ),
    },
}


def pair_views(parent):
    """Rebuild exact source pointers; preserve each parent's mutation relation."""
    result = []
    parent_digest = hashlib.sha256(json.dumps(parent, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    for view in VIEWS:
        family = parent["id"]+":"+VERSION+":"+view
        rows = []
        for side in ("original", "mutation"):
            old = parent[side]
            lang, split = old["lang"], old["split"]
            if (split not in ("train", "validation") or old["provenance"]["spec"] != PARENT_VERSION
                    or old["target_operation"] not in ("DIGITS", "QUANTITY")):
                raise ValueError("only exposed v2 training/validation role targets are accepted")
            if old["family_id"] != parent["id"] or old["id"] != parent["id"]+":"+side:
                raise ValueError("parent pair identity mismatch")
            prefix, suffix = old["context_template"].rsplit(":", 1)
            index = int(suffix)
            if prefix != lang+":"+split or not 0 <= index < len(CLAUSES[lang][split]):
                raise ValueError("parent clause identity mismatch")
            roles = ROLES[lang] if old["target_operation"] == "DIGITS" else ROLES[lang][::-1]
            start, end = old["target_span"]
            literal = old["text"][start:end]
            original = CLAUSES[lang][split][index].format(role=roles[0], other=roles[1], x="{x}")
            if original.replace("{x}", literal) != old["text"]:
                raise ValueError("parent text contradicts the frozen clause construction")
            template = original if view == "as_written" else REORDERED[lang][split][index].format(
                role=roles[0], other=roles[1], x="{x}")
            if view == "reordered" and ((template.index(roles[0]) < template.index(roles[1])) ==
                                        (original.index(roles[0]) < original.index(roles[1]))):
                raise ValueError("reordered view must reverse asserted-role position")
            row = _row(family, side, split, lang, old["kind"], old["stem_id"], literal,
                       dict(old["target_fact"]), old["target_operation"], template, old["format"])
            row.update(parent_id=old["id"], parent_family_id=parent["id"], context_order=view,
                       base_context_template=old["context_template"],
                       context_template=old["context_template"]+":"+view)
            row["provenance"].update(spec=VERSION, parent_spec=PARENT_VERSION)
            if view == "as_written" and (row["text"], row["target_span"]) != (old["text"], old["target_span"]):
                raise ValueError("as-written source must remain exactly identical")
            rows.append(row)
        result.append({"id": family, "cluster_id": parent["id"], "parent_pair_sha256": parent_digest,
                           "original": rows[0], "mutation": rows[1], "relation": dict(parent["relation"])})
    return result


def grouped(pairs):
    """Require whole two-view parents, so caps and intervals cannot split them."""
    groups = defaultdict(list)
    ids = set()
    for pair in pairs:
        cluster = pair.get("cluster_id")
        if not cluster or pair["id"] in ids:
            raise ValueError("unique complete parent clusters required")
        ids.add(pair["id"])
        if any(r.get("parent_family_id") != cluster or r["family_id"] != pair["id"]
               or r["provenance"]["spec"] != VERSION for r in (pair["original"], pair["mutation"])):
            raise ValueError("row-to-parent binding mismatch")
        if pair["original"]["context_order"] != pair["mutation"]["context_order"]:
            raise ValueError("pair order views must align")
        groups[cluster].append(pair)
    for views in groups.values():
        if len(views) != 2 or {p["original"]["context_order"] for p in views} != set(VIEWS):
            raise ValueError("each parent needs both order views exactly once")
        a, b = views
        if a["relation"] != b["relation"] or a["parent_pair_sha256"] != b["parent_pair_sha256"]:
            raise ValueError("order views must preserve the parent relation and identity")
        for side in ("original", "mutation"):
            x, y = a[side], b[side]
            keys = ("parent_id", "parent_family_id", "stem_id", "split", "lang", "kind", "format",
                    "target_fact", "target_operation", "base_context_template")
            if any(x[k] != y[k] for k in keys):
                raise ValueError("order views changed parent content or targets")
            if x["text"][slice(*x["target_span"])] != y["text"][slice(*y["target_span"])]:
                raise ValueError("order views changed the literal number")
    if not groups:
        raise ValueError("nonempty parent clusters required")
    return dict(groups)


def build(out, source_data_dir):
    out, source = Path(out), Path(source_data_dir)
    if out.exists():
        raise ValueError("new immutable order-balanced dataset required")
    parent_manifest = json.loads((source/"manifest.json").read_text())
    if parent_manifest["version"] != PARENT_VERSION:
        raise ValueError("frozen context_scope_v2 parent required")
    manifest = {"version": VERSION, "parent_version": PARENT_VERSION, "seed": 4, "files": {},
                    "label_origin": "mechanical_not_human_or_model_gold", "confirmation_read": False,
                    "scope": "role_order_balanced_development_views_not_fresh_confirmation",
                    "cluster_key": "cluster_id", "views": list(VIEWS), "parent_files": {}}
    stems = []
    prepared = {}
    for split, count in (("train", 1440), ("validation", 360)):
        path = source/(split+".pairs.jsonl")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != parent_manifest["files"][split]["sha256"]:
            raise ValueError("changed parent development data")
        parents = read(path)
        if len(parents) != count or any(p["original"]["split"] != split for p in parents):
            raise ValueError("complete parent development split required")
        pairs = [view for parent in parents for view in pair_views(parent)]
        if len(grouped(pairs)) != count:
            raise ValueError("lost parent families")
        stems.append({p["original"]["stem_id"] for p in pairs})
        prepared[split] = pairs
        manifest["parent_files"][split] = digest
    if stems[0] & stems[1]:
        raise ValueError("parent numerical stems overlap between splits")
    for split, pairs in prepared.items():
        path = out/(split+".pairs.jsonl")
        write(path, pairs)
        manifest["files"][split] = {"pairs": len(pairs), "rows": 2*len(pairs), "parents": len(pairs)//2,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "sealed": False,
            "base_templates": 3*len(REORDERED["en"][split]), "order_blocks": 6*len(REORDERED["en"][split])}
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+"\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=EDITOR_DATA/"out"/VERSION)
    a = p.parse_args()
    print(json.dumps(build(a.out, a.source_data_dir), indent=2))


if __name__ == "__main__":
    main()
