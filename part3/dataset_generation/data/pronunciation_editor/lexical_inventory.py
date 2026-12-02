"""Audit public lexical alternatives without opening any test partition."""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import write
from shared.paths import EDITOR_DATA

POLICY = "dakshina_train_dev_inventory_v1"
FILES = tuple(f"{lang}/{lang}.translit.sampled.{split}.tsv"
              for lang in ("hi", "ta") for split in ("train", "dev"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(path):
    words, romans = defaultdict(Counter), defaultdict(set)
    raw_words, raw_pairs, normalized_pairs = set(), set(), set()
    sources = defaultdict(list)
    counts = Counter()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            counts["blank_lines"] += 1
            continue
        fields = line.split("\t")
        if len(fields) != 3 or not fields[0] or not fields[1] or not fields[2].isdecimal() or int(fields[2]) <= 0:
            raise ValueError(f"invalid native/roman/positive-attestation row at {path.name}:{line_number}")
        native, roman, weight = fields[0], fields[1], int(fields[2])
        n = unicodedata.normalize("NFC", native)
        r = unicodedata.normalize("NFC", roman).casefold()
        raw_words.add(native); raw_pairs.add((native, roman)); normalized_pairs.add((n, r))
        words[n][r] += weight; romans[r].add(n); sources[n].append(line_number)
        counts["rows"] += 1; counts["attestations"] += weight
        counts["native_normalized_rows"] += n != native
        counts["roman_normalized_rows"] += r != roman
        counts["non_ascii_letter_roman_rows"] += not (r.isascii() and r.isalpha())
        counts["native_whitespace_rows"] += any(c.isspace() for c in n)
        counts["roman_whitespace_rows"] += any(c.isspace() for c in r)
    if not counts["rows"]:
        raise ValueError("nonempty source lexicon required")
    stats = dict(counts, raw_native_types=len(raw_words), native_types=len(words),
        raw_unique_pairs=len(raw_pairs), normalized_unique_pairs=len(normalized_pairs),
        duplicate_raw_rows=counts["rows"]-len(raw_pairs),
        normalization_pair_merges=len(raw_pairs)-len(normalized_pairs),
        roman_types=len(romans), native_types_with_multiple_romans=sum(len(v)>1 for v in words.values()),
        ambiguous_roman_types=sum(len(v)>1 for v in romans.values()),
        maximum_native_choices_per_roman=max(map(len, romans.values())))
    return words, romans, sources, stats


def audit(data, out):
    if out.exists():
        raise ValueError("new immutable lexical inventory output required")
    stage = json.loads((data/"staging.json").read_text())
    if (set(stage["files"]) != set(FILES) or not stage["all_checks_pass"]
            or stage["version"] != "dakshina_dataset_v1.0" or stage["test_partition_read"]
            or stage["corpus_holdout_read"]
            or stage["source"] != "https://github.com/google-research-datasets/dakshina"):
        raise ValueError("exact public train/dev source allowlist required")
    variants, ambiguities, stats, tables = [], [], {}, {}
    for relative in FILES:
        path = data/"raw"/relative
        if digest(path) != stage["files"][relative]["sha256"]:
            raise ValueError("staged public source checksum changed")
        lang = relative.split("/")[0]; split = "train" if ".train." in relative else "dev"
        words, romans, sources, summary = parse(path)
        tables[lang, split] = (words, romans); stats[lang+"_"+split] = summary
        for native, readings in sorted(words.items()):
            variants.append({"lang": lang, "split": split, "native": native, "source_file": relative,
                "source_lines": sources[native], "romanizations": [{"text": r, "attestations": c} for r,c in sorted(readings.items())]})
        for roman, natives in sorted(romans.items()):
            if len(natives)>1:
                ambiguities.append({"lang": lang, "split": split, "roman": roman, "native_choices": sorted(natives),
                                        "context_required": True})
    overlap = {}
    for lang in ("hi", "ta"):
        train, train_roman = tables[lang, "train"]; dev, dev_roman = tables[lang, "dev"]
        common = sorted(set(train)&set(dev)); shared_roman = set(train_roman)&set(dev_roman)
        overlap[lang] = {"native_types": len(common), "native_words": common,
            "roman_types": len(shared_roman),
            "shared_roman_with_different_native_choices": sum(train_roman[r] != dev_roman[r] for r in shared_roman)}
    write(out/"variants.jsonl", variants); write(out/"ambiguous_romans.jsonl", ambiguities)
    result = {"policy": POLICY, "source_manifest_sha256": digest(data/"staging.json"),
        "source_sha256": digest(Path(__file__)), "files": {p: digest(out/p) for p in ("variants.jsonl", "ambiguous_romans.jsonl")},
        "statistics": stats, "train_dev_overlap": overlap, "source_files": stage["files"],
        "normalization": "native_NFC_roman_NFC_casefold_no_filtering", "discarded_source_rows": 0,
        "test_partition_read": False, "original_corpus_holdout_read": False, "fitting": False,
        "scope": "written_transliteration_inventory_not_pronunciation_morphology_or_quality_evaluation"}
    (out/"report.json").write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=EDITOR_DATA/"out/dakshina_inventory_v1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.data, args.out)
    print(json.dumps({k: result[k] for k in ("statistics", "train_dev_overlap")}, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
