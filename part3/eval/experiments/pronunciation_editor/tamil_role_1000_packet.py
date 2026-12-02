"""Verify the frozen authored set, quantify reuse, and export only masked model inputs."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from dataset_generation.data.pronunciation_editor.tamil_role_1000 import (
    TOPICS,
    skeleton,
)
from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.tamil_full_frontend import (
    fingerprint,
    sources,
)
from frontend.experiments.pronunciation_editor.tamil_reader_union import proposals
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_context_packet import masked
from .tamil_context_report import LEDGER

SOURCE = "f696c6c5a0e0bc5cf611375d69f6c8775368eec77922d23672ff0e83c248ebf7"
GOLD = "22b7c31261ce9c1b589720de6144ba7be947b6560bd7393e0289fed0bfb47f0b"
CSV = "390469273c57b21da7b8ef042b5973cd1b94adc439bc8d86f5389b835027b650"
HEADS = "f840622fe848d5a9d57cc4f01b3118aba9450036fe3c4633ee8710b57027bcf7"
MONEY_NATIVE_SCALE = {"crore":"கோடி","lakh":"லட்சம்"}


def run(camp):
    diag=camp/"diagnostics";data=diag/"tamil_role_1000_v1";old=diag/"tamil_context_pack_v1/ledger.jsonl"
    if sha(data/"sentences.jsonl")!=GOLD or sha(data/"sentences.csv")!=CSV or sha(old)!=LEDGER:
        raise ValueError("frozen authoring or earlier role ledger changed")
    raw=sources(data/"sources.jsonl",SOURCE);gold=read(data/"sentences.jsonl")
    assert raw==[{"id":r["id"],"text":r["text"]} for r in gold]
    old_rows=read(old);training={r["masked"] for r in old_rows if r["group"]=="train"}
    prev_w={r["masked"] for r in old_rows};previous={r["raw"] for r in old_rows}
    # Add the old practical money/calendar benchmark inputs; only the already
    # exposed, published raw packs enter this check. No sealed corpus material.
    extra={}
    for name in ("tamil_practical_repair_pack_v1","tamil_calendar_pack_v1","tamil_money_replies_v1"):
        path=diag/name/"sources.jsonl"
        if not path.is_file():
            raise ValueError(f"missing prior benchmark source {path}")
        records=read(path)
        if not all(fingerprint(r["text"])==r["id"] for r in records):
            raise ValueError("old raw input does not match its ID")
        extra[name]={"sha": sha(path),"n": len(records)};previous.update(r["text"] for r in records)
    windows=set();n=Counter();seen_pairs={};frames=Counter();langs=Counter();domains=Counter()
    for g in gold:
        text=g["text"];bounds={(p["a"],p["b"]) for p in proposals(text) if p["type"]=="integer"}
        expected={tuple(t["bounds"]) for t in g["targets"] if t["role"]!="MONEY"}
        if bounds!=expected or any(text[s:e]!=t["written"] for t in g["targets"] for s,e in [t["bounds"]]):
            raise ValueError("gold and independent source proposals disagree")
        ps=[masked(text,a,b) for a,b in sorted(bounds)]
        if any(s.count("[MASK]")!=1 or any(x.isdigit() for x in s) for s in ps):
            raise ValueError("unmasked site")
        windows.update(ps);n[g["section"]]+=len(ps);frames[g["frame"]]+=1
        domains[g["domain"]]+=1;langs[g["language_style"]]+=1
        if g["matched_pair"]:
            seen_pairs.setdefault(g["matched_pair"],[]).extend((t["role"],t["digits"]) for t in g["targets"])
    if len(seen_pairs)!=300 or any(len(v)!=2 or {x for x,_ in v}!={"ID","Q"} or len({y for _,y in v})!=1 for v in seen_pairs.values()):
        raise ValueError("incomplete matched pairs")
    samples={r["text"] for r in raw};forms={skeleton(s) for s in samples}
    overlap={"sentence": len(samples&previous),"sentence_without_digits": len(forms&{skeleton(s) for s in previous}),
                 "old_role_context": len(prev_w&windows),"old_training_context": len(training&windows)}
    if len(samples)!=1000 or len(forms)!=1000 or any(overlap.values()) or len(windows)!=963:
        raise ValueError(f"freshness audit failed: {overlap}")
    write(data/"windows.jsonl",sorted([{"id": fingerprint(w),"text": w} for w in windows],key=lambda r:r["id"]))
    train_words={w for r in old_rows if r["group"]=="train" for w in r["masked"].split()}
    train_texts={r["raw"].casefold() for r in old_rows if r["group"]=="train"}
    with TOPICS.open(encoding="utf8",newline="") as table:topics=list(csv.DictReader(table,delimiter="\t"))
    lexical={}
    for key in ("identifier","quantity","identifier_en","quantity_en"):
        terms={t[key].casefold() for t in topics}
        lexical[key]={"phrases": len(terms),"whole_phrases_in_task_train": sum(any(q in s for s in train_texts) for q in terms),
                          "cues_with_final_word_in_task_train": sum(q.split()[-1] in train_words for q in terms)}
    result={"n": 1000,"domains": dict(domains),"surface_styles": dict(langs),"frame_counts": dict(frames),"masked_full_sentences": len(forms),
                "rolesites": sum(n.values()),"eligible_by_section": dict(n),"distinct_windows": len(windows),"old_comparison_texts": len(previous),
                "old_ledger_sha": LEDGER,"additional_comparisons": extra,"overlap": overlap,"task_training_cue_overlap": lexical,"matched_pairs": len(seen_pairs),
                "zero_prefixed_pairs": sum(v[0][1].startswith("0") for v in seen_pairs.values()),"window_sha": sha(data/"windows.jsonl"),
                "gold_sha": GOLD,"source_sha": SOURCE,"csv_sha": CSV}
    write_json(data/"freeze.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--campaign",type=Path,required=True)
    r=run(p.parse_args().campaign);print(r["window_sha"],r["overlap"],r["rolesites"])
