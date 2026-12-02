"""Publish the measured 1,000-sentence comparison and a portable dataset/results bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.retrieval_research.llm import sha

from .tamil_role_1000_report import ARMS

NAMES={"practical":"Practical frontend","char_agree":"Guarded character editor","mask":"MuRIL mask editor","mask_agree":"MuRIL mask + agreement"}
TITLES={"single_id":"Identifier","single_q":"Quantity","dual":"Both roles in one sentence","keep":"Leave original text alone",
        "year":"Calendar year","money":"Exact INR amount","explicit":"All explicit role sentences","all":"All 1,000 requirements"}


def run(root):
    diag=root/"outputs/retrieval_research/diagnostics";data=diag/"tamil_role_1000_v1";dest=diag/"tamil_role_1000_results_v1"
    r=json.loads((dest/"report.json").read_text());c=r["counts"];pr=r["paired"]
    source=json.loads((diag/"tamil_role_1000_source_v1/report.json").read_text())
    if any(sha(dest/f)!=v for f,v in r["files"].items()):raise ValueError("frozen results changed")
    rows=read(dest/"sentences_scored.jsonl")
    if len(rows)!=1000:raise ValueError("incomplete predictions")
    from .tamil_role_1000_money_history import run as money_history
    history=money_history(root)
    src=source["counts"]["explicit"];sn=source["counts"]["keep"]
    for a in ARMS[1:]:
        assert src[a]["correct"]==c["explicit"][a]["source:right"]
        assert sn[a]["unsupported"]==c["keep"][a]["unsupported_source_choice"]
    l=["# A fresh 1,000-sentence Tamil comparison","",
       f'The frozen contextual MuRIL editor passed **{c["all"]["mask"]["pass"]}/1,000** sentence requirements; the practical frontend passed **{c["all"]["practical"]["pass"]}** and the previous guarded character editor **{c["all"]["char_agree"]["pass"]}**. The result combines factual reading and restraint. Read those separately below.',
       "","| What a sentence had to do | Sentences | Practical | Guarded character | MuRIL mask | MuRIL mask + agreement |",
       "|---|---:|---:|---:|---:|---:|"]
    for k in ("single_id","single_q","dual","explicit","keep","year","money","all"):
        l.append("| "+TITLES[k]+" | "+str(c[k]["practical"]["n"])+" | "+" | ".join(str(c[k][a].get("pass",0)) for a in ARMS)+" |")
    l+=["","“All explicit” is a subtotal of the first three rows. For dual-role sentences both readings must be verified **in their correct source positions**. For KEEP, exact equality with the original practical text is the requirement; it does not imply the original was a gold pronunciation. For money and years, the factual reading is independently checked in the final text.",
        "",f'The largest gain over the earlier character model is on quantities ({c["single_q"]["char_agree"]["pass"]} → {c["single_q"]["mask"]["pass"]}/300). Both roles in one sentence also improve ({c["dual"]["char_agree"]["pass"]} → {c["dual"]["mask"]["pass"]}/100), while standalone identifiers regress ({c["single_id"]["char_agree"]["pass"]} → {c["single_id"]["mask"]["pass"]}/300). The mask editor changed {c["keep"]["mask"]["changed_vs_practical"]} ambiguous replies that should have stayed unchanged; the extra agreement check reduces that to {c["keep"]["mask_agree"]["changed_vs_practical"]}. This supports further testing of an explicit keep decision; the practical default was not switched.',
        "","## Paired differences","",
        "The same 1,000 sentences, the same raw frontend and the original model weights were used for every arm. Wins/losses are individual sentences; intervals resample the 25 domains (5,000 draws), with the carrier frames still shared. They describe sensitivity to this domain mix, not accuracy in Tamil at large.",
        "","| Contrast | Scope | Fixed | Regressed | Difference, percentage points | 95% domain interval |","|---|---|---:|---:|---:|---:|"]
    for a,b in (("mask","practical"),("mask","char_agree"),("mask_agree","mask")):
        for scope in ("all","explicit","keep"):
            v=pr[a+"-vs-"+b][scope];lo,hi=v["domain_paired_bootstrap_95_pp"]
            l.append(f'| {NAMES[a]} vs {NAMES[b]} | {scope} | {v["fixed"]} | {v["regressed"]} | {v["percentage_point_difference"]:+.1f} | {lo:+.1f} to {hi:+.1f} |')
    ds=pr["mask-vs-char_agree"]["all"]["by_domain"]
    ds_win=sum(v[0]>0 for v in ds.values());ds_loss=sum(v[0]<0 for v in ds.values())
    l+=["",f'Across the 25 domains (40 sentences each), the mask editor passed more requirements than the guarded character editor in **{ds_win}**, tied in **{25-ds_win-ds_loss}**, and passed fewer in **{ds_loss}**.']
    l+=["","## The same written digits in different contexts","",
        "The 600 single-role sentences form 300 ID/count pairs with matched digits and carrier frames. Half of the pairs begin with a zero. In this bank the padded strings are five digits, the unpadded strings are four, and each frame uses one padding convention. Treat the zero columns as descriptive, not as an isolated causal effect of adding a zero. The last column requires the same written form to be handled correctly **both times**.",
        "","| System | ID starts 0 /150 | ID nonzero /150 | Count starts 0 /150 | Count nonzero /150 | Both /300 |","|---|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        ks=("single_id:leading_zero","single_id:no_leading_zero","single_q:leading_zero","single_q:no_leading_zero")
        l.append("| "+NAMES[a]+" | "+" | ".join(str(c[k][a].get("pass",0)) for k in ks)+f' | {r["both_pass_on_same_digits_out_of_300"][a]} |')
    l+=["","## Supplement: what the practical money repair changed","",
        "The current practical frontend already includes the decimal-precision repair. Separately, all 50 fresh INR sentences were replayed through the earlier renderer on the **same actual GPU-predicted tags**. Replaying the current renderer first had to reproduce all 50 practical outputs byte-for-byte. This historical comparison covers handling of money only; it is not a fifth system score on the 1,000 sentences.",
        "","| Monetary cases | N | Earlier correct | Earlier proved wrong value | Earlier error or unverified | Current correct |",
        "|---|---:|---:|---:|---:|---:|"]
    for scope,label in (("precision","Three fractional places"),("regular","Ordinary decimals"),("all","All amounts")):
        v=history["counts"][scope]
        l.append(f'| {label} | {v["n"]} | {v.get("before:proved",0)} | {v.get("before:wrong_value",0)} | {v.get("before:error",0)+v.get("before:unverified",0)} | {v.get("after:proved",0)} |')
    l+=["","## When the model should leave the original reading alone","",
        "An unsupported source decision can be blocked by the complete-span guard or agree with the incumbent, so it need not change the actual output.",
        "","| System | Explicit source sites: correct / wrong / abstained (800) | Unsupported choices /200 | Actual KEEP texts changed /200 |",
        "|---|---:|---:|---:|"]
    for a in ARMS[1:]:
        s=src[a]
        l.append(f'| {NAMES[a]} | {s["correct"]} / {s["opposite"]} / {s["abstained"]} | {sn[a]["unsupported"]} | {c["keep"][a]["changed_vs_practical"]} |')
    l+=["","| KEEP family (50 each) | Guarded character: texts changed | MuRIL mask: texts changed | Mask + agreement: texts changed |",
        "|---|---:|---:|---:|"]
    for f in ("neutral","negated","conflict","unbound"):
        l.append("| "+f+" | "+" | ".join(str(c["keep:"+f][a]["changed_vs_practical"]) for a in ARMS[1:])+" |")
    l+=["","## Language mix and verification coverage","",
        "| System | Tamil-only /700 | Tamil-English /300 | Explicit failures with a proved opposite role | Explicit failures with an unverified site |","|---|---:|---:|---:|---:|"]
    for a in ARMS:
        z=c["explicit"][a]
        l.append(f'| {NAMES[a]} | {c["style:ta"][a]["pass"]} | {c["style:ta-en"][a]["pass"]} | {z.get("opposite_in_failed_sentence",0)} | {z.get("unverified_in_failed_sentence",0)} |')
    l+=["","Unverified includes alignment failures and forms outside the verifier's vocabulary. Such rows are **not removed**. A dual-role sentence can occur in both failure columns. Factual proofs accept multiple Tamil and English readings, including equivalent representations of the value. The CSV contains each verifier verdict and its exact portion of the output.",
        "","If every explicit-role sentence whose *only* defect is an unverified or unaligned form were actually correct, these are the possible ranges under that assumption (out of 700): "+
        "; ".join(f'{NAMES[a]} {c["explicit"][a]["pass"]}–{c["explicit"][a]["pass"]+c["explicit"][a].get("unverified_only_sentence",0)}' for a in ARMS)+".",
        "","## Examples from the compared full texts",""]
    contrasts=(("A correction","single_q",lambda a:a["mask"]["pass"] and not a["practical"]["pass"]),
               ("An identifier regression","single_id",lambda a:a["practical"]["pass"] and not a["mask"]["pass"]),
               ("An unnecessary intervention","keep",lambda a:not a["mask"]["pass"] and a["char_agree"]["pass"]))
    for title,section,want in contrasts:
        example=next((x for x in rows if x["section"]==section and want(x["arms"])),None)
        if example is None:continue
        l+=["**"+title+"** (first matching row in the frozen shuffled order):","","- Written: "+example["text"],
            "- Practical: "+example["arms"]["practical"]["plain"],"- MuRIL editor: "+example["arms"]["mask"]["plain"],""]
    d=r["freeze"];e=r["encoder_receipt"]
    l+=["## What was tested","",
        f'The dataset is constructed from 25 authored service domains and {len(d["frame_counts"])} shared frames; all 1,000 complete wordings remain distinct after replacing their digits. There is no exact raw or digit-masked sentence overlap with {d["old_comparison_texts"]:,} distinct earlier comparison sources, or local-window overlap with the old role corpus. None of the 100 complete domain cue phrases occurs in the task-training text, but 19 of the 25 Tamil identifier cues end in a familiar word. This is not a vocabulary holdout from MuRIL pretraining. Intervals and conclusions apply to this authored mix. The 700 native-script and 300 code-mixed replies are not recordings; no listener or general natural-corpus holdout was used.',
        "",f'the cluster allocation **{r["gpu_job"]}** ran the actual MuRIL V2 + CRF tagger, IndicXlit, public MuRIL spelling model and current practical readers on the 1,000 blinded raw texts. Each editor was applied to the resulting complete traced output. The experimental context head received 963 distinct masked windows for 1,050 eligible sites. Local inference with the identical public weights matched all {e["old_contexts"]} archived cluster posterior and agreement decisions before scoring this set. There were no training updates or new thresholds.',
        "","[Frozen protocol](../../eval/experiments/pronunciation_editor/TAMIL_SENTENCE_1000.md) · [CSV dataset](../../outputs/retrieval_research/diagnostics/tamil_role_1000_v1/sentences.csv) · [Every output and verdict](../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/comparison.csv) · [Full report](../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/report.json) · [Portable ZIP](../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/tamil_role_1000.zip).",""]
    doc=root/"docs/research/editor/tamil_1000_sentence_comparison.md";doc.write_text("\n".join(l),encoding="utf8")
    files={"RESULTS.md":doc,"sentences.csv":data/"sentences.csv","sentences.jsonl":data/"sentences.jsonl",
           "raw_inputs.jsonl":data/"sources.jsonl","dataset_manifest.json":data/"freeze.json","comparison.csv":dest/"comparison.csv",
           "sentences_scored.jsonl":dest/"sentences_scored.jsonl","summary.json":dest/"report.json",
           "frozen_protocol.md":root/"eval/experiments/pronunciation_editor/TAMIL_SENTENCE_1000.md",
           "verifier_controls.json":data/"verifier_controls.json","previous_96_replay.json":data/"old_policy_replay.json",
           "money_history.json":dest/"money_history.json","money_history.jsonl":dest/"money_history.jsonl"}
    with ZipFile(dest/"tamil_role_1000.zip","w") as z:
        z.writestr(ZipInfo("README.txt",(2026,11,19,0,0,0)),(
            "Tamil numeric-role test — 1,000 authored sentences, 25 domains, seed 4.\n"
            "Read RESULTS.md for scores, limitations and the four systems.\n\n"
            "For blind inference, use only raw_inputs.jsonl: one UTF-8 JSON object per line, with id and text.\n"
            "For labels, open sentences.csv or sentences.jsonl. Source bounds are zero-based Python Unicode\n"
            "character offsets with an exclusive right end. Keep digit strings as text to retain leading zeros.\n"
            "ID means read every digit as an identifier; Q means a quantity; YEAR and MONEY preserve the fact;\n"
            "KEEP requests no change to the existing full frontend text because the source does not resolve its role.\n"
            "comparison.csv holds all four complete outputs, pass flags and target-level checks.\n"
            "A missing proof is counted as a non-pass; it is not necessarily an incorrect pronunciation.\n"
            "The current Tamil practical frontend already includes the decimal repair; money_history.jsonl\n"
            "separately replays the pre-repair reader on the 50 amount rows with the same predicted tags.\n"
            "No systems were trained on this test and there are no audio or listening scores.\n"
        ).encode(),compress_type=ZIP_DEFLATED)
        for name,p in files.items():
            blob=p.read_bytes()
            if name=="RESULTS.md":
                for f,t in (("../../eval/experiments/pronunciation_editor/TAMIL_SENTENCE_1000.md","frozen_protocol.md"),
                            ("../../outputs/retrieval_research/diagnostics/tamil_role_1000_v1/sentences.csv","sentences.csv"),
                            ("../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/comparison.csv","comparison.csv"),
                            ("../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/report.json","summary.json")):
                    blob=blob.replace(f.encode(),t.encode())
                blob=blob.replace(" · [Portable ZIP](../../outputs/retrieval_research/diagnostics/tamil_role_1000_results_v1/tamil_role_1000.zip)".encode(),b"")
            z.writestr(ZipInfo(name,(2026,11,19,0,0,0)),blob,compress_type=ZIP_DEFLATED,compresslevel=6)
    return doc


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    print(run(p.parse_args().root.resolve()))
