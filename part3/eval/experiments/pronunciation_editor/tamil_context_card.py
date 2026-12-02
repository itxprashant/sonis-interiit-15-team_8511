"""Build the comparison table and case-cluster contrast for the frozen Tamil probes."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_context_cases import run as link_cases
from .tamil_context_report import ARMS, FRESH

NAMES={"incumbent":"Practical frontend","money":"Money-only control","char_original":"Character model","char_agree":"Character + evidence agreement",
       "head_only":"Noun-head lookup","embedding_posterior":"Input embeddings","embedding_agreement":"Input embeddings + agreement",
       "mask_posterior":"Contextual mask state","mask_agreement":"Contextual mask + agreement",
       "pooled_posterior":"Contextual word mean","pooled_agreement":"Contextual mean + agreement"}


def run(root):
    camp=root/"outputs/retrieval_research";d=camp/"diagnostics/tamil_context_actual_v1";pack=camp/"diagnostics/tamil_context_pack_v1"
    report=json.loads((d/"report.json").read_text());assert sha(pack/"fresh.jsonl")==FRESH
    for f,h in report["files"].items():
        if sha(d/f)!=h:raise ValueError("changed fitted result")
    case=link_cases(root);r=report["actual_counts"];sc=report["source_counts"]
    fresh={x["id"]:x for x in read(pack/"fresh.jsonl")};full=[x for x in read(d/"whole_replies.jsonl") if x["cohort"]=="fresh"]
    if len(fresh)!=len(full) or len(full)!=96:raise ValueError("incomplete fresh comparison")
    arms=("incumbent",)+ARMS;paired={};heads={}
    for arm in arms:
        fixed=regressed=0;cells=defaultdict(int);hs=defaultdict(lambda:[0,0]); by_value=defaultdict(list);zs=Counter()
        for row in full:
            t=fresh[row["id"]];a=row["arms"][arm]["all_integers"];b=row["arms"]["char_agree"]["all_integers"]
            fixed+=a and not b;regressed+=b and not a;cells[t["pair"]]+=int(a)-int(b)
            hs[t["head"]][0]+=int(a);hs[t["head"]][1]+=1
            by_value[t["pair"],t["frame"],t["digits"]].append(a)
            zs[t["role"]+(":zero" if t["digits"].startswith("0") else ":no_zero")]+=int(a)
        if len(by_value)!=48 or any(len(v)!=2 for v in by_value.values()):raise ValueError("incomplete matched values")
        paired[arm]={"fixed": int(fixed),"regressed": int(regressed),"by_cue_pair": dict(cells),
                         "both_on_same_digits": sum(all(v) for v in by_value.values()),"by_leading_zero": dict(zs)}
        heads[arm]=dict(hs)
    rows=[]
    for a in arms:
        f=r["fresh"][a];dv=r["development"][a]
        rows.append(f'| {NAMES[a]} | {f.get("ID:proved",0)} | {f.get("Q:proved",0)} | {f.get("all_integer_targets",0)} | {f["four_of_four_contexts"]} | {dv.get("all_integer_targets",0)} | {r["development:new_head"][a].get("all_integer_targets",0)} | {r["natural"][a]["changed_vs_money"]} |')
    pair_table=[]
    for arm in arms:
        contrast=paired[arm];zz=contrast["by_leading_zero"]
        pair_table.append(f'| {NAMES[arm]} | {zz.get("ID:zero",0)} | {zz.get("ID:no_zero",0)} | {zz.get("Q:zero",0)} | {zz.get("Q:no_zero",0)} | {contrast["both_on_same_digits"]} |')
    source_table=[]
    for a in ARMS:
        f=sc["fresh:distinct_contexts"][a];stress=sc["stress:unlicensed"][a];neutral=sc["neutral_control:unlicensed"][a]
        source_table.append(f'| {NAMES[a]} | {f.get("correct",0)} / {f.get("wrong",0)} / {f.get("abstained",0)} | {stress.get("unlicensed",0)} | {neutral.get("unlicensed",0)} |')
    lines=[
    "# Frozen public MuRIL features for Tamil numeric roles",
    "",
    "Does a pretrained representation of the words around a number transfer to cue words absent from the Tamil role training set? We kept the existing frontend, executor, training data and output safeguards fixed. Only the experimental role selector changes. All policies saw the same real practical outputs for each reply.",
    "",
    "## Complete text sent to the speech model",
    "",
    "The fresh 96 replies cover four code/count cue pairs, three frames and four matched numerical substitutions. “All four” counts wordings for which all four digit substitutions pass the factual reading check. The older 288-reply test requires two different readings of the same digits per reply. Natural changes are counts relative to the money-only frontend, not quality scores.",
    "",
    "| Role selector | Fresh ID /48 | Fresh count /48 | Fresh total /96 | All four /24 contexts | Older both /288 | Older unseen /96 | Natural changed /69 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",*rows,
    "",
    "Each matched pair uses the very same digit string as a code and a quantity. The practical frontend got every zero-prefixed ID and every nonzero-prefixed quantity right, but just two nonzero-prefixed IDs. The contextual probes do not see this surface cue.",
    "",
    "| Selector | ID with zero /24 | ID without /24 | Count with zero /24 | Count without /24 | Both uses of same digits /48 |",
    "|---|---:|---:|---:|---:|---:|",*pair_table,
    "",
    "## What the selector itself chose",
    "",
    "A role must be correct without credit for the incumbent on abstention. Explicit negatives test whether the model declines to intervene, regardless of how the underlying frontend pronounces the number. The arithmetic below is not a proxy for listening preference.",
    "",
    "| Selector | Fresh distinct wordings: right / wrong / abstained (24) | Unsupported choices in hard contexts /80 | Unsupported choices in neutral controls /48 |",
    "|---|---:|---:|---:|",*source_table,
    "",
    "## Reproduction and limits",
    "",
    f'The public MuRIL encoder stayed frozen. Its source-only GPU run was **{report["feature_job"]}**; assigned features from the separate pilot and full runs matched to maximum absolute drift {report["pilot_drift"]:.7g}. The 451 distinct input strings hide every numeral; 96 distinct training contexts supplied 512 balanced labeled sites. The fresh 24 contexts have no exact training overlap. Every representation used the same train-only standardization and regularized logistic fit. Only the contextual inputs and public, pre-existing pretraining differ from the character model. No pretrained weights were updated.',
    "",
    "The code-control cases include Tamil compounds that share fragments with familiar terms. See the [interpretation, independent device replay, and three natural telephone failures](tamil_whole_reply_readers.md#what-the-frozen-muril-context-actually-improves). The 96 rows are not independent recordings or a representative Tamil corpus. Natural replies have no general role gold; an unchanged reply is not an independently proved correct one. No listening test was performed.",
    "",
    "The [protocol](../../frontend/experiments/pronunciation_editor/TAMIL_CONTEXT_PROBE.md) was frozen before fitting. The [research architecture](tamil_frontend_architecture.md) describes the underlying practical system. [Full result with source decisions and final text readings](../../outputs/retrieval_research/diagnostics/tamil_context_actual_v1/report.json) · [per-head and paired counts](../../outputs/retrieval_research/diagnostics/tamil_context_actual_v1/comparisons.json) · [checked opposite-role cases](../../outputs/retrieval_research/diagnostics/tamil_context_actual_v1/case_map.json).",
    ""]
    dest=root/"docs/research/editor/tamil_contextual_role_probe.md"; text="\n".join(lines)
    if dest.exists() and dest.read_text()!=text:raise ValueError("existing report changed; do not overwrite")
    dest.write_text(text)
    write_json(d/"comparisons.json",{"report_sha": sha(d/"report.json"),"fresh_contrast_vs_char_agreement": paired,"verified_by_new_head": heads,
                                         "unique_opposite": case["unique"],"new_cases": case["new"]})
    return dest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    print(run(p.parse_args().root.resolve()))
