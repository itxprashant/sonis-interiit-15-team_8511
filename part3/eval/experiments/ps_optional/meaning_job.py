"""R6 on the cluster: does a spoken rewrite keep the meaning, the names and numbers, and the politeness? (§4.2, automatic)

    <Part 2 python> -m eval.experiments.ps_optional.meaning_job --rewrite-run r3c_main --out {out}

An open LLM outside both rewriters' lineage (Qwen3-4B-Instruct-2507: the student is Gemma-4-E4B + LoRA, the teacher
Sarvam-M) reads the formal original and a rewrite and answers three questions as JSON: same meaning (yes / no); is any
name, number, date, time, amount, code or ID missing or different in value (yes / no); politeness towards the customer
(same / less / more). Greedy, no thinking, vLLM in the teammate environment (``register_data.run_vllm``).

Pairs (all built here, deterministically, from R3c's 200 agent messages): the two systems (`lora`, `prompted`) and four
controls whose answers are known by construction, judged in the same batch, order shuffled:
  identity   the original against itself                       -> same meaning, nothing changed, same politeness
  digit      the original with one digit of one fact changed   -> a detail changed
  unrelated  the original against another message's original   -> not the same meaning
  impolite   the original with உங்கள் / நீங்கள் made உன் / நீ     -> less polite
The README's R6 rule reads the controls first (is the judge valid for each question), then the systems.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import socket
from pathlib import Path

from eval.experiments.ps_optional import register_data as RD
from eval.experiments.written_form.job import log, read_jsonl

PROMPT = """You check a rewrite of a Tamil customer-service message. The rewrite turns formal written Tamil into spoken Tamil, so the words and verb endings may differ. Compare what the two messages say.

Original:
{a}

Rewrite:
{b}

Answer with one JSON object and nothing else:
{{"same_meaning": "yes" or "no", "detail_changed": "yes" or "no", "politeness": "same" or "less" or "more"}}

same_meaning: "yes" if the rewrite tells the customer the same thing as the original (spoken style is fine), "no" if it adds, drops or changes information.
detail_changed: "yes" if any name, number, date, time, amount, code or ID of the original is missing from the rewrite or has a different value.
politeness: how respectful the rewrite is towards the customer compared with the original."""

JUDGE = "/path/to/workdir/models/qwen3-4b-instruct-2507"


def change_digit(text, rng):
    """One digit inside one digit run changed (the run's value differs; format kept)."""
    spans = [m for m in re.finditer(r"\d", text)]
    if not spans:
        return None
    m = rng.choice(spans)
    d = int(m.group())
    return text[:m.start()] + str((d + rng.randint(1, 9)) % 10) + text[m.end():]


def impolite(text):
    out = re.sub(r"நீங்கள்", "நீ", text)
    out = re.sub(r"உங்கள்", "உன்", out)
    out = re.sub(r"உங்களுக்கு", "உனக்கு", out)
    out = re.sub(r"உங்களை", "உன்னை", out)
    return out if out != text else None


def parse(raw):
    m = re.search(r"\{.*?\}", raw or "", re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    g = lambda k, ok: (str(d.get(k, "")).strip().lower() if str(d.get(k, "")).strip().lower() in ok else None)
    return {"same_meaning": g("same_meaning", ("yes", "no")), "detail_changed": g("detail_changed", ("yes", "no")),
                "politeness": g("politeness", ("same", "less", "more"))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rewrite-run", default="r3c_main")
    p.add_argument("--judge", default=JUDGE)
    p.add_argument("--vllm-python", default="/path/to/vllm-env/bin/python")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    src = Path(manifest["remote_workspace"]) / "runs" / a.rewrite_run / "out"
    test = read_jsonl(src / "test_agent.jsonl")
    sysout = {s: {r["id"]: r["output"] for r in read_jsonl(src / f"{s}_agent.jsonl")} for s in ("lora", "prompted")}
    rng = random.Random("4|r6")
    pairs = []
    for k, r in enumerate(test):
        for s in ("lora", "prompted"):
            if sysout[s].get(r["id"]):
                pairs.append({"id": r["id"], "kind": s, "a": r["formal"], "b": sysout[s][r["id"]]})
        pairs.append({"id": r["id"], "kind": "identity", "a": r["formal"], "b": r["formal"]})
        d = change_digit(r["formal"], rng)
        if d:
            pairs.append({"id": r["id"], "kind": "digit", "a": r["formal"], "b": d})
        other = test[(k + 1 + rng.randrange(len(test) - 1)) % len(test)]
        pairs.append({"id": r["id"], "kind": "unrelated", "a": r["formal"], "b": other["formal"]})
        im = impolite(r["formal"])
        if im:
            pairs.append({"id": r["id"], "kind": "impolite", "a": r["formal"], "b": im})
    rng.shuffle(pairs)
    log(pairs=len(pairs), kinds={k: sum(x["kind"] == k for x in pairs) for k in ("lora", "prompted", "identity", "digit", "unrelated", "impolite")},
        host=socket.gethostname(), job=os.environ.get("JOB_ID"))
    RD.VLLM_PY = a.vllm_python
    work = a.out / "work"
    work.mkdir(exist_ok=True)
    answers = RD.run_vllm(manifest, work, [PROMPT.format(a=x["a"], b=x["b"]) for x in pairs], 80, "r6", model=Path(a.judge), tok=Path(a.judge))
    with open(a.out / "judged.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(dict(x, raw=ans, parsed=parse(ans)), ensure_ascii=False) + "\n" for x, ans in zip(pairs, answers))
    log(stage="judge", finished=True, parsed=sum(parse(x) is not None for x in answers), of=len(answers))


if __name__ == "__main__":
    main()
