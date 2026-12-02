"""§4.2 written to spoken, data (GPU job, inside an allocation).

    <python> -m eval.experiments.ps_optional.register_data --stages texts,formal,agent --out {out}

Stages:
  texts   IndicVoices Tamil (the shared copy's train parquets, text columns only): utterances of the Extempore and
          Conversation scenarios (spoken Tamil, verbatim transcripts of real speakers) and of the Read scenario (written
          text read aloud: Wikipedia sentences, commands). 6-30 words, Tamil script, at most 4 per speaker, seed 4.
          -> spoken.jsonl, written.jsonl (both human text: the spokenness meter's two classes)
  formal  back-translation: Sarvam-M (open, Apache-2.0; greedy, no thinking) rewrites spoken sentences in formal written
          Tamil, keeping meaning, names, numbers and politeness -> pairs.jsonl (formal input, human spoken target)
  agent   formal written Tamil agent messages with given facts (amounts, dates, times, IDs, names) in five domains: the
          inputs a written-to-spoken rewriter is tested on -> agent.jsonl
Every prompt, the model folder digest and the settings go to ``report.json`` (the data manifest row).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import socket
import time
import unicodedata
from collections import Counter
from pathlib import Path

from eval.experiments.written_form.spell import CHECK_TEXT, folder_digest

TAMIL = re.compile(r"[஀-௿]")
LETTER = re.compile(r"[஀-௿A-Za-z]")
FORMAL_PROMPT = ("This sentence is spoken Tamil (பேச்சுத் தமிழ்), transcribed from a person talking:\n{s}\n\n"
                 "Rewrite it in formal written Tamil (எழுத்துத் தமிழ்), the register of a newspaper or an official letter. "
                 "Keep exactly the same meaning and the same level of politeness, keep every name and number, and do not "
                 "add or remove information. Reply with only the rewritten sentence in Tamil script.")
AGENT_PROMPT = ("Write one message that a {domain} sends to a customer, in formal written Tamil (எழுத்துத் தமிழ்), "
                "15 to 35 words, polite (address the customer as நீங்கள் / உங்கள்). It must contain these facts written "
                "exactly as given: {facts}. Reply with only the message in Tamil script; keep the facts as given (digits, "
                "symbols and Latin letters may stay).")
DOMAINS = {
    "bank": ["₹{amt}", "{date}", "account ending {d4}"],
    "hospital": ["Dr. {name}", "{date}", "{time}"],
    "railway": ["PNR {pnr}", "{date}", "{time}"],
    "government office": ["application number {app}", "{date}", "{name}"],
    "mobile network": ["₹{amt}", "{date}", "{gb} GB"],
}
NAMES = ["Priya", "Karthik", "Lakshmi", "Suresh", "Meena", "Arun", "Divya", "Senthil", "Kavitha", "Murugan", "Anitha",
         "Ramesh", "Saranya", "Vignesh", "Revathi", "Ganesh", "Deepa", "Balaji", "Malathi", "Prakash"]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def clean(text):
    text = unicodedata.normalize("NFC", text or "").strip()
    return re.sub(r"\s+", " ", text)


def good(text):
    words = text.split()
    if not 6 <= len(words) <= 30:
        return False
    letters = LETTER.findall(text)
    return bool(letters) and sum(1 for c in letters if TAMIL.match(c)) / len(letters) >= 0.9 and "[" not in text


def stage_texts(out, manifest, per_class, seed=4):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(Path(manifest["data"]["indicvoices"]) / "tamil" / "*.parquet")))
    rng = random.Random(seed)
    pools = {"spoken": [], "written": []}
    scen = Counter()
    for f in files:
        t = pq.read_table(f, columns=["text", "scenario", "task_name", "speaker_id", "duration"]).to_pylist()
        for r in t:
            scen[(r["scenario"], r["task_name"])] += 1
            text = clean(r["text"])
            if not good(text):
                continue
            kind = "spoken" if r["scenario"] in ("Extempore", "Conversation") else "written" if r["scenario"] == "Read" else None
            if kind:
                pools[kind].append({"text": text, "scenario": r["scenario"], "task": r["task_name"], "speaker": r["speaker_id"],
                                        "duration": r["duration"], "source": Path(f).name})
    for kind, rows in pools.items():
        rng.shuffle(rows)
        seen, per_spk, keep = set(), Counter(), []
        for r in rows:
            if r["text"] in seen or per_spk[r["speaker"]] >= 4:
                continue
            seen.add(r["text"]); per_spk[r["speaker"]] += 1
            keep.append(r)
            if len(keep) >= per_class:
                break
        write_jsonl(out / f"{kind}.jsonl", keep)
    (out / "scenarios.json").write_text(json.dumps({f"{a}|{b}": n for (a, b), n in scen.most_common()}, ensure_ascii=False, indent=1))
    print(json.dumps({"stage": "texts", "spoken": len(pools["spoken"]), "written": len(pools["written"])}), flush=True)


def one_line(text):
    text = clean(re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL))
    lines = [l.strip().strip('"“”') for l in text.splitlines() if TAMIL.search(l)]
    return lines[0] if lines else None


VLLM_PY = None                      # set from --vllm-python


def tokenizer_dir(path: Path, workdir: Path) -> Path:
    """A copy of Sarvam-M's tokenizer files whose class is PreTrainedTokenizerFast (read as LlamaTokenizer it loses Indic
    text and spaces; eval/RUNBOOK.md), checked by a round trip."""
    import shutil

    from transformers import AutoTokenizer
    tok_dir = workdir / "sarvam_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "special_tokens_map.json", "config.json", "generation_config.json", "chat_template.jinja"):
        if (path / name).exists():
            shutil.copy(path / name, tok_dir / name)
    cfg = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    back = tok.decode(tok(CHECK_TEXT, add_special_tokens=False)["input_ids"])
    if back.strip() != CHECK_TEXT:
        raise SystemExit(f"tokenizer round trip lost text: {back!r}")
    return tok_dir


def gpu_indices(visible: str) -> str:
    """batch gives GPU UUIDs; vLLM wants indices (``eval/jobs/holy.sh`` does the same): the allocated GPUs' indices by
    nvidia-smi, the same physical devices."""
    import subprocess
    if "GPU-" not in visible:
        return visible
    rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], check=True, text=True,
                          capture_output=True).stdout.splitlines()
    by_uuid = {u.strip(): i.strip() for i, u in (r.split(",") for r in rows if "," in r)}
    return ",".join(by_uuid[u.strip()] for u in visible.split(",") if u.strip())


def run_vllm(manifest, workdir, prompts, max_tokens, tag, model=None, tok=None):
    """Greedy Sarvam-M (or ``model`` with its tokenizer ``tok``: R6's judge) under vLLM in a subprocess (``vllm_gen``; the
    teammate vLLM env). Transformers' generate ran at ~7 s a sentence here (`r1_data`, withdrawn); this env's own vLLM
    needs CUDA 13 (`r1_smoke`)."""
    import subprocess
    path = Path(model) if model else Path(manifest["models"]["sarvam"])
    tok_dir = Path(tok) if tok else tokenizer_dir(path, workdir)
    inp, outp = workdir / f"{tag}_prompts.jsonl", workdir / f"{tag}_answers.jsonl"
    inp.write_text("".join(json.dumps({"prompt": q}, ensure_ascii=False) + "\n" for q in prompts), encoding="utf-8")
    env = dict(os.environ, PATH=str(Path(VLLM_PY).parent) + ":" + os.environ.get("PATH", ""))
    env["CUDA_VISIBLE_DEVICES"] = gpu_indices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    short = Path("/tmp") / f"pso_{os.environ.get('JOB_ID', 'x').split('.')[0]}"   # vLLM's IPC socket paths must be < 108 bytes
    short.mkdir(parents=True, exist_ok=True)
    env.update(TMPDIR=str(short), VLLM_RPC_BASE_PATH=str(short))
    subprocess.run([VLLM_PY, "-u", "-m", "eval.experiments.ps_optional.vllm_gen", "--model", str(path), "--tok", str(tok_dir),
                    "--inp", str(inp), "--out", str(outp), "--max-tokens", str(max_tokens)], check=True, env=env)
    return [json.loads(l)["text"] for l in outp.read_text(encoding="utf-8").splitlines() if l.strip()]


def stage_formal(out, manifest, n, workdir):
    spoken = read_jsonl(out / "spoken.jsonl")[:n]
    answers = run_vllm(manifest, workdir, [FORMAL_PROMPT.format(s=r["text"]) for r in spoken], 200, "formal")
    rows = [dict(r, formal=one_line(a), raw=a) for r, a in zip(spoken, answers)]
    write_jsonl(out / "pairs.jsonl", rows)


def facts_for(domain, rng):
    vals = {"amt": f"{rng.choice([450, 1299, 2500, 15000, 49999, 120000]):,}", "date": f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026",
                "d4": f"{rng.randint(1000, 9999)}", "name": rng.choice(NAMES), "time": f"{rng.randint(7, 11)}:{rng.choice(['00', '15', '30', '45'])} AM",
                "pnr": f"{rng.randint(10**9, 10**10 - 1)}", "app": f"TN{rng.randint(10**6, 10**7 - 1)}", "gb": str(rng.choice([1, 1.5, 2, 3]))}
    return [f.format(**vals) for f in DOMAINS[domain]]


SPOKEN_PROMPT = ("Rewrite this formal written Tamil message as natural spoken Tamil (பேச்சுத் தமிழ்), the way a polite "
                 "customer-service agent says it on a phone call: spoken verb endings and forms (இருக்கு, பண்ணுங்க, உங்க), no "
                 "fillers (no ஆ, ஓகே, மேம்). Keep the meaning and the politeness (நீங்க / உங்க, never நீ / உன்), and copy every "
                 "number, date, time, amount, code and name exactly as written, with the same digits and Latin letters. Reply "
                 "with only the rewritten message.\n\n{x}")


def stage_agent(out, manifest, n, workdir, seed=4, offset=0, name="agent.jsonl"):
    rng = random.Random(seed if not offset else f"{seed}|{offset}")
    rows = []
    for k in range(offset, offset + n):
        domain = list(DOMAINS)[k % len(DOMAINS)]
        rows.append({"id": f"ag{k:04d}", "domain": domain, "facts": facts_for(domain, rng)})
    prompts = [AGENT_PROMPT.format(domain=r["domain"], facts="; ".join(r["facts"])) for r in rows]
    answers = run_vllm(manifest, workdir, prompts, 240, "agent")
    for r, a in zip(rows, answers):
        r["message"] = one_line(a)
        r["raw"] = a
        r["facts_kept"] = bool(r["message"]) and all(f.replace("Dr. ", "") in r["message"] or f in r["message"] for f in r["facts"])
    write_jsonl(out / name, rows)
    return rows


def stage_agent_spoken(out, manifest, workdir, name="agent_train.jsonl"):
    """R3c's forward pairs: Sarvam-M rewrites formal agent messages into spoken Tamil with an explicit fact-copying and
    no-filler instruction (the teacher); kept for training only when every digit / Latin run of the message survives."""
    rows = read_jsonl(out / name)
    answers = run_vllm(manifest, workdir, [SPOKEN_PROMPT.format(x=r["message"]) for r in rows if r.get("message")], 300, "agent_spoken")
    it = iter(answers)
    runs = lambda t: re.findall(r"₹?[0-9A-Za-z](?:[0-9A-Za-z,./:-]*[0-9A-Za-z])?", t or "")
    for r in rows:
        if not r.get("message"):
            continue
        a = next(it)
        r["spoken"] = one_line(a)
        r["spoken_raw"] = a
        r["spoken_facts_kept"] = bool(r["spoken"]) and set(runs(r["message"])) <= set(runs(r["spoken"]))
    write_jsonl(out / name, rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", default="texts,formal,agent")
    p.add_argument("--per-class", type=int, default=6000)
    p.add_argument("--formal", type=int, default=3000)
    p.add_argument("--agent", type=int, default=400)
    p.add_argument("--texts-from", help="copy spoken.jsonl / written.jsonl from this run of the workspace")
    p.add_argument("--vllm-python", default="/path/to/vllm-env/bin/python")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    workdir = Path(os.environ.get("TMPDIR", "/tmp"))
    report = {"model": "sarvam-m", "model_folder": manifest["models"]["sarvam"],
                  "model_digest": folder_digest(Path(manifest["models"]["sarvam"])), "decoding": "greedy, no thinking, bf16, vLLM",
                  "prompts": {"formal": FORMAL_PROMPT, "agent": AGENT_PROMPT, "agent_spoken": SPOKEN_PROMPT}, "seed": 4}
    global VLLM_PY
    VLLM_PY = a.vllm_python
    report["vllm_python"] = VLLM_PY
    if a.texts_from:
        import shutil
        src = Path(manifest["remote_workspace"]) / "runs" / a.texts_from / "out"
        for name in ("spoken.jsonl", "written.jsonl", "scenarios.json"):
            shutil.copy(src / name, a.out / name)
    for st in a.stages.split(","):
        t0 = time.time()
        if st == "texts":
            stage_texts(a.out, manifest, a.per_class)
        elif st == "formal":
            stage_formal(a.out, manifest, a.formal, workdir)
        elif st == "agent":
            stage_agent(a.out, manifest, a.agent, workdir)
        elif st == "agent_train":                         # R3c: more formal messages (ids from 1000, never tested)
            stage_agent(a.out, manifest, a.agent, workdir, offset=1000, name="agent_train.jsonl")
        elif st == "agent_spoken":
            stage_agent_spoken(a.out, manifest, workdir)
        else:
            raise SystemExit(f"unknown stage {st}")
        report[f"{st}_seconds"] = round(time.time() - t0, 1)
        (a.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
