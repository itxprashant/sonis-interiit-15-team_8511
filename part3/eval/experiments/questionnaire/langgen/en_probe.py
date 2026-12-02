"""English-only replies (en-en) end to end, with the shipped tagger. There is no English eval set, so dev-R's replies are
rewritten in plain English by an open model on the cluster (Gemma 4 E4B), every fact's written form kept verbatim; a row
is kept only when every fact surface survives. The rewritten replies are read in the English-only pair twice: with the
shipped final_v7 tagger (SpanFrontend, hint "en"; no transliterator, no fallback) and with gold-like tags (each fact's
surface tagged as its class, the rest English words), and each fact is scored with the strict check against the dev-R
gold's readings (most facts list English readings; facts with none are counted apart). The gap between the two runs
is the tagger's part on English text. Tuning set only (dev-R tune); no eval rows.

    python -m eval.experiments.questionnaire.langgen.en_probe prompts [--split tune]        # -> inputs/en_probe_<split>.jsonl
    {python} -m eval.experiments.questionnaire.langgen.en_probe run --out OUT --tagger CKPT --encoder MURIL \\
        --book-cache DIR [--split tune] [--limit N]                                         # cluster (GPU)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
INPUTS = Path(__file__).resolve().parents[1] / "inputs"
PROMPT = """Rewrite this customer-service reply in plain, natural English, as an English-speaking agent would write it.
Keep every number, date, time, amount, code, phone number, email, ID and name EXACTLY as written, character for character
(the same digits, symbols, spacing and case), and keep each of them in the reply. Translate everything else into English.
Answer with the rewritten reply only.

Reply: {text}"""


def rows(split):
    out = []
    for line in (ROOT / "eval" / "data" / "devr" / "final.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if (split == "all" or r.get("split") == split) and r.get("facts"):
            out.append(r)
    return out


def prompts(a):
    p = INPUTS / f"en_probe_{a.split}.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"key": r["id"], "prompt": PROMPT.format(text=r["text"]), "n": 1, "temperature": 0.0,
                                "max_tokens": 512}, ensure_ascii=False, sort_keys=True) + "\n" for r in rows(a.split))
    print("wrote", p)


def gold_tags(text, facts):
    """each fact surface's words tagged as its class (English), the rest plain English words"""
    words = text.split()
    labels = ["EN"] * len(words)
    for fact in facts:
        sw = fact["surface"].split()
        for i in range(len(words) - len(sw) + 1):
            if [re.sub(r"[.,!?;:]+$", "", w) for w in words[i:i + len(sw)]] == [re.sub(r"[.,!?;:]+$", "", w) for w in sw] \
                    and all(l == "EN" for l in labels[i:i + len(sw)]):
                cls = fact.get("kind") or fact.get("cls")
                labels[i:i + len(sw)] = [f"{'B' if k == 0 else 'I'}-{cls}.en" for k in range(len(sw))]
                break
    return labels


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.book_cache:                         # the compiled rule books (the cluster env has no starlark): the span
        for pattern, sub in (("book_*.json", "renderer_book"), ("rulebook_*.json", "rulebook")):   # renderer's, the library's
            dst = ROOT / "outputs" / sub
            dst.mkdir(parents=True, exist_ok=True)
            for p in Path(a.book_cache).glob(pattern):
                shutil.copy(p, dst / p.name)
    src = {r["id"]: r for r in rows(a.split)}
    gen = out / "english.jsonl"
    if a.english and not gen.exists():                  # a rewrite made by an earlier run
        shutil.copy(a.english, gen)
    if not gen.exists():
        from eval.experiments.questionnaire.job import gpu_indices
        from eval.runner.frontends import detokenize, extract_completion
        m = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())["models"]
        inp, raw = out / "prompts.jsonl", out / "raw.jsonl"
        lines = (INPUTS / f"en_probe_{a.split}.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)[: a.limit or None]
        inp.write_text("".join(lines), encoding="utf-8")
        env = dict(os.environ, PATH=str(Path(m["env_vllm"]).parent) + ":" + os.environ.get("PATH", ""))
        env["CUDA_VISIBLE_DEVICES"] = gpu_indices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        short = Path("/tmp") / f"pq_{os.environ.get('JOB_ID', 'x').split('.')[0]}"
        short.mkdir(parents=True, exist_ok=True)
        env.update(TMPDIR=str(short), VLLM_RPC_BASE_PATH=str(short))
        model = m["gemma4_e4b"]
        r = subprocess.run([m["env_vllm"], "-u", "-m", "eval.experiments.questionnaire.vllm_gen", "--model", model,
                            "--tok", model, "--inp", str(inp), "--out", str(raw), "--max-len", "4096"], env=env, check=False)
        if r.returncode:
            raise SystemExit(f"vllm failed ({r.returncode})")
        with open(gen, "w", encoding="utf-8") as f:
            for line in raw.read_text(encoding="utf-8").splitlines():
                x = json.loads(line)
                text = extract_completion(detokenize(x["texts"][0])).strip().strip('"')
                f.write(json.dumps({"id": x["key"], "text": " ".join(text.split())}, ensure_ascii=False) + "\n")
    kept = []
    for line in gen.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        r = src.get(x["id"])
        if r and x["text"] and all(f["surface"] in x["text"] for f in r["facts"]) and not re.search(r"[ऀ-෿]", x["text"]):
            kept.append((r, x["text"]))
    print(f"rewritten {len(gen.read_text(encoding='utf-8').splitlines())}, kept {len(kept)} (every fact verbatim, no Indic script)", flush=True)
    from eval.experiments.questionnaire.hi_ta_decode import strict
    from frontend.planner import render
    from frontend.renderer.pipeline import SpanFrontend
    from tagger.v7 import V7Tagger
    fe = SpanFrontend(V7Tagger(a.tagger, encoder=a.encoder, device="cuda"), None, reader=None, sense=None)
    c, res = collections.Counter(), []
    en_reading = lambda rs: any(re.fullmatch(r"[A-Za-z0-9 ,.'/:%&-]+", x or "") for x in rs)
    for r, text in kept:
        tagged = fe(text, "en")
        oracle = render(text, gold_tags(text, r["facts"]), "en-en", v14=True)
        from frontend.renderer.render import detag
        oracle = detag(oracle)
        for fact in r["facts"]:
            span = dict(fact, cls=fact.get("kind", fact.get("cls")))
            k = "en" if en_reading(span.get("readings", [])) else "no_en"
            for name, said in (("tagger", tagged), ("gold_tags", oracle)):
                ok, bad = strict(span, said)
                c[name, k, "n"] += 1
                c[name, k, "ok"] += bool(ok and not bad)
                c[name, span["cls"], "n"] += k == "en"
                c[name, span["cls"], "ok"] += bool(ok and not bad) and k == "en"
            res.append({"id": r["id"], "surface": fact["surface"], "cls": span["cls"], "english": text, "tagger": tagged, "gold_tags": oracle,
                            "readings": span.get("readings", [])[:4]})
    summary = {name: {key: round(100 * c[name, key, "ok"] / c[name, key, "n"], 1) for key in
                      ["en", "no_en"] + sorted({k[1] for k in c if k[0] == name and k[1] not in ("en", "no_en")})
                      if c[name, key, "n"]} | {"n_en": c[name, "en", "n"], "n_no_en": c[name, "no_en", "n"]}
               for name in ("tagger", "gold_tags")}
    summary["rows_kept"] = len(kept)
    print(json.dumps(summary, indent=1), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with open(out / "facts.jsonl", "w", encoding="utf-8") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--split", default="tune")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--tagger", required=True)
    r.add_argument("--encoder", required=True)
    r.add_argument("--book-cache", default=None)
    r.add_argument("--english", default=None, help="an earlier run's english.jsonl (skips the rewrite)")
    r.add_argument("--split", default="tune")
    r.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    prompts(a) if a.cmd == "prompts" else run(a)


if __name__ == "__main__":
    main()
