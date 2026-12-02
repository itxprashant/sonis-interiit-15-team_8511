"""Native-script loan spellings of the study's English words (GPU job, inside an allocation).

    <python> -m eval.experiments.written_form.spell --words eval/experiments/written_form/inputs/words.jsonl --out {out}

Two sources per (pair, word):
- ``xlit``: IndicXlit en->hi / en->ta beam-8 on the lowercased word (the frontend's own transliterator; trained on
  romanised native words, so an English spelling is outside what it was made for).
- ``llm``: Sarvam-M (open, Apache-2.0; the PS's baseline LLM, revision pinned by the shared model folder), greedy, no
  thinking, asked for the usual loanword spelling given one sentence the word occurs in. The tokenizer is read as the
  fast tokenizer (``eval/RUNBOOK.md``: read as LlamaTokenizer it loses Indic text and spaces) and checked by a round trip
  before any generation.

Generated data for training: the frozen prompt, model folder digest and settings are written to ``report.json``
(data manifest row). Nothing here listens to audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

SCRIPT = {"hi": re.compile(r"^[ऀ-ॿ‌‍]+(?:-[ऀ-ॿ‌‍]+)*$"), "ta": re.compile(r"^[஀-௿‌‍]+(?:-[஀-௿‌‍]+)*$")}
LANG_NAME = {"hi": "Hindi (Devanagari)", "ta": "Tamil"}
PROMPT = ("The English word \"{word}\" is used inside this {lang_plain} sentence spoken by a customer-service agent:\n"
          "{context}\n\n"
          "Write \"{word}\" the way it is usually written in {lang} script when {lang_plain} speakers use it as an English "
          "loanword, so that a reader says it like an Indian English speaker. Reply with only that one {lang}-script word.")
LANG_PLAIN = {"hi": "Hindi", "ta": "Tamil"}
CHECK_TEXT = "Honda ஜப்பானுக்கு 2024 सीट hello world"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def folder_digest(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(path.iterdir()):
        if f.is_file() and f.suffix in (".json", ".jinja", ".model", ".txt"):
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def clean_answer(text: str, lang: str):
    text = unicodedata.normalize("NFC", text.strip())
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    first = text.splitlines()[0] if text else ""
    first = re.sub(r"^[\s\"'“”‘’`*:\-–.]+|[\s\"'“”‘’`*:\-–.।,!?]+$", "", first)
    words = first.split()
    if len(words) == 2 and "-" not in first:          # "पेमेंट (payment)" style answers keep their native word
        words = [w for w in words if SCRIPT[lang].match(w)]
    cand = "".join(words) if len(words) == 1 else None
    return cand if cand and SCRIPT[lang].match(cand) else None


def load_sarvam(path: Path, workdir: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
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
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, device_map="cuda:0").eval()
    return tok, model


def run_llm(tok, model, prompts, batch=48, max_new_tokens=24):
    import torch
    outs = []
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                                 pad_token_id=tok.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True))
        print(json.dumps({"llm_done": min(i + batch, len(prompts)), "of": len(prompts)}), flush=True)
    return outs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--words", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-llm", action="store_true", help="IndicXlit only (names)")
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    words = read_jsonl(a.words)
    if a.limit:
        words = words[:a.limit]
    t0 = time.time()

    # IndicXlit beam-8 for every word, per language
    from frontend.common.indicxlit import load as load_xlit
    xl = load_xlit(manifest["models"]["xlit"], "cuda")
    xlit = {}
    for lang in ("hi", "ta"):
        keys = sorted({w["key"] for w in words if w["pair"][:2] == lang})
        for k, nb in zip(keys, xl.nbest(keys, lang, k=8)):
            xlit[(lang, k)] = [[c, round(float(s), 4)] for c, s in nb]
    del xl
    t_xlit = time.time() - t0

    sarvam = Path(manifest["models"]["sarvam"])
    if a.no_llm:
        raw = [""] * len(words)
    else:
        tok, model = load_sarvam(sarvam, Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))))
        prompts = []
        for w in words:
            lang = w["pair"][:2]
            ctx = w["contexts"][0]
            prompts.append(PROMPT.format(word=ctx["core"], context=ctx["spoken"], lang=LANG_NAME[lang], lang_plain=LANG_PLAIN[lang]))
        raw = run_llm(tok, model, prompts)
    rows = []
    for w, r in zip(words, raw):
        lang = w["pair"][:2]
        rows.append(dict(pair=w["pair"], key=w["key"], fold=w["fold"], count=w["count"], llm=clean_answer(r, lang), llm_raw=r,
                         xlit=xlit[(lang, w["key"])], **{k: w[k] for k in ("gold", "source_id") if k in w}))
    with open(a.out / "spell.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    report = {"words": len(rows), "llm_parsed": sum(r["llm"] is not None for r in rows), "seconds": round(time.time() - t0, 1),
                  "xlit_seconds": round(t_xlit, 1), "llm": None if a.no_llm else str(sarvam),
                  "llm_folder_digest": None if a.no_llm else folder_digest(sarvam), "prompt": None if a.no_llm else PROMPT,
                  "settings": "greedy, max_new_tokens 24, bf16, enable_thinking False, batch 48, left padding",
                  "xlit": manifest["models"]["xlit"], "job_id": os.environ.get("JOB_ID"), "host": socket.gethostname(),
                  "python": sys.executable}
    (a.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "prompt"}), flush=True)
    if a.no_llm:
        return


if __name__ == "__main__":
    main()
