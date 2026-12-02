"""§4.2 R3: a learned written-to-spoken Tamil rewriter, and its controls (GPU cluster).

    <python> -m eval.experiments.ps_optional.rewriter_job --data-run r1_data2 --meter-run r2_main --stages build,train,generate,prompted,score --out {out}

Stages:
  build     training pairs (formal -> spoken) from the back-translation pairs of the train-fold speakers (the spoken
            side is a real speaker's words; the formal side Sarvam-M's), filtered; 20% of them with a fact clause added
            to both sides from hand-written formal/spoken templates, so the model learns to copy amounts, dates, codes
            and names verbatim; validation = 5% of the train-fold speakers. Test sets: ``agent`` (200 formal agent
            messages with given facts, ids >= 200) and ``heldout`` (120 formal rewrites of held-out speakers' sentences,
            the speaker's own words as the reference).
  train     Gemma-4-E4B-it (the frontend's fallback base) + LoRA r=16 on the text tower, loss on the answer only,
            early stopping on validation loss.
  generate  greedy rewrites of both test sets by the adapter.
  prompted  the PS's comparison: Sarvam-M asked the same thing zero-shot (vLLM, ``vllm_gen``).
  score     per system (lora, prompted, rules, identity): facts kept verbatim (agent), politeness (no நீ / உன் forms),
            the R2 meter's P(spoken), chrF against the speaker's own words (heldout), length ratio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
import re
import socket
import time
from collections import Counter
from pathlib import Path

import numpy as np

from eval.experiments.ps_optional.register_job import fold, muril_embed
from eval.experiments.written_form.job import log, read_jsonl

INSTRUCTION = ("Rewrite this formal written Tamil message as natural spoken Tamil (பேச்சுத் தமிழ்), the way a polite "
               "customer-service agent says it on a phone call. Keep the meaning, every name, number, date, amount and code "
               "exactly as written, and the politeness (நீங்க / உங்க, never நீ / உன்). Reply with only the rewritten message.\n\n{x}")
# hand-written fact clauses (formal, spoken): data augmentation that teaches verbatim copying of facts
CLAUSES = [
    ("உங்கள் கணக்கில் ₹{amt} வரவு வைக்கப்பட்டுள்ளது.", "உங்க அக்கவுண்ட்ல ₹{amt} வந்துருக்கு."),
    ("உங்கள் சந்திப்பு {date} அன்று {time} மணிக்கு உள்ளது.", "உங்க அப்பாயின்ட்மென்ட் {date} அன்னைக்கு {time} மணிக்கு இருக்கு."),
    ("உங்கள் PNR எண் {pnr} ஆகும்.", "உங்க PNR நம்பர் {pnr}."),
    ("Dr. {name} அவர்களை நீங்கள் சந்திக்கலாம்.", "நீங்க Dr. {name}-அ பாக்கலாம்."),
    ("உங்கள் விண்ணப்ப எண் {app} ஆகும்.", "உங்க அப்ளிகேஷன் நம்பர் {app}."),
    ("தயவுசெய்து {date} க்குள் ₹{amt} செலுத்தவும்.", "தயவு செஞ்சு {date}-க்குள்ள ₹{amt} கட்டிடுங்க."),
    ("உங்கள் திட்டம் {date} வரை செல்லுபடியாகும்.", "உங்க பிளான் {date} வரைக்கும் இருக்கும்."),
    ("மேலும் விவரங்களுக்கு {phone} என்ற எண்ணை அழைக்கவும்.", "இன்னும் விவரம் வேணும்னா {phone}-க்கு கால் பண்ணுங்க."),
]
NAMES = ["Priya", "Karthik", "Lakshmi", "Suresh", "Meena", "Arun", "Divya", "Senthil", "Kavitha", "Murugan"]
IMPOLITE = re.compile(r"(?<![஀-௿])(நீ|உன்|உனக்கு|உன்னை|உன்னுடைய|உன்னோட|உன்கிட்ட)(?![஀-௿])")
# rules-only control: frequent formal -> spoken substitutions (word-final or whole word)
RULES = [("உங்களுக்கு", "உங்களுக்கு"), ("உங்கள்", "உங்க"), ("நீங்கள்", "நீங்க"), ("இருக்கிறது", "இருக்கு"), ("உள்ளது", "இருக்கு"),
         ("செய்யப்பட்டுள்ளது", "செய்யப்பட்டிருக்கு"), ("செய்யவும்", "செய்யுங்க"), ("தயவுசெய்து", "தயவு செஞ்சு"), ("வேண்டும்", "வேணும்"),
         ("என்ன", "என்ன"), ("இல்லை", "இல்ல"), ("அவர்கள்", "அவங்க"), ("இப்போது", "இப்போ"), ("எப்படி", "எப்படி"),
         ("கிறது", "குது"), ("கிறேன்", "குறேன்"), ("கிறீர்கள்", "குறீங்க"), ("ஆகும்", "ஆகும்"), ("அழைக்கவும்", "கூப்பிடுங்க")]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def fact_vals(rng):
    return {"amt": f"{rng.choice([450, 1299, 2500, 15000, 49999]):,}", "date": f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026",
                "time": f"{rng.randint(7, 11)}:{rng.choice(['00', '15', '30'])}", "pnr": str(rng.randint(10**9, 10**10 - 1)),
                "name": rng.choice(NAMES), "app": f"TN{rng.randint(10**6, 10**7 - 1)}", "phone": f"{rng.choice('6789')}{rng.randint(10**8, 10**9 - 1)}"}


def anchors(text):
    """The verbatim facts of a message: runs with digits, Latin letters or currency (with their attached punctuation
    stripped)."""
    return [re.sub(r"^[^\w₹]+|[^\w]+$", "", t) for t in text.split() if re.search(r"[0-9A-Za-z₹]", t)]


FILLERS = re.compile(r"(?<![஀-௿])(ஆ|ஆமா|ஓகே|ஓக்கே|மேம்|மேடம்|சார்|அதாவது|அப்புறம்|ம்ம்|ம்|அது வந்து|வந்து)(?![஀-௿])")
FILLER_TOKENS = {"ஆ", "ஆமா", "ஓகே", "ஓக்கே", "மேம்", "மேடம்", "சார்", "அதாவது", "ம்ம்", "ம்"}


def fact_runs(text):
    """R3b's facts: the digit / Latin / ₹ runs of a text (a Tamil suffix glued to a number is not part of the fact:
    `9803347072க்கான` -> `9803347072`). R3's token definition counted such a token as lost when a rewrite split it."""
    return re.findall(r"₹?[0-9A-Za-z](?:[0-9A-Za-z,./:-]*[0-9A-Za-z])?", text or "")


def strip_fillers(text):
    """R3b: the conversation transcripts' standalone fillers removed from a training target (ஆ, ஓகே, மேம், சார், ம்ம் ...)."""
    words = [w for w in text.split() if re.sub(r"[^஀-௿]", "", w) not in FILLER_TOKENS or not re.sub(r"[^஀-௿]", "", w)]
    return " ".join(words)


def stage_build(out, data, seed=4, clean=False, agent_rows=None):
    rng = random.Random(seed)
    pairs = [p for p in read_jsonl(data / "pairs.jsonl") if p.get("formal") and p["formal"] != p["text"]]
    good = []
    for p in pairs:
        r = len(p["formal"]) / max(1, len(p["text"]))
        if 0.6 <= r <= 1.7:
            good.append(p)
    train_spk = [p for p in good if fold(p["speaker"]) == "train"]
    rows = []
    for p in train_spk:
        f, s = p["formal"], (strip_fillers(p["text"]) if clean else p["text"])
        if clean and p.get("scenario") == "Conversation":          # R3b: monologues only (a call is not a chat)
            continue
        if rng.random() < 0.2:
            cf, cs = rng.choice(CLAUSES)
            v = fact_vals(rng)
            f, s = f + " " + cf.format(**v), s + " " + cs.format(**v)
        rows.append({"formal": f, "spoken": s, "speaker": p["speaker"]})
    for r in agent_rows or []:                                 # R3c: the teacher's fact-keeping spoken agent messages
        if r.get("spoken") and r.get("spoken_facts_kept") and not FILLERS.search(r["spoken"]):
            rows.append({"formal": r["message"], "spoken": r["spoken"], "speaker": r["id"]})
    val = [r for r in rows if int(hashlib.sha1(f"r3v|{r['speaker']}".encode()).hexdigest()[:8], 16) % 20 == 0]
    train = [r for r in rows if r not in val]
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    agent = [r for r in read_jsonl(data / "agent.jsonl") if int(r["id"][2:]) >= 200 and r.get("message") and anchors(r["message"])]
    held = sorted([p for p in good if fold(p["speaker"]) == "test"], key=lambda p: hashlib.sha1(f"r3h|{p['text']}".encode()).hexdigest())[:120]
    write_jsonl(out / "test_agent.jsonl", [{"id": r["id"], "formal": r["message"], "facts": r["facts"], "domain": r["domain"]} for r in agent])
    write_jsonl(out / "test_heldout.jsonl", [{"id": hashlib.sha1(p["text"].encode()).hexdigest()[:10], "formal": p["formal"], "reference": p["text"]}
                                            for p in held])
    log(stage="build", train=len(train), val=len(val), agent=len(agent), heldout=len(held), dropped_ratio=len(pairs) - len(good))


def chat(tok, x, y=None):
    msgs = [{"role": "user", "content": INSTRUCTION.format(x=x)}]
    if y is not None:
        msgs.append({"role": "assistant", "content": y})
        return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def stage_train(out, manifest, epochs=2.0, lr=2e-4, rank=16, max_train=0):
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import (
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    from frontend.fallback.propose import _load_causal
    path = manifest["models"]["gemma4_e4b"]
    tok = AutoTokenizer.from_pretrained(path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    class Data(Dataset):
        def __init__(self, rows):
            self.ex = []
            for r in rows:
                p = tok(chat(tok, r["formal"]), add_special_tokens=False)["input_ids"]
                f = tok(chat(tok, r["formal"], r["spoken"]), add_special_tokens=False)["input_ids"]
                k = len(p) if f[:len(p)] == p else next((i for i, (u, v) in enumerate(zip(p, f)) if u != v), len(p))
                if len(f) <= 512:
                    self.ex.append((f, [-100] * k + f[k:]))

        def __len__(self):
            return len(self.ex)

        def __getitem__(self, i):
            return {"input_ids": self.ex[i][0], "labels": self.ex[i][1]}

    def collate(batch):
        T = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), T), pad)
        lab = torch.full((len(batch), T), -100)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"]); att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    tr_rows, va_rows = read_jsonl(out / "train.jsonl"), read_jsonl(out / "val.jsonl")
    if max_train:
        tr_rows, va_rows = tr_rows[:max_train], va_rows[:max(16, max_train // 10)]
    train, val = Data(tr_rows), Data(va_rows)
    model = _load_causal(path, torch.bfloat16, "cuda")
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    proj = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    names = [n for n, _ in model.named_modules()]
    target = r".*language_model.*\.(" + "|".join(proj) + ")$" if any(".language_model." in n for n in names) else proj
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                             target_modules=target))
    import math
    total = math.ceil(len(train) / 16) * math.ceil(epochs)
    args = TrainingArguments(output_dir=str(out / "ckpt"), num_train_epochs=epochs, learning_rate=lr, lr_scheduler_type="cosine",
                             warmup_steps=max(1, int(0.05 * total)), per_device_train_batch_size=8, per_device_eval_batch_size=8, gradient_accumulation_steps=2,
                             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=True,
                             logging_steps=20, eval_strategy="steps", eval_steps=60, save_strategy="steps", save_steps=60,
                             save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
                             report_to=[], remove_unused_columns=False, seed=1234)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collate,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
    t0 = time.time()
    trainer.train()
    model.save_pretrained(str(out / "adapter"))
    final = trainer.evaluate()
    (out / "train_summary.json").write_text(json.dumps({"n_train": len(train), "n_val": len(val), "eval_loss": final.get("eval_loss"),
                                                            "steps": trainer.state.global_step, "minutes": round((time.time() - t0) / 60, 1),
                                                            "rank": rank, "lr": lr, "epochs": epochs}, indent=1))
    log(stage="train", **json.loads((out / "train_summary.json").read_text()))
    del trainer, model
    import gc
    gc.collect()
    torch.cuda.empty_cache()                 # the prompted stage's vLLM subprocess needs the GPU's memory


def stage_generate(out, manifest, batch=16):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    path = manifest["models"]["gemma4_e4b"]
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = PeftModel.from_pretrained(_load_causal(path, torch.bfloat16, "cuda"), str(out / "adapter")).eval()
    for name in ("agent", "heldout"):
        rows = read_jsonl(out / f"test_{name}.jsonl")
        outs = []
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            enc = tok([chat(tok, r["formal"]) for r in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += [tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in gen]
        write_jsonl(out / f"lora_{name}.jsonl", [{"id": r["id"], "output": o} for r, o in zip(rows, outs)])
    log(stage="generate")
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def stage_prompted(out, manifest, teacher=False):
    from eval.experiments.ps_optional import register_data as RD
    workdir = Path(os.environ.get("TMPDIR", "/tmp"))
    for name in ("agent", "heldout"):
        rows = read_jsonl(out / f"test_{name}.jsonl")
        tmpl = RD.SPOKEN_PROMPT if teacher else INSTRUCTION
        answers = RD.run_vllm(manifest, workdir, [tmpl.format(x=r["formal"]) for r in rows], 300, f"r3_{name}")
        write_jsonl(out / f"prompted_{name}.jsonl", [{"id": r["id"], "output": RD.one_line(a) or ""} for r, a in zip(rows, answers)])
    log(stage="prompted")


def rules_rewrite(text):
    out = []
    for w in text.split():
        core = re.sub(r"[^஀-௿]", "", w)
        new = w
        for f, s in RULES:
            if core == f or (core.endswith(f) and len(f) >= 3):
                new = w.replace(f, s)
                break
        out.append(new)
    return " ".join(out)


def chrf(hyp, ref, n=6, beta=2.0):
    def grams(s, k):
        s = s.replace(" ", "")
        return Counter(s[i:i + k] for i in range(len(s) - k + 1))
    ps, rs = [], []
    for k in range(1, n + 1):
        h, r = grams(hyp, k), grams(ref, k)
        m = sum((h & r).values())
        if sum(h.values()):
            ps.append(m / sum(h.values()))
        if sum(r.values()):
            rs.append(m / sum(r.values()))
    p, r = (np.mean(ps) if ps else 0.0), (np.mean(rs) if rs else 0.0)
    return 0.0 if p + r == 0 else 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def stage_score(out, manifest, meter_run):
    meter = pickle.loads((Path(manifest["remote_workspace"]) / "runs" / meter_run / "out" / "meter.pkl").read_bytes())
    res = {}
    for name in ("agent", "heldout"):
        rows = read_jsonl(out / f"test_{name}.jsonl")
        systems = {"identity": [r["formal"] for r in rows], "rules": [rules_rewrite(r["formal"]) for r in rows]}
        for s in ("lora", "prompted"):
            p = out / f"{s}_{name}.jsonl"
            if p.exists():
                systems[s] = [x["output"] for x in read_jsonl(p)]
        emb = {s: meter["clf"].predict_proba(meter["scaler"].transform(muril_embed(manifest, [t or " " for t in texts])))[:, 1]
               for s, texts in systems.items()}
        res[name] = {}
        for s, texts in systems.items():
            d = {"p_spoken": round(float(np.mean(emb[s])), 4), "spoken_share": round(float(np.mean(emb[s] > 0.5)), 4),
                     "impolite": int(sum(bool(IMPOLITE.search(t or "")) for t in texts)),
                     "length_ratio": round(float(np.mean([len(t or "") / max(1, len(r["formal"])) for t, r in zip(texts, rows)])), 3),
                     "empty": int(sum(not t for t in texts))}
            if name == "agent":
                # the facts of a message are its verbatim anchors (digits, Latin letters, ₹): Sarvam-M wrote the given facts'
                # labels in Tamil ("account ending" -> கணக்கு, "Dr." -> டாக்டர்), so the given strings are not the test
                d["facts_kept"] = round(float(np.mean([set(anchors(r["formal"])) <= set(anchors(t or "")) for t, r in zip(texts, rows)])), 4)
                d["facts_kept_runs"] = round(float(np.mean([set(fact_runs(r["formal"])) <= set(fact_runs(t)) for t, r in zip(texts, rows)])), 4)
                d["fillers_added"] = round(float(np.mean([bool(FILLERS.search(t or "")) and not FILLERS.search(r["formal"])
                                                          for t, r in zip(texts, rows)])), 4)
            else:
                d["chrf"] = round(float(np.mean([chrf(t or "", r["reference"]) for t, r in zip(texts, rows)])), 2)
                d["chrf_items"] = [round(chrf(t or "", r["reference"]), 2) for t, r in zip(texts, rows)]
            res[name][s] = d
    (out / "score.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(stage="score", **{n: {s: {k: v for k, v in d.items() if k != "chrf_items"} for s, d in x.items()} for n, x in res.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-run", required=True)
    p.add_argument("--meter-run", required=True)
    p.add_argument("--stages", default="build,train,generate,prompted,score")
    p.add_argument("--vllm-python", default="/path/to/vllm-env/bin/python")
    p.add_argument("--max-train", type=int, default=0, help="smoke: first N training rows")
    p.add_argument("--clean", action="store_true", help="R3b: monologue targets with standalone fillers removed")
    p.add_argument("--prompted-from", help="reuse this run's prompted Sarvam-M outputs (same test sets)")
    p.add_argument("--agent-run", help="R3c: add the teacher's spoken agent messages of this register_data run")
    p.add_argument("--teacher-prompt", action="store_true", help="R3c: the prompted baseline uses the teacher's prompt")
    p.add_argument("--limit-test", type=int, default=0, help="smoke: first N rows of each test set")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    from eval.experiments.ps_optional import register_data as RD
    RD.VLLM_PY = a.vllm_python
    data = Path(manifest["remote_workspace"]) / "runs" / a.data_run / "out"
    for st in a.stages.split(","):
        t0 = time.time()
        if st == "train" and (a.out / "adapter" / "adapter_config.json").exists():
            log(stage="train", skipped="adapter exists (resumed run)")
            continue
        if st in ("generate", "prompted") and all((a.out / f"{'lora' if st == 'generate' else 'prompted'}_{n}.jsonl").exists()
                                                  for n in ("agent", "heldout")):
            log(stage=st, skipped="outputs exist (resumed run)")
            continue
        if st == "prompted" and a.prompted_from:
            import shutil
            for n in ("agent", "heldout"):
                shutil.copy(Path(manifest["remote_workspace"]) / "runs" / a.prompted_from / "out" / f"prompted_{n}.jsonl", a.out)
            log(stage="prompted", copied_from=a.prompted_from)
            continue
        agent_rows = read_jsonl(Path(manifest["remote_workspace"]) / "runs" / a.agent_run / "out" / "agent_train.jsonl") if a.agent_run else None
        {"build": lambda: stage_build(a.out, data, clean=a.clean, agent_rows=agent_rows), "train": lambda: stage_train(a.out, manifest, max_train=a.max_train),  # noqa: B023 - closure left as written (frozen study)
         "generate": lambda: stage_generate(a.out, manifest), "prompted": lambda: stage_prompted(a.out, manifest, teacher=a.teacher_prompt),
         "score": lambda: stage_score(a.out, manifest, a.meter_run)}[st]()
        if st == "build" and a.limit_test:
            for name in ("agent", "heldout"):
                f = a.out / f"test_{name}.jsonl"
                write_jsonl(f, read_jsonl(f)[:a.limit_test])
        log(stage=st, finished=True, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
