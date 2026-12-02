"""Gemma 4 E4B fine-tuned (LoRA) to choose a short form's meaning (README.md "Phase 3": the LLM chooser, trained).

    python -m frontend.experiments.short_sense_pair.llm_ft --model <dir> --data <contraction.jsonl ...> --out <run dir> [--run k]

llm_choose's prompt (the form between ⟦ ⟧, the form's meanings lettered); the loss is the cross-entropy over the listed
meanings' letters at the answer position, the options in a fresh random order for every example (``rng_for``). Scoring is
llm_choose's: the mean log-probability over the listed and the reversed order. Rows are right-padded and run without an
attention mask: a causal model never attends to the pads after a row's last token, where the answer logit is read (the
left-padding bug of ``frontend/fallback/propose.py`` ``_load_causal`` cannot occur). Writes ``scores_llm_{val,devr,devs}.jsonl``
at the best val macro (finetune.py's format), ``train_log.jsonl``, ``meta.json``; ``--save`` writes the adapter there.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from shared.rng import SEED, rng_for

from . import data, evalsets
from .finetune import _dump, _items, _macro, _views
from .llm_choose import LETTERS, _prompt

TARGETS = r"^(?!.*(vision|audio)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


class Chooser:
    def __init__(self, model_dir: str, dev: str, rank: int, train: bool = True):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoTokenizer

        from frontend.fallback.propose import _load_causal
        self.torch, self.dev = torch, dev
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        base = _load_causal(model_dir, torch.bfloat16, dev, attn="sdpa")
        for p in base.parameters():
            p.requires_grad_(False)
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM")
        self.model = get_peft_model(base, cfg)
        self.letters = [self.tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
        assert len(set(self.letters)) == len(self.letters), self.letters
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def ids(self, v, order) -> list[int]:
        msgs = [{"role": "user", "content": _prompt(v, order)}]
        try:
            p = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            p = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok(p, add_special_tokens=False)["input_ids"]

    def letter_logits(self, rows: list[list[int]]):
        """(n, 4) logits of the letters A-D at each row's last token"""
        torch = self.torch
        L = max(len(r) for r in rows)
        ii = torch.tensor([r + [self.pad] * (L - len(r)) for r in rows], device=self.dev)
        last = torch.tensor([len(r) - 1 for r in rows], device=self.dev)
        logits = self.model(input_ids=ii).logits
        return logits[torch.arange(len(rows), device=self.dev), last][:, self.letters].float()

    def score(self, views, batch: int = 16) -> list[float]:
        """per candidate (meaning) of every view: the mean log-probability over the listed and the reversed order"""
        torch = self.torch
        jobs = []                                   # (view index, order)
        for k, v in enumerate(views):
            senses = [c["sense"] for c in v["cands"]]
            jobs += [(k, senses), (k, senses[::-1])]
        per = [{c["sense"]: 0.0 for c in v["cands"]} for v in views]
        self.model.eval()
        with torch.no_grad():
            for s in range(0, len(jobs), batch):
                chunk = jobs[s: s + batch]
                lg = self.letter_logits([self.ids(views[k], order) for k, order in chunk])
                for (k, order), row in zip(chunk, lg):
                    lp = torch.log_softmax(row[: len(order)], -1).tolist()
                    for j, sense in enumerate(order):
                        per[k][sense] += lp[j] / 2
        self.model.train()
        return [per[k][c["sense"]] for k, v in enumerate(views) for c in v["cands"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    import torch
    tag = (f"run{a.run}",)
    torch.manual_seed(rng_for("short_sense_pair", "llm_ft", "torch", *tag).randrange(2**31))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = {s: [r for p in a.data for r in data.load(s, Path(p))] for s in ("train", "val")}
    train, val = _views(_items(rows["train"]), True), _views(_items(rows["val"]), True)
    evals = {"devr": _views(evalsets.devr(), True), "devs": _views(evalsets.devs(), True)}
    if a.smoke:
        train, val = train[:64], val[:32]
        evals = {k: v[:24] for k, v in evals.items()}
    ch = Chooser(a.model, dev, a.rank)
    params = [p for p in ch.model.parameters() if p.requires_grad]
    steps = max(1, int(a.epochs * len(train) / a.batch)) if not a.smoke else 8
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    rng = rng_for("short_sense_pair", "llm_ft", *tag)
    order: list[int] = []
    best, best_step = -1.0, 0
    log = (out / "train_log.jsonl").open("w", encoding="utf-8")
    every = 4 if a.smoke else a.eval_every
    t0 = time.time()
    ch.model.train()
    print(json.dumps(dict(train=len(train), val=len(val), steps=steps, trainable=sum(p.numel() for p in params))), flush=True)
    for step in range(1, steps + 1):
        if len(order) < a.batch:
            nxt = list(range(len(train))); rng.shuffle(nxt); order += nxt
        batch = [train[k] for k in order[: a.batch]]
        del order[: a.batch]
        seqs, golds, ns = [], [], []
        for v in batch:
            senses = [c["sense"] for c in v["cands"]]
            rng.shuffle(senses)
            seqs.append(ch.ids(v, senses)); golds.append(senses.index(v["gold"])); ns.append(len(senses))
        lg = ch.letter_logits(seqs)
        mask = torch.tensor([[j < n for j in range(len(LETTERS))] for n in ns], device=dev)
        loss = torch.nn.functional.cross_entropy(lg.masked_fill(~mask, -1e4), torch.tensor(golds, device=dev))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % every == 0 or step == steps:
            vs = ch.score(val)
            rec = dict(step=step, loss=loss.item(), s=round(time.time() - t0, 1), val_llm=_macro(val, vs),
                       mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev == "cuda" else None)
            if rec["val_llm"] > best:
                best, best_step, rec["new_best_llm"] = rec["val_llm"], step, True
                t1, n = time.time(), 0
                for name, ev in evals.items():
                    _dump(out / f"scores_llm_{name}.jsonl", ev, ch.score(ev), step)
                    n += len(ev)
                _dump(out / "scores_llm_val.jsonl", val, vs, step)
                rec["ms_per_form"] = round(1000 * (time.time() - t1) / max(1, n), 1)
                if a.save:
                    ch.model.save_pretrained(out / "best_llm")
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
    (out / "meta.json").write_text(json.dumps(dict(model=a.model, arch="llm_ft", heads=["llm"], best_val={"llm": best},
                                                   best_step=best_step, steps=steps, batch=a.batch, lr=a.lr, rank=a.rank,
                                                   epochs=a.epochs, train=len(train), val=len(val), data=a.data, run=a.run,
                                                   seed=SEED, targets=TARGETS), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
