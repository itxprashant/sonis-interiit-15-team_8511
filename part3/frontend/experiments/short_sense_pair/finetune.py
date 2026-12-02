"""MuRIL fine-tuned to pick a short form's meaning (README.md, phases 1-3).

    python -m frontend.experiments.short_sense_pair.finetune --arch pair|gloss|span --data <jsonl ...> --model <muril dir> --out <dir>

Architectures (each gives every candidate one score per head; the heads are trained together):
- ``pair`` (phase 1's pair_ft): ``[CLS] reply [SEP] candidate reply [SEP]``; ``cos`` = scale x cosine(form vector in segment A,
  candidate vector in segment B) (last layer, mean over the span's subwords), ``cls`` = a linear head on [CLS].
- ``gloss`` (GlossBERT-like): ``[CLS] reply [SEP] meaning word [SEP]``; the same two heads, segment B the word alone.
- ``span``: one pass over the reply; ``lin`` = a linear layer from the form vector to the 25 meanings, ``proto`` = scale x
  cosine(form vector, a learned vector per meaning, started from MuRIL's vector of the meaning word; BEM-like). ``--pool``
  picks the form vector (span mean, [CLS], both concatenated); ``--mask-form`` writes [MASK] for the form (context only).
``--mark`` puts double quotes around the form in the reply (target marking). Loss: cross-entropy over the form's candidates per
head, the gold meaning's spellings summed (log-sum-exp; ``gloss`` / ``span`` keep one candidate per meaning). Embeddings
frozen. The step of each head is the one with the best val macro accuracy (over meanings); at each new best the eval sets are
scored with that head (and, with ``--save``, the model is written to ``best_<head>/``). ``--model tagger:<ckpt.pt>@<muril dir>``
starts from the tagger's encoder.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from shared.rng import SEED, rng_for

from . import data, evalsets
from .encode import view


def _items(rows):
    return [dict(id=r["id"], set="contraction", split=r["split"], key=r["key"], sense=r["sense"], words=r["text"].split(),
                 i=r["i"]) for r in rows]


def _encoder(name: str, device: str):
    """(tokenizer, MuRIL encoder); ``tagger:<ckpt.pt>@<muril dir>`` loads the tagger's encoder weights (``enc.*``)"""
    import torch
    from transformers import AutoModel, AutoTokenizer
    if name.startswith("tagger:"):
        ckpt, _, base = name[len("tagger:"):].partition("@")
        bert = AutoModel.from_pretrained(base, add_pooling_layer=False)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        enc = {k[4:]: v for k, v in state.items() if k.startswith("enc.") and not k.startswith("enc.pooler.")}
        missing, unexpected = bert.load_state_dict(enc, strict=False)
        assert not unexpected and all("position_ids" in m for m in missing), (missing, unexpected)
        return AutoTokenizer.from_pretrained(base), bert.to(device)
    return AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name, add_pooling_layer=False).to(device)


def _span_mask(enc, spans, seq: int, torch):
    """(n, L) float mask of the subwords of segment ``seq`` that overlap each row's character span"""
    offs = enc["offset_mapping"].tolist()
    n, L = enc["input_ids"].shape
    m = torch.zeros((n, L))
    for r in range(n):
        sid = enc.sequence_ids(r)
        for t, (x, y) in enumerate(offs[r]):
            if y > x and sid[t] == seq and x < spans[r][1] and y > spans[r][0]:
                m[r, t] = 1
    return m


LORA_TARGETS = ["query", "key", "value", "dense"]   # in a BERT layer, "dense" = attention output, intermediate, output


def lora_wrap(bert, top: int, rank: int):
    """``bert`` frozen, LoRA adapters (rank, alpha 2 x rank, dropout 0.1) on its top ``top`` layers (README phase 5)"""
    from peft import LoraConfig, get_peft_model
    n = bert.config.num_hidden_layers
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.1, target_modules=LORA_TARGETS,
                     layers_to_transform=list(range(n - top, n)), layers_pattern="layer")
    return get_peft_model(bert, cfg)


def _inputs(enc, device):
    return {k: enc[k].to(device) for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc}


def _mean(h, m):
    return (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)


class PairScorer:
    heads = ("cos", "cls")

    def __init__(self, name: str, device: str, arch: str = "pair"):
        import torch
        self.torch, self.device, self.arch = torch, device, arch
        self.tok, self.bert = _encoder(name, device)
        for p in self.bert.embeddings.parameters():
            p.requires_grad = False
        self.head = torch.nn.Linear(self.bert.config.hidden_size, 1).to(device)
        self.log_scale = torch.nn.Parameter(torch.tensor(math.log(20.0), device=device))

    def head_params(self):
        return list(self.head.parameters()) + [self.log_scale]

    def state(self):
        return {"head": self.head.state_dict(), "log_scale": self.log_scale.detach().cpu(), "arch": self.arch}

    def run(self, views: list[dict]):
        """-> {head: scores}, one score per candidate of every view, in order"""
        torch = self.torch
        a, b, sa, sb = [], [], [], []
        for v in views:
            for c in v["cands"]:
                a.append(v["text"]); sa.append(v["span"])
                if self.arch == "gloss":
                    b.append(c["sense"]); sb.append((0, len(c["sense"])))
                else:
                    b.append(c["text"]); sb.append(c["span"])
        enc = self.tok(a, b, return_offsets_mapping=True, truncation=True, max_length=512, padding=True, return_tensors="pt")
        ma = _span_mask(enc, sa, 0, torch).to(self.device)
        mb = _span_mask(enc, sb, 1, torch).to(self.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            h = self.bert(**_inputs(enc, self.device)).last_hidden_state
        h = h.float()
        cos = torch.nn.functional.cosine_similarity(_mean(h, ma), _mean(h, mb), dim=-1) * self.log_scale.exp()
        return {"cos": cos, "cls": self.head(h[:, 0]).squeeze(-1)}


class SpanScorer:
    """one pass over the reply; the form vector scored by a linear layer over the 25 meanings and by meaning prototypes"""
    heads = ("lin", "proto")

    def __init__(self, name: str, device: str, pool: str = "span", mask_form: bool = False):
        import torch
        from frontend.planner.sense_mlm import families
        self.torch, self.device, self.pool, self.mask_form = torch, device, pool, mask_form
        self.tok, self.bert = _encoder(name, device)
        for p in self.bert.embeddings.parameters():
            p.requires_grad = False
        self.senses = sorted({s for fam in families().values() for s in fam})
        self.index = {s: k for k, s in enumerate(self.senses)}
        H = self.bert.config.hidden_size * (2 if pool == "span+cls" else 1)
        self.lin = torch.nn.Linear(H, len(self.senses)).to(device)
        with torch.no_grad():                    # prototypes start at MuRIL's vector of each meaning word, pooled as the form is
            enc = self.tok(self.senses, return_offsets_mapping=True, padding=True, return_tensors="pt")
            m = _span_mask(enc, [(0, len(s)) for s in self.senses], 0, torch).to(device)
            h = self.bert(**_inputs(enc, device)).last_hidden_state.float()
        self.proto = torch.nn.Parameter(self._pool(h, m).clone())
        self.log_scale = torch.nn.Parameter(torch.tensor(math.log(20.0), device=device))

    def _pool(self, h, m):
        torch = self.torch
        if self.pool == "cls":
            return h[:, 0]
        f = _mean(h, m)
        return torch.cat([f, h[:, 0]], -1) if self.pool == "span+cls" else f

    def head_params(self):
        return list(self.lin.parameters()) + [self.proto, self.log_scale]

    def state(self):
        return {"lin": self.lin.state_dict(), "proto": self.proto.detach().cpu(), "log_scale": self.log_scale.detach().cpu(),
                "senses": self.senses, "pool": self.pool, "mask_form": self.mask_form, "arch": "span"}

    def run(self, views: list[dict]):
        torch = self.torch
        texts, spans = [], []
        for v in views:
            t, (x, y) = v["text"], v["span"]
            if self.mask_form:
                t, y = t[:x] + self.tok.mask_token + t[y:], x + len(self.tok.mask_token)
            texts.append(t); spans.append((x, y))
        enc = self.tok(texts, return_offsets_mapping=True, truncation=True, max_length=512, padding=True, return_tensors="pt")
        m = _span_mask(enc, spans, 0, torch).to(self.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            h = self.bert(**_inputs(enc, self.device)).last_hidden_state
        f = self._pool(h.float(), m)
        lin = self.lin(f)
        proto = (torch.nn.functional.normalize(f, dim=-1) @ torch.nn.functional.normalize(self.proto, dim=-1).T) * self.log_scale.exp()
        rows = [(k, self.index[c["sense"]]) for k, v in enumerate(views) for c in v["cands"]]
        r = torch.tensor([x for x, _ in rows], device=self.device)
        c = torch.tensor([y for _, y in rows], device=self.device)
        return {"lin": lin[r, c], "proto": proto[r, c]}


def _loss(scores, views, torch, kd: float = 0.0, temp: float = 1.0):
    """cross-entropy over the form's meanings (a meaning's score: the logsumexp of its spellings' scores); with ``kd`` > 0
    and a view's ``teacher`` ({meaning: probability}), (1 - kd) x that + kd x the cross-entropy to the teacher's distribution,
    the student's scores divided by ``temp`` and that term times temp^2 (Hinton et al. 2015; temp 1 = no change). A
    ``transfer`` view (a row only the teacher labelled, README phase 4b ``kdX``) gets the teacher's term alone."""
    out, k = [], 0
    for v in views:
        n = len(v["cands"])
        s = scores[k: k + n]
        z = torch.logsumexp(s, 0)
        gold = torch.tensor([c["sense"] == v["gold"] for c in v["cands"]], device=s.device)
        ce = z - torch.logsumexp(s[gold], 0)
        q = v.get("teacher") if kd > 0 else None
        if q:
            soft, zt = [], torch.logsumexp(s / temp, 0)
            for sense, p in q.items():
                m = torch.tensor([c["sense"] == sense for c in v["cands"]], device=s.device)
                if p > 0 and bool(m.any()):
                    soft.append(p * (zt - torch.logsumexp(s[m] / temp, 0)))
            st = torch.stack(soft).sum() * temp ** 2
            ce = st if v.get("transfer") else (1 - kd) * ce + kd * st
        out.append(ce)
        k += n
    return torch.stack(out).mean()


def _teacher(paths: list[str], temp: float = 1.0) -> dict[str, dict[str, float]]:
    """{item id: {meaning: probability}} from llm_vllm's or chooser.py teacher's score files (the scores renormalised over the
    form's meanings, divided by ``temp`` first)"""
    by: dict[str, dict[str, float]] = {}
    for p in paths:
        for line in Path(p).open(encoding="utf-8"):
            r = json.loads(line)
            e = by.setdefault(r["id"], {})
            e[r["sense"]] = max(e.get(r["sense"], -math.inf), float(r["score"]))
    out = {}
    for i, e in by.items():
        z = max(e.values())
        w = {s: math.exp((v - z) / temp) for s, v in e.items()}
        t = sum(w.values())
        out[i] = {s: x / t for s, x in w.items()}
    return out


def _mark(v):
    """double quotes around the form in the reply (the candidates' texts are left as they are)"""
    x, y = v["span"]
    v["text"] = v["text"][:x] + '"' + v["text"][x:y] + '"' + v["text"][y:]
    v["span"] = (x + 1, y + 1)
    return v


def _views(items, one_per_sense: bool = False, mark: bool = False):
    out = []
    for it in items:
        v = view(it)
        if v is None:
            continue
        if one_per_sense:                        # gloss / span score a meaning, not a spelling: one candidate per meaning
            seen: set[str] = set()
            v["cands"] = [c for c in v["cands"] if not (c["sense"] in seen or seen.add(c["sense"]))]
        if mark:
            _mark(v)
        v["gold"], v["id"], v["key"], v["item"] = it["sense"], it["id"], it["key"], it
        out.append(v)
    return out


def score_views(model, views, batch: int = 16) -> dict[str, list[float]]:
    torch = model.torch
    model.bert.eval()
    out: dict[str, list[float]] = {h: [] for h in model.heads}
    with torch.no_grad():
        for s in range(0, len(views), batch):
            for h, x in model.run(views[s: s + batch]).items():
                out[h] += x.tolist()
    model.bert.train()
    return out


def _macro(views, scores):
    by: dict[str, list[int]] = {}
    k = 0
    for v in views:
        n = len(v["cands"])
        best: dict[str, float] = {}
        for c, s in zip(v["cands"], scores[k: k + n]):
            best[c["sense"]] = max(best.get(c["sense"], -1e9), s)
        k += n
        by.setdefault(v["gold"], []).append(max(best, key=best.get) == v["gold"])
    return 100 * sum(sum(x) / len(x) for x in by.values()) / len(by)


def _dump(path: Path, views, scores, step):
    with path.open("w", encoding="utf-8") as fh:
        k = 0
        for v in views:
            for c in v["cands"]:
                it = v["item"]
                fh.write(json.dumps(dict(id=v["id"], set=it["set"], split=it["split"], key=v["key"], gold=v["gold"], sense=c["sense"],
                                         word=c["word"], score=scores[k], step=step, how=it.get("how"), family=it.get("family"),
                                         pair=it.get("pair")), ensure_ascii=False, sort_keys=True) + "\n")
                k += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+", help="contraction-format jsonl files (human, gemma); rows concatenated")
    ap.add_argument("--arch", default="pair", choices=("pair", "gloss", "span"))
    ap.add_argument("--pool", default="span", choices=("span", "cls", "span+cls"), help="span arch: the form vector")
    ap.add_argument("--mask-form", action="store_true", help="span arch: [MASK] in place of the form (context only)")
    ap.add_argument("--mark", action="store_true", help="double quotes around the form in the reply")
    ap.add_argument("--run", type=int, default=0, help="0 = the first runs' data order and init; k > 0 = rng_for(..., f'run{k}')")
    ap.add_argument("--ema", type=float, default=0.0, help="> 0: evaluate and save an exponential moving average of the weights")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=16, help="items (forms) per step")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, help="learning rate of the heads (default: --lr)")
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save", action="store_true", help="write the model at each head's best step to <out>/best_<head>")
    ap.add_argument("--teacher", nargs="*", default=[], help="llm_vllm score files of the train rows (README 'Added ~05:00')")
    ap.add_argument("--kd", type=float, default=0.0, help="weight of the teacher's cross-entropy (0 = gold only, 1 = teacher only)")
    ap.add_argument("--kd-temp", type=float, default=1.0, help="distillation temperature (teacher and student; the term x T^2)")
    ap.add_argument("--transfer", nargs="*", default=[], help="contraction-format files whose rows (every split) train on the "
                    "teacher's distribution alone (README phase 4b kdX); every one needs a teacher row")
    ap.add_argument("--lora-top", type=int, default=0, help="> 0: MuRIL frozen, LoRA adapters on its top N layers (README phase 5)")
    ap.add_argument("--lora-r", type=int, default=16, help="LoRA rank (alpha = 2 x rank)")
    a = ap.parse_args()
    if a.transfer and not (a.teacher and a.kd > 0):
        ap.error("--transfer rows train on the teacher alone: give --teacher and --kd > 0")
    import torch
    tag = () if a.run == 0 else (f"run{a.run}",)
    torch.manual_seed(SEED if a.run == 0 else rng_for("short_sense_pair", "torch", *tag).randrange(2**31))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = {s: [r for p in a.data for r in data.load(s, Path(p))] for s in ("train", "val")}
    one = a.arch != "pair"
    train = _views(_items(rows["train"]), one, a.mark)
    xfer = _views(_items([r for p in a.transfer for r in data.load(None, Path(p))]), one, a.mark)
    for v in xfer:
        v["transfer"] = True
    train += xfer
    val = _views(_items(rows["val"]), one, a.mark)
    evals = {"devs": _views(evalsets.devs(), one, a.mark), "devr": _views(evalsets.devr(), one, a.mark)}
    if a.teacher:
        teach = _teacher(a.teacher, a.kd_temp)
        for v in train:
            if v["id"] in teach:
                v["teacher"] = teach[v["id"]]
        assert all("teacher" in v for v in xfer), "a transfer row has no teacher row"
        print(json.dumps(dict(teacher_rows=len(teach), train_with_teacher=sum("teacher" in v for v in train), train=len(train),
                              transfer=len(xfer),
                              teacher_disagrees=sum(max(v["teacher"], key=v["teacher"].get) != v["gold"] for v in train if "teacher" in v))),
              flush=True)
    if a.smoke:
        train, val = train[:96], val[:48]
        evals = {k: v[:32] for k, v in evals.items()}
    model = SpanScorer(a.model, dev, a.pool, a.mask_form) if a.arch == "span" else PairScorer(a.model, dev, a.arch)
    if a.lora_top:
        model.bert = lora_wrap(model.bert, a.lora_top, a.lora_r)
        model.lora = dict(top=a.lora_top, r=a.lora_r, base=a.model)
        n_train = sum(p.numel() for p in model.bert.parameters() if p.requires_grad)
        print(json.dumps(dict(lora_top=a.lora_top, lora_r=a.lora_r, adapter_params=n_train)), flush=True)
    steps =max(1, int(a.epochs * len(train) / a.batch)) if not a.smoke else 6
    enc_params = [p for p in model.bert.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr}, {"params": model.head_params(), "lr": a.head_lr or a.lr}],
                            weight_decay=0.01)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    rng = rng_for("short_sense_pair", "finetune", *tag)
    params = enc_params + model.head_params()
    ema = [p.detach().clone() for p in params] if a.ema > 0 else None

    class _swap:                         # evaluate / save with the EMA weights, then put the trained ones back
        def __enter__(self):
            if ema is not None:
                self.keep = [p.detach().clone() for p in params]
                for p, e in zip(params, ema):
                    p.data.copy_(e)

        def __exit__(self, *exc):
            if ema is not None:
                for p, k in zip(params, self.keep):
                    p.data.copy_(k)
    order: list[int] = []
    best = {h: -1.0 for h in model.heads}
    log = (out / "train_log.jsonl").open("w", encoding="utf-8")
    every = 3 if a.smoke else a.eval_every
    t0 = time.time()
    model.bert.train()
    for step in range(1, steps + 1):
        if len(order) < a.batch:
            nxt = list(range(len(train))); rng.shuffle(nxt); order += nxt
        batch = [train[k] for k in order[: a.batch]]
        del order[: a.batch]
        loss = sum(_loss(x, batch, torch, a.kd, a.kd_temp) for x in model.run(batch).values())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if ema is not None:
            with torch.no_grad():
                for p, e in zip(params, ema):
                    e.mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
        if step % every == 0 or step == steps:
            with _swap():
                rec = _evaluate(model, val, evals, best, step, loss.item(), out, a.save, time.time() - t0, dev)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
    (out / "meta.json").write_text(json.dumps(dict(steps=steps, batch=a.batch, lr=a.lr, head_lr=a.head_lr or a.lr, epochs=a.epochs,
                                                   train=len(train), val=len(val), best_val=best, device=dev, seed=SEED, run=a.run,
                                                   ema=a.ema, data=a.data, arch=a.arch, pool=a.pool, mask_form=a.mask_form,
                                                   mark=a.mark, model=a.model, heads=list(model.heads), teacher=a.teacher,
                                                   kd=a.kd, kd_temp=a.kd_temp, transfer=a.transfer,
                                                   transfer_rows=len(xfer), lora_top=a.lora_top,
                                                   lora_r=a.lora_r if a.lora_top else None), indent=1),
                                   encoding="utf-8")


def _evaluate(model, val, evals, best, step, loss, out: Path, save: bool, seconds: float, dev: str) -> dict:
    """val macro per head; at a head's new best, score the eval sets with it (and save the model)"""
    torch = model.torch
    vs = score_views(model, val)
    rec = dict(step=step, loss=loss, s=round(seconds, 1), scale=model.log_scale.exp().item(),
               mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev == "cuda" else None)
    for head in model.heads:
        rec[f"val_{head}"] = v = _macro(val, vs[head])
        if v <= best[head]:
            continue
        best[head] = v
        rec[f"new_best_{head}"] = True
        t1 = time.time()
        n_forms = 0
        for name, ev in evals.items():
            _dump(out / f"scores_{head}_{name}.jsonl", ev, score_views(model, ev)[head], step)
            n_forms += len(ev)
        _dump(out / f"scores_{head}_val.jsonl", val, vs[head], step)
        rec[f"ms_per_form_{head}"] = round(1000 * (time.time() - t1) / max(1, n_forms), 2)
        if save:
            d = out / f"best_{head}"
            model.bert.save_pretrained(d)                  # with LoRA: the adapter only (adapter_config.json)
            model.tok.save_pretrained(d)
            torch.save(dict(model.state(), lora=getattr(model, "lora", None)), d / "heads.pt")
            (d / "scorer.json").write_text(json.dumps(dict(step=step, head=head, val_macro=v, scale=model.log_scale.exp().item(),
                                                           window_words=40)), encoding="utf-8")
    return rec


if __name__ == "__main__":
    main()
