"""Phase 4c (README "Phase 4"): the same weights as ``frontend/planner/sense_pair.py``, run faster. Study code; nothing here
is wired in.

    python -m frontend.experiments.short_sense_pair.fast check                       # the stacked encoder against HF BertModel (tiny random model, CPU)
    python -m frontend.experiments.short_sense_pair.fast speed --weights DIR --out J  # every variant on dev-R tune + eval validation
    submit -v STAGE=speed,OUT=$W/short_sense_pair/speed/gpu.json frontend/experiments/short_sense_pair/chooser.sh   # on the cluster

The engine (``Stacked``): the parts of one architecture (B: 3 span parts, 3 pair parts) read the same tokens, so their
encoders run as one. Each projection's weights are stacked along a leading part axis and applied with one batched matmul
(``baddbmm``) for all parts; the embeddings (frozen in training, the same in every part) run once. The forward is written
out (embeddings, 12 x [fused QKV, ``scaled_dot_product_attention``, output, LayerNorm, GELU MLP, LayerNorm]) so that it has
no host sync and no data-dependent branch, which is what a CUDA graph needs. Precision mimics the runtime's bf16 autocast:
matmuls and attention in bf16, the residual stream, LayerNorm and the embeddings in fp32 (``dtype=torch.float32`` = all fp32).
``Graphs`` captures one CUDA graph per (rows, tokens) bucket and replays it; inputs are padded to the bucket (padded keys
are masked, padded rows are dropped), which changes the numbers only as a different batch shape does.

Variants timed (one reply per call, the form's mix as ``SensePair.read`` returns it): ``eager`` (the runtime as wired),
``eager_fp32``, ``stacked`` (no graphs), ``graphs`` (stacked + CUDA graphs), on the CPU ``eager`` and ``stacked`` in fp32.
A variant passes when every form's top meaning and every ``first_rf`` decision equal ``eager``'s; the largest difference
of a mixed log-probability is stated. The first variant named is the reference (``--variants eager_fp32 stacked_fp32
graphs_fp32 eager``: the all-fp32 read, README "Added 1 Dec ~16:22").
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

L_BUCKETS = (32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 448, 512)
B_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def _bucket(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    return n


class Stacked:
    """P HF ``BertModel`` encoders of the same shape (shared embeddings) as one batched model on ``device``"""

    def __init__(self, berts: list, device: str, dtype=None):
        import torch
        self.torch, self.device = torch, device
        self.dtype = dtype if dtype is not None else (torch.bfloat16 if device.startswith("cuda") else torch.float32)
        c = berts[0].config
        pe = getattr(c, "position_embedding_type", "absolute")
        assert pe == "absolute" and c.hidden_act == "gelu", (pe, c.hidden_act)
        self.P, self.H, self.nh, self.eps = len(berts), c.hidden_size, c.num_attention_heads, c.layer_norm_eps
        e = berts[0].embeddings
        for b in berts[1:]:                                   # the embeddings were frozen in training: one copy for all parts
            for (n, x), (_, y) in zip(e.state_dict().items(), b.embeddings.state_dict().items()):
                assert torch.equal(x.cpu(), y.cpu()), f"part embeddings differ: {n}"
        f32 = dict(device=device, dtype=torch.float32)
        self.word = e.word_embeddings.weight.detach().to(**f32)
        self.pos = e.position_embeddings.weight.detach().to(**f32)
        self.type = e.token_type_embeddings.weight.detach().to(**f32)
        self.eln = (e.LayerNorm.weight.detach().to(**f32), e.LayerNorm.bias.detach().to(**f32))
        mm = dict(device=device, dtype=self.dtype)

        def st(get, **kw):
            return torch.stack([get(b).detach() for b in berts]).to(**kw)
        self.layers = []
        for i in range(c.num_hidden_layers):
            def lay(b, i=i):
                return b.encoder.layer[i]
            a = lambda b: lay(b).attention                                     # noqa: E731
            self.layers.append(dict(
                wqkv=st(lambda b: torch.cat([a(b).self.query.weight, a(b).self.key.weight, a(b).self.value.weight]).T, **mm),
                bqkv=st(lambda b: torch.cat([a(b).self.query.bias, a(b).self.key.bias, a(b).self.value.bias])[None], **mm),
                wo=st(lambda b: a(b).output.dense.weight.T, **mm), bo=st(lambda b: a(b).output.dense.bias[None], **mm),
                g1=st(lambda b: a(b).output.LayerNorm.weight[None], **f32), c1=st(lambda b: a(b).output.LayerNorm.bias[None], **f32),
                w1=st(lambda b: lay(b).intermediate.dense.weight.T, **mm), b1=st(lambda b: lay(b).intermediate.dense.bias[None], **mm),
                w2=st(lambda b: lay(b).output.dense.weight.T, **mm), b2=st(lambda b: lay(b).output.dense.bias[None], **mm),
                g2=st(lambda b: lay(b).output.LayerNorm.weight[None], **f32), c2=st(lambda b: lay(b).output.LayerNorm.bias[None], **f32)))
            for k in ("wqkv", "wo", "w1", "w2"):                              # row-major (P, in, out) for baddbmm
                self.layers[-1][k] = self.layers[-1][k].contiguous()

    def __call__(self, ids, tt, mask):
        """ids, token types (B, L) long, mask (B, L) bool -> last hidden states (P, B, L, H) fp32"""
        torch, F = self.torch, self.torch.nn.functional
        P, H, nh = self.P, self.H, self.nh
        B, L = ids.shape
        x = self.word[ids] + self.type[tt] + self.pos[:L]
        x = F.layer_norm(x, (H,), *self.eln, self.eps)
        x = x.reshape(1, B * L, H).expand(P, B * L, H)
        am = mask[:, None, None, :].repeat(P, 1, 1, 1)                        # (P*B, 1, 1, L): True = attend
        dt = self.dtype
        for w in self.layers:
            qkv = torch.baddbmm(w["bqkv"], x.to(dt), w["wqkv"])               # (P, B*L, 3H)
            q, k, v = qkv.view(P * B, L, 3, nh, H // nh).permute(2, 0, 3, 1, 4).unbind(0)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=am)        # (P*B, nh, L, d)
            o = torch.baddbmm(w["bo"], o.transpose(1, 2).reshape(P, B * L, H), w["wo"])
            x = F.layer_norm(o.float() + x, (H,), eps=self.eps) * w["g1"] + w["c1"]
            h = F.gelu(torch.baddbmm(w["b1"], x.to(dt), w["w1"]))
            h = torch.baddbmm(w["b2"], h, w["w2"])
            x = F.layer_norm(h.float() + x, (H,), eps=self.eps) * w["g2"] + w["c2"]
        return x.view(P, B, L, H)


class Graphs:
    """``Stacked`` behind one CUDA graph per (rows, tokens) bucket, captured on first use. The graphs share one memory pool:
    a graph's output is read before the next replay, so a later graph may reuse its memory"""

    def __init__(self, enc: Stacked):
        self.enc, self.g, self.torch = enc, {}, enc.torch
        self.pool = enc.torch.cuda.graph_pool_handle()

    def _capture(self, B: int, L: int):
        torch = self.torch
        dev = self.enc.device
        ids = torch.zeros((B, L), dtype=torch.long, device=dev)
        tt = torch.zeros((B, L), dtype=torch.long, device=dev)
        mask = torch.zeros((B, L), dtype=torch.bool, device=dev)
        mask[:, 0] = True
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(2):
                self.enc(ids, tt, mask)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(g, pool=self.pool):
            out = self.enc(ids, tt, mask)
        return g, ids, tt, mask, out

    def __call__(self, ids, tt, mask):
        B, L = ids.shape
        key = (_bucket(B, B_BUCKETS), _bucket(L, L_BUCKETS))
        if key not in self.g:
            self.g[key] = self._capture(*key)
        g, sids, stt, smask, out = self.g[key]
        sids.zero_(); stt.zero_(); smask.zero_(); smask[:, 0] = True
        sids[:B, :L] = ids; stt[:B, :L] = tt; smask[:B, :L] = mask
        g.replay()
        return out[:, :B, :L]


class Group:
    """the parts of ``SensePair`` that read the same tokens (same arch, head, marking, masking, pooling), run as one"""

    def __init__(self, parts: list, graphs: bool, dtype=None):
        import torch
        p0 = parts[0]
        self.torch, self.parts, self.p0, self.device = torch, parts, p0, p0.device
        self.arch, self.head = p0.arch, p0.head
        enc = Stacked([p.bert for p in parts], self.device, dtype)
        self.enc = Graphs(enc) if graphs else enc
        self.w = torch.stack([p.w for p in parts]).float()                    # span proto (P, S, H) / pair cls (P, 1, H)
        self.b = torch.stack([p.b.reshape(-1) for p in parts]).float()        # span proto: scale (P, 1); pair: bias (P, 1)

    def _run(self, enc):
        torch = self.torch
        ids = enc["input_ids"].to(self.device)
        tt = enc["token_type_ids"].to(self.device) if "token_type_ids" in enc else torch.zeros_like(ids)
        mask = enc["attention_mask"].to(self.device).bool()
        with torch.inference_mode():
            return self.enc(ids, tt, mask)

    def scores(self, views: list[dict]) -> list[list[tuple[dict, dict]]]:
        """per part, per view: ({meaning: score}, {spelling: score}), as ``_Part.scores``"""
        torch, F, p0 = self.torch, self.torch.nn.functional, self.p0
        from frontend.planner.sense_pair import MAXLEN
        kw = dict(return_offsets_mapping=True, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        if self.arch == "span":
            texts, spans = [], []
            for v in views:
                t, (x, y) = v["text"], v["span"]
                if p0.mask_form:
                    t, y = t[:x] + p0.tok.mask_token + t[y:], x + len(p0.tok.mask_token)
                texts.append(t); spans.append((x, y))
            enc = p0.tok(texts, **kw)
            h = self._run(enc)                                                # (P, B, L, H)
            m = p0._span_mask(enc, spans)                                     # (B, L)
            with torch.inference_mode():
                if p0.pool == "cls":
                    f = h[:, :, 0]
                else:
                    f = (h * m[None, :, :, None]).sum(2) / m.sum(1)[None, :, None].clamp(min=1)
                    if p0.pool == "span+cls":
                        f = torch.cat([f, h[:, :, 0]], -1)
                if self.head == "proto":
                    s = (F.normalize(f, dim=-1) @ F.normalize(self.w, dim=-1).transpose(1, 2)) * self.b[:, :, None]
                else:
                    s = f @ self.w.transpose(1, 2) + self.b[:, None, :]
                s = s.tolist()
            return [[({c["sense"]: s[p][k][p0.index[c["sense"]]] for c in v["cands"]}, {}) for k, v in enumerate(views)]
                    for p in range(len(self.parts))]
        a, b, own = [], [], []
        for k, v in enumerate(views):
            t = v["text"]
            if p0.mark:
                x, y = v["span"]
                t = t[:x] + '"' + t[x:y] + '"' + t[y:]
            for c in v["cands"]:
                a.append(t); b.append(c["text"]); own.append((k, c["sense"], c["word"]))
        h = self._run(p0.tok(a, b, **kw))
        with torch.inference_mode():
            s = ((h[:, :, 0] * self.w).sum(-1) + self.b).tolist()            # (P, rows): w (P, 1, H) broadcast over rows
        res = []
        for p in range(len(self.parts)):
            out: list[tuple[dict, dict]] = [({}, {}) for _ in views]
            for (k, sense, word), x in zip(own, s[p]):
                by, sp = out[k]
                by[sense] = max(by.get(sense, -math.inf), x)
                sp[word] = x
            res.append(out)
        return res


class Fast:
    """``SensePair.read`` with the parts run by groups (``Group``); the mix and the pick rule are SensePair's own"""

    def __init__(self, sp, graphs: bool, dtype=None):
        groups: dict[tuple, list[int]] = {}
        for k, p in enumerate(sp.parts):
            key = (p.arch, p.head, p.mark, getattr(p, "mask_form", None), getattr(p, "pool", None))
            groups.setdefault(key, []).append(k)
        self.sp, self.order = sp, [k for ks in groups.values() for k in ks]
        self.groups = [Group([sp.parts[k] for k in ks], graphs, dtype) for ks in groups.values()]

    def read(self, words: list[str], targets: dict[int, tuple]):
        from frontend.planner.sense_pair import _view
        idx = sorted(targets)
        views = [_view(words, i, targets[i]) for i in idx]
        each_g = [e for g in self.groups for e in g.scores(views)]
        each = [None] * len(each_g)
        for k, e in zip(self.order, each_g):                                  # back in the manifest's part order
            each[k] = e
        return self.sp._mix(idx, views, each)


def check():
    """the stacked encoder against HF BertModel: 3 random tiny BERTs sharing embeddings, fp32 CPU, padded batch"""
    import torch
    from transformers import BertConfig, BertModel
    torch.manual_seed(4)
    cfg = BertConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, vocab_size=100)
    ms = [BertModel(cfg, add_pooling_layer=False).eval() for _ in range(3)]
    for m in ms[1:]:
        m.embeddings.load_state_dict(ms[0].embeddings.state_dict())
    ids = torch.randint(1, 100, (4, 17))
    tt = torch.zeros_like(ids); tt[:, 9:] = 1
    mask = torch.ones_like(ids); mask[1, 12:] = 0; mask[3, 5:] = 0
    enc = Stacked(ms, "cpu", torch.float32)
    with torch.inference_mode():
        got = enc(ids, tt, mask.bool())
        ref = torch.stack([m(input_ids=ids, token_type_ids=tt, attention_mask=mask).last_hidden_state for m in ms])
    keep = mask.bool()[None, :, :, None].expand_as(ref)
    d = (got - ref).abs()[keep].max().item()
    print(json.dumps(dict(check="stacked vs BertModel, fp32", max_abs_diff=d)))
    assert d < 1e-4, d


def _items():
    """dev-R tune and eval validation forms, tagged and read by the rules as ``chooser.py runtime`` does"""
    from frontend.planner import render
    from frontend.planner.sense_mlm import _target, rules_sense
    from tagger.rule_tagger import rule_labels

    from . import evalsets
    out = []
    for set_name, items in (("devr", [it for it in evalsets.devr() if it["split"] == "tune"]), ("evalv", evalsets.evalv())):
        for it in items:
            words, i, pair = list(it["words"]), it["i"], it["pair"]
            labels = rule_labels(list(words), pair)
            labels[i] = "B-SHORT.en"
            if i + 1 < len(labels) and labels[i + 1].startswith("I-"):
                labels[i + 1] = "B-" + labels[i + 1][2:]
            tr: dict = {}
            render(" ".join(words), labels, pair, trace=tr)
            tg = _target(words, labels, i)
            if tg is not None:
                out.append(dict(set=set_name, id=it["id"], gold=it["sense"], words=words, i=i, target=tg,
                                rules=rules_sense(tr, i, words[i])))
    return out


def _decide(mixed: dict[str, float], rules: str | None, margin: float) -> str | None:
    """``first_rf`` as ``SensePair.pick``: the meaning written, or None (the rules' reading stands)"""
    ranked = sorted(mixed.items(), key=lambda kv: -kv[1])
    top, m = ranked[0][0], ranked[0][1] - ranked[1][1] if len(ranked) > 1 else math.inf
    return None if top == rules or (rules is not None and m < margin) else top


def _time(read, items, cuda: bool, torch, warm: int = 3):
    for it in items[:warm]:                                                   # warm-up (graph capture, kernels)
        read(it["words"], {it["i"]: it["target"]})
    res, ms = {}, []
    for it in items:
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        mixed, _ = read(it["words"], {it["i"]: it["target"]})[it["i"]]
        if cuda:
            torch.cuda.synchronize()
        ms.append(1000 * (time.perf_counter() - t))
        res[it["id"]] = mixed
    s = sorted(ms)
    return res, dict(ms_mean=round(sum(ms) / len(ms), 2), ms_p50=round(s[len(s) // 2], 2), ms_p95=round(s[int(0.95 * (len(s) - 1))], 2))


class _NoAutocast:
    """the torch module with ``autocast`` a no-op: ``_Part._encode`` then runs its encoder in fp32"""

    def __init__(self, torch):
        self._t = torch

    def __getattr__(self, name):
        return getattr(self._t, name)

    def autocast(self, *a, **k):
        import contextlib
        return contextlib.nullcontext()


def _fp32(sp, torch):
    """``sp.read`` with every part's encoder in fp32 (the parts are shared with the other variants: swapped per call)"""
    proxy = _NoAutocast(torch)

    def read(words, targets):
        for p in sp.parts:
            p.torch = proxy
        try:
            return sp.read(words, targets)
        finally:
            for p in sp.parts:
                p.torch = torch
    return read


def speed(weights: str | None, out: Path, variants: list[str], limit: int | None = None):
    import torch

    from frontend.planner.sense_pair import SensePair
    cuda = torch.cuda.is_available()
    t = time.time()
    sp = SensePair.load(weights)
    load_s = round(time.time() - t, 1)
    items = _items()
    if limit:                                                                 # every k-th form, both sets (a CPU timing)
        items = items[:: max(1, len(items) // limit)][:limit]
    print(json.dumps(dict(load_s=load_s, forms=len(items), cuda=cuda, threads=torch.get_num_threads())), flush=True)
    readers = {}
    for v in variants:
        if v == "eager":
            readers[v] = sp.read
        elif v == "eager_fp32":
            readers[v] = _fp32(sp, torch)
        elif v in ("stacked", "graphs"):
            readers[v] = Fast(sp, graphs=v == "graphs").read
        elif v in ("stacked_fp32", "graphs_fp32"):
            readers[v] = Fast(sp, graphs=v == "graphs_fp32", dtype=torch.float32).read
        else:
            raise SystemExit(f"unknown variant {v}")
    rep, scores = dict(load_s=load_s, forms=len(items), cuda=cuda, device=torch.cuda.get_device_name() if cuda else "cpu",
                       threads=torch.get_num_threads(), margin=sp.margin, variants={}), {}
    for v, read in readers.items():
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        scores[v], tm = _time(read, items, cuda, torch)
        tm["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
        rep["variants"][v] = tm
        print(json.dumps(dict(variant=v, **tm)), flush=True)
    ref = scores[variants[0]]
    for v in variants:
        sc = scores[v]
        top = [it["id"] for it in items if max(sc[it["id"]], key=sc[it["id"]].get) != max(ref[it["id"]], key=ref[it["id"]].get)]
        dec = [it["id"] for it in items if _decide(sc[it["id"]], it["rules"], sp.margin) != _decide(ref[it["id"]], it["rules"], sp.margin)]
        diff = max(abs(sc[it["id"]][s] - ref[it["id"]][s]) for it in items for s in ref[it["id"]])
        right = {n: sum((_decide(sc[it["id"]], it["rules"], sp.margin) or it["rules"]) == it["gold"] for it in items if it["set"] == n)
                 for n in ("devr", "evalv")}
        rep["variants"][v].update(vs=variants[0], top_differs=top, decision_differs=dec, max_mixed_diff=round(diff, 4), right=right,
                                  passes=not top and not dec)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    with out.with_suffix(".scores.jsonl").open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(dict(id=it["id"], set=it["set"], gold=it["gold"], rules=it["rules"],
                                     **{v: scores[v][it["id"]] for v in variants}), ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({v: {k: x for k, x in r.items() if k not in ("top_differs", "decision_differs")} for v, r in rep["variants"].items()}),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("check", "speed"))
    ap.add_argument("--weights", help="the SENSE_PAIR folder (default $SENSE_PAIR)")
    ap.add_argument("--out", default="fast.json")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="time this many forms (every k-th), not all")
    a = ap.parse_args()
    if a.stage == "check":
        check()
        return
    import torch
    default = ["eager", "eager_fp32", "stacked", "graphs"] if torch.cuda.is_available() else ["eager", "stacked_fp32"]
    speed(a.weights, Path(a.out), a.variants or default, a.limit)


if __name__ == "__main__":
    main()
