"""Spelling-ranker architecture ablation: same rows, K, steps and tests as translit_final/train/train.py; only the model changes.
    python abl.py <arm> <out> --data <data/final> --tagger <ckpt> --models <workdir/models> [--steps 20000 --hours 3]
Labels: every candidate with the gold's eq2 key (same sound: half-nasal = anusvara, medial ye/e, final virama) is a positive.
Reported with the old rule (eq1), eq2 and near_key, and on capitalised words (mostly names) apart.
"""
import argparse, collections, gzip, json, os, random, time, sys
import torch, torch.nn as nn
from keys import eq1, eq2
_print = print
def print(*a, **k):
    try: _print(*a, **k)
    except OSError: pass

def write(fn, path, tries=5):
    for t in range(tries):
        try: fn(path); return True
        except Exception as e:
            print('write failed', path, e, flush=True); time.sleep(20)
    return False
LEFT, RIGHT, CAND, ORIG = 56, 40, 40, 24

ARMS = {  # kind, base, train mode, lr
 "lora16":   ("point", "tagger", "lora16", 2e-4), "lora64": ("point", "tagger", "lora64", 2e-4),
 "ft":       ("point", "tagger", "full", 3e-5),   "ft_set": ("set", "tagger", "full", 3e-5),
 "one_muril":("one", "tagger", "full", 3e-5), "one_lora": ("one", "tagger", "lora32", 2e-4),
 "lora16_large": ("point", "hf:" + os.environ.get("BASE_ENC", ""), "lora16", 2e-4),   # LoRA r16 on an untrained BERT encoder (BASE_ENC=MuRIL-large)
 "one_g270m":("one", "gemma-3-270m-it", "full", 3e-5), "one_g1b": ("one", "gemma-3-1b-it", "full", 2e-5),
 "ft_g270m": ("point", "gemma-3-270m-it", "full", 3e-5)}


def load(paths, k, train, cap=0, langs=("hi", "ta")):
    out = []
    for p in paths:
        g = []
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); L = r["lang"]
            if L not in langs: continue
            c = r["cands"][:k]
            if len(c) < 2: continue
            g1, g2 = eq1(L, r["gold"]), eq2(L, r["gold"])
            a2 = [i for i, x in enumerate(c) if eq2(L, x) == g2]
            if train and not a2: continue
            q = dict(left=r["left"], right=r["right"], orig=r["orig"], cands=c, feat=r["feat"][:k], a2=a2, lang=L)
            if not train:
                q.update(id=r["id"], a1=[i for i, x in enumerate(c) if eq1(L, x) == g1], near=[i for i in r["near"] if i < k] or a2, cap=r["orig"][:1].isupper())
            g.append(q)
        if cap and len(g) > cap: random.Random(0).shuffle(g); g = g[:cap]
        out += g
    return out


class Coder:
    def __init__(s, tok, kind, bert):
        s.tok, s.kind, s.bert, s.memo = tok, kind, bert, {}
        s.cls, s.sep = (tok.cls_token_id, tok.sep_token_id) if bert else (tok.bos_token_id, tok.encode("\n", add_special_tokens=False)[0])
        s.pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        s.l, s.r = s.words(["["]), s.words(["]"])

    def pieces(s, w):
        if w not in s.memo:
            if len(s.memo) > 2_000_000: s.memo.clear()
            s.memo[w] = (s.tok.convert_tokens_to_ids(s.tok.tokenize(w)) if s.bert else s.tok.encode(" " + w, add_special_tokens=False)) or [s.tok.unk_token_id or 0]
        return s.memo[w]

    def words(s, ws): return [x for w in ws for x in s.pieces(w)]

    def batch(s, rows, device):
        """-> ids, att, tt, owner spans. seqs: one per candidate (point/set) or one per decision (one); spans: (seq, start, end) per candidate"""
        seqs, spans, types = [], [], []
        for r in rows:
            L, R, O = s.words(r["left"])[-LEFT:], s.words(r["right"])[:RIGHT], s.words(r["orig"].split())[:ORIG]
            if s.kind == "one":
                q = [s.cls] + L + s.l + O + s.r + R + [s.sep]; n0 = len(q)
                for c in r["cands"]:
                    C = s.words(c.split())[:14]; spans.append((len(seqs), len(q), len(q) + len(C) + (0 if s.bert else 1))); q = q + C + [s.sep]
                seqs.append(q); types.append(n0)
            elif s.bert:
                for c in r["cands"]:
                    C = s.words(c.split())[:CAND]; a = [s.cls] + L; b = a + C + R + [s.sep]
                    spans.append((len(seqs), len(a), len(a) + len(C))); seqs.append(b + O + [s.sep]); types.append(len(b))
            else:                                                    # causal: sentence with the typed word, then the filled candidate; score at the end
                for c in r["cands"]:
                    C = s.words(c.split())[:CAND]; a = [s.cls] + L + s.l + O + s.r + R + [s.sep] + L[-12:] + C + R[:12] + [s.sep]
                    spans.append((len(seqs), len(a) - 1, len(a))); seqs.append(a); types.append(len(a))
        T = (max(map(len, seqs)) + 7) // 8 * 8
        ids = torch.full((len(seqs), T), s.pad); att = torch.zeros((len(seqs), T), dtype=torch.long); tt = att.clone()
        for i, (q, n) in enumerate(zip(seqs, types)): ids[i, :len(q)] = torch.tensor(q); att[i, :len(q)] = 1; tt[i, n:len(q)] = 1
        K = max(len(r["cands"]) for r in rows)
        slot = torch.full((len(rows), K), -1, dtype=torch.long); feat = torch.zeros(len(rows), K); pos = torch.zeros((len(rows), K), dtype=torch.bool); n = 0
        for i, r in enumerate(rows):
            m = len(r["cands"]); slot[i, :m] = torch.arange(n, n + m); feat[i, :m] = torch.tensor(r["feat"]); n += m
            for a in r["a2"]: pos[i, a] = True
        last = torch.tensor([len(q) - 1 for q in seqs])
        sp = torch.tensor(spans)
        return [x.to(device, non_blocking=True) for x in (ids, att, tt, sp, last, slot, feat, pos)]


class Net(nn.Module):
    def __init__(s, enc, H, kind, bert):
        super().__init__(); s.enc, s.kind, s.bert = enc, kind, bert
        s.a = nn.Parameter(torch.tensor(1.0)); s.w = nn.Linear(H, 1)
        if kind == "set":
            s.f = nn.Linear(1, H); s.rank = nn.Embedding(16, H); nn.init.normal_(s.rank.weight, std=.02)
            s.set = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 12, 4 * H, .1, "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        if kind == "one" and not bert: s.q, s.v = nn.Linear(H, 256), nn.Linear(H, 256)

    def forward(s, ids, att, tt, sp, last, slot, feat, amp):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            kw = dict(input_ids=ids, attention_mask=att)
            if s.bert: kw["token_type_ids"] = tt
            h = s.enc(**kw).last_hidden_state
        h = h.float()
        c = torch.cat([h.new_zeros(h.size(0), 1, h.size(2)), h.cumsum(1)], 1)      # float32 prefix sums for span means
        x = (c[sp[:, 0], sp[:, 2]] - c[sp[:, 0], sp[:, 1]]) / (sp[:, 2] - sp[:, 1]).clamp(min=1).unsqueeze(-1)
        if s.kind == "one" and not s.bert: x = h[sp[:, 0], sp[:, 2] - 1]            # the separator after the option has seen the whole option
        ok = slot >= 0; X = x[slot.clamp(min=0)]
        if s.kind == "set":
            X = X + s.set(X + s.f(feat.unsqueeze(-1)) + s.rank.weight[:X.size(1)], src_key_padding_mask=~ok)
        sc = s.w(X).squeeze(-1)
        if s.kind == "one" and not s.bert:
            z = h[torch.arange(h.size(0), device=h.device), last]
            sc = sc + (s.q(z).unsqueeze(1) * s.v(X)).sum(-1) / 16
        return (sc + s.a * feat).masked_fill(~ok, -1e4)


def build(arm, a, device):
    kind, base, mode, lr = ARMS[arm]; bert = base == "tagger" or base.startswith("hf:")
    if base.startswith("hf:"):
        from transformers import AutoModel, AutoTokenizer
        p = base[3:]; assert p and os.path.isdir(p), f"BASE_ENC not a folder: {p!r}"
        tok = AutoTokenizer.from_pretrained(p); enc = AutoModel.from_pretrained(p, dtype=torch.float32, attn_implementation="sdpa", add_pooling_layer=False)
    elif bert:
        from tagger.v7 import load_tagger
        t = load_tagger(a.tagger, encoder=os.environ.get("ENCODER") or None, device="cpu"); enc, tok = t.net.enc, t.tok
    else:
        from transformers import AutoModel, AutoTokenizer
        p = os.path.join(a.models, base); tok = AutoTokenizer.from_pretrained(p); enc = AutoModel.from_pretrained(p, dtype=torch.float32, attn_implementation="sdpa")
        enc.config.use_cache = False
    H = enc.config.hidden_size
    if mode.startswith("lora"):
        from peft import LoraConfig, get_peft_model
        for p in enc.parameters(): p.requires_grad = False
        r = int(mode[4:]); tm = ["query", "value"] if r == 16 else ["query", "key", "value", "dense"]
        enc = get_peft_model(enc, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=.05, target_modules=tm))
    else:
        for p in enc.parameters(): p.requires_grad = True
        if hasattr(enc, "pooler") and enc.pooler is not None:
            for p in enc.pooler.parameters(): p.requires_grad = False
    return Net(enc, H, kind, bert).to(device), Coder(tok, kind, bert), lr, mode


@torch.no_grad()
def evaluate(net, coder, rows, device, amp, bs=64, dump=None):
    net.eval(); c = collections.defaultdict(collections.Counter)
    order = sorted(range(len(rows)), key=lambda i: sum(map(len, rows[i]["left"] + rows[i]["right"])))
    for s in range(0, len(order), bs):
        part = [rows[j] for j in order[s:s + bs]]
        *xs, pos = coder.batch(part, device); t = net(*xs, amp).float()
        for r, sc in zip(part, t.tolist()):
            sc = sc[:len(r["cands"])]; p = max(range(len(sc)), key=sc.__getitem__)
            if dump is not None: dump[r["id"]] = [round(v, 3) for v in sc]
            for g in (r["lang"], r["lang"] + (":Cap" if r["cap"] else ":low")):
                q = c[g]; q["n"] += 1; q["reach"] += bool(r["a2"]); q["first"] += 0 in r["a2"]; q["ok"] += p in r["a2"]; q["reach1"] += bool(r["a1"]); q["ok1"] += p in r["a1"]
                q["near"] += p in r["near"]; q["broke"] += 0 in r["a2"] and p not in r["a2"]
    net.train()
    return {g: dict(n=q["n"], **{k: round(100 * q[k] / q["n"], 2) for k in ("reach", "first", "ok", "near", "broke", "reach1", "ok1")},
                    on_reach=round(100 * q["ok"] / max(1, q["reach"]), 2)) for g, q in c.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("out"); ap.add_argument("--data"); ap.add_argument("--tagger"); ap.add_argument("--models")
    ap.add_argument("--k", type=int, default=16); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--hours", type=float, default=3.0); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--eval_every", type=int, default=2500)
    ap.add_argument("--dev_cap", type=int, default=2500); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--train", default="train_nat.jsonl"); ap.add_argument("--bag", type=int, default=0); ap.add_argument("--eval_only", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"; amp = device == "cuda"; D = a.data
    rows = load([f"{D}/{a.train}"], a.k, True) if not a.eval_only else []
    if a.limit: rows = rows[:a.limit]
    if a.bag: rows = random.Random(1000 + a.bag).choices(rows, k=len(rows))      # bootstrap sample
    dev = {f"{n}:{L}": load([f"{D}/dev_{n}.jsonl"], a.k, False, a.dev_cap, (L,)) for n in ("eval", "dakshina") for L in ("hi", "ta")}
    net, coder, lr, mode = build(a.arm, a, device)
    head = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("enc.")]; body = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=body, lr=lr), dict(params=head, lr=2e-4)], weight_decay=.01); base = [g["lr"] for g in opt.param_groups]
    print(a.arm, "train", len(rows), {k: len(v) for k, v in dev.items()}, "trainable M", round(sum(p.numel() for p in head + body) / 1e6, 2), flush=True)
    rng, order, at, run, t0, best, log, step, prog = random.Random(a.seed), list(range(len(rows))), 0, 0.0, time.time(), -1, [], 0, 0.0
    rng.shuffle(order); net.train(); nxt = a.eval_every
    while prog < 1 and not a.eval_only:
        step += 1
        prog = max(step / a.steps, (time.time() - t0) / 3600 / a.hours)                      # out of time: the schedule finishes early instead of being cut
        f = min(step / max(1, a.steps // 20), max(0.0, (1 - prog) / .95))
        for g, b in zip(opt.param_groups, base): g["lr"] = b * f
        if at + a.bs > len(order): rng.shuffle(order); at = 0
        part = [rows[j] for j in order[at:at + a.bs]]; at += a.bs
        *xs, pos = coder.batch(part, device); t = net(*xs, amp).float()
        loss = (torch.logsumexp(t, -1) - torch.logsumexp(t.masked_fill(~pos, -1e4), -1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(head + body, 1.0); opt.step(); run += loss.item()
        if step % 100 == 0: print(step, round(run / 100, 4), round(time.time() - t0), flush=True); run = 0.0
        if step >= nxt or prog >= 1:
            nxt = step + a.eval_every; res = {}
            for n, g in dev.items():
                if g: res[n] = evaluate(net, coder, g, device, amp)[n.split(":")[1]]
            sc = sum(x["ok"] for x in res.values()) / len(res); log.append(dict(step=step, score=sc, res=res))
            print("dev", step, round(sc, 2), {n: (x["ok"], x["reach"]) for n, x in res.items()}, flush=True)
            if sc > best:
                best = sc; keep = {n: p for n, p in net.state_dict().items()} if mode == "full" else {n: p for n, p in net.named_parameters() if p.requires_grad}
                bestsd = {n: (p.detach().half() if mode == "full" and n.startswith("enc.") else p.detach()).cpu().clone() for n, p in keep.items()}; bstep = step
    if a.eval_only: sd = torch.load(a.eval_only, map_location="cpu")
    else:
        sd = bestsd; write(lambda p: torch.save(sd, p), f"{a.out}/best.pt"); write(lambda p: open(p, "w").write(json.dumps(dict(vars(a), log=log, best=best, best_step=bstep, seconds=time.time() - t0))), f"{a.out}/log.json")
    sd = {n: p.to(device) for n, p in sd.items()}; miss = net.load_state_dict({n: p.float() for n, p in sd.items()}, strict=False); print("reload unexpected", miss.unexpected_keys, flush=True)
    final = {}
    for n in ("dev_eval", "dev_dakshina", "test_eval", "test_agent163", "test_dakshina"):
        g = load([f"{D}/{n}.jsonl"], a.k, False, 64 if a.limit else 0); dump = {}; t1 = time.time()
        final[n] = evaluate(net, coder, g, device, amp, dump=dump); print(n, round(time.time() - t1), "s", json.dumps(final[n]), flush=True)
        write(lambda p: gzip.open(p, "wt").write(json.dumps(dump)), f"{a.out}/scores_{n}.json.gz")
        write(lambda p: open(p, "w").write(json.dumps(final, indent=1)), f"{a.out}/final.json")
    print("DONE", a.arm)


if __name__ == "__main__": main()
