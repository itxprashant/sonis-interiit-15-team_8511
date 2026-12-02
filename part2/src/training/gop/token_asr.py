"""Token-domain letter recogniser for the GOP loss.

A small CTC model that reads OmniVoice's Higgs codec tokens (8 codebooks x 1025 ids, 25 Hz) and emits letters of all
four languages (Devanagari, Tamil, Latin + space). Trained once per system on that system's REAL training-target tokens
(shared hi / ta / en + its own Bhojpuri), then FROZEN and used as the judge inside that system's OmniVoice training
(src.training.gop.gop_loss).

  python -m src.training.gop.token_asr train [--system S] [--out DIR]   -> DIR/{model.pt, vocab.json, eval.txt, train_log.jsonl}
       (default DIR = <work>/training/S/runs/gop_recognizer; shipped copies: <P2_LARGE_DIR>/weights/gop_recognizer for
       S = final, <P2_LARGE_DIR>/weights/voice_gain_baseline/gop_recognizer for S = voice_gain_baseline)

Text normalisation: NFC -> lowercase -> punctuation and symbols to spaces -> whitespace collapsed. Each clip uses its
main or alt-script transcript with p = 0.5. Letters seen < 50 times are dropped. 60,000 clips per language; 2 % of
speakers per language held out (CER on unseen voices). Model: per-codebook embeddings (d 384) summed -> x2 frame
upsampling (CTC needs >= 1 frame per letter at 25 Hz) -> depthwise conv positional block -> 6 Transformer layers
(6 heads, ff 1536, dropout 0.1) -> letters + blank. Training as for the shipped recogniser: AdamW lr 3e-4 (1,000-step
warm-up, cosine over 60,000 steps), weight decay 0.01, no random-token noise, batches of <= 24,000 frames, seed 0,
stopped at step 51,247 (--stop_at; the shipped final recogniser stopped there on its 75-minute budget, and the
voice-gain baseline's recogniser stopped at the same step). --stop_at 0 restores the time budget (--minutes).
"""
import argparse
import json
import math
import random
import re
import time
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from include.seeding import seed_everything
from src.training import settings as S

OUT = S.GOP_RECOGNIZER
C, V_AUDIO, MASK_ID = 8, 1025, 1024
MIN_COUNT = S.GOP['min_count']


def norm_text(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = "".join(" " if unicodedata.category(ch).startswith(("P", "S")) else ch for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def script_of(ch):
    if ch == " ":
        return "space"
    n = unicodedata.name(ch, "")
    for k in ("DEVANAGARI", "TAMIL", "LATIN"):
        if n.startswith(k):
            return k
    return "OTHER"


class Vocab:
    def __init__(self, chars):
        self.chars = list(chars)                    # id 0 = CTC blank
        self.idx = {c: i + 1 for i, c in enumerate(self.chars)}
        self.script = [None] + [script_of(c) for c in self.chars]

    def encode(self, s):
        return [self.idx[c] for c in norm_text(s) if c in self.idx]

    def decode(self, ids):
        return "".join(self.chars[i - 1] for i in ids if i > 0)

    def __len__(self):
        return len(self.chars) + 1

    def save(self, p):
        Path(p).write_text(json.dumps({"chars": self.chars}, ensure_ascii=False))

    @classmethod
    def load(cls, p):
        return cls(json.loads(Path(p).read_text())["chars"])


class TokenASR(nn.Module):
    def __init__(self, n_out, d=384, layers=6, heads=6, ff=1536, dropout=0.1):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(C, V_AUDIO, d) * 0.02)       # [C, V, d]
        self.inp = nn.Linear(d, d)
        self.pos = nn.Conv1d(d, d, 15, padding=7, groups=d)
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_out)

    def embed_ids(self, ids):
        """ids [B, C, T] -> [B, T, d] (sum over codebooks)."""
        return sum(F.embedding(ids[:, c], self.emb[c]) for c in range(C))

    def embed_probs(self, probs):
        """probs [B, C, T, V_AUDIO] (rows sum to 1; straight-through one-hots allowed) -> [B, T, d]."""
        return torch.einsum("bctv,cvd->btd", probs, self.emb.to(probs.dtype))

    def forward(self, x, lens):
        """x [B, T, d] summed embeddings, lens [B] frames -> log-probs [B, 2T, n_out], out lens [B]."""
        x = self.inp(x).repeat_interleave(2, dim=1)
        lens2 = lens * 2
        T = x.shape[1]
        pad = torch.arange(T, device=x.device)[None] >= lens2[:, None]
        x = x.masked_fill(pad[..., None], 0.0)
        x = x + self.pos(x.transpose(1, 2)).transpose(1, 2)
        x = self.enc(x, src_key_padding_mask=pad)
        return F.log_softmax(self.out(self.norm(x)).float(), -1), lens2


def load_frozen(device="cuda", d=None):
    d = Path(d or OUT)
    vocab = Vocab.load(d / "vocab.json")
    m = TokenASR(len(vocab))
    m.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    m.to(device).eval().requires_grad_(False)
    return m, vocab


# ------------------------------------------------------------------------------------------------ data
def load_data(per_lang, seed=0, system='final'):
    from src.training.data.targets import targets
    from src.training.pairs.layout import load_tokens
    t = targets(system)
    rng = random.Random(seed)
    keep = []
    for lg, g in t.groupby("lang"):
        ids = g.index.tolist()
        rng.shuffle(ids)
        keep += ids[:per_lang]
    t = t.loc[sorted(keep)]
    tok = load_tokens(S.SHARED / "tokens" / "target")
    tok.update(load_tokens(S.system_root(system) / "tokens" / "target"))
    rows = [(r.clip_id, r.lang, r.text, r.text_alt, r.speaker) for r in t.itertuples() if r.clip_id in tok]
    toks = {r[0]: tok[r[0]] for r in rows}
    del tok
    # held out: 2 % of speakers per language (whole speakers, so CER is on unseen voices)
    spk = sorted({(r[1], r[4]) for r in rows})
    rng.shuffle(spk)
    dev_spk = set()
    for lg in {r[1] for r in rows}:
        s = [x for x in spk if x[0] == lg]
        dev_spk |= set(s[: max(3, len(s) // 50)])
    train = [r for r in rows if (r[1], r[4]) not in dev_spk]
    dev = [r for r in rows if (r[1], r[4]) in dev_spk]
    return train, dev, toks


def build_vocab(rows):
    from collections import Counter
    cnt = Counter()
    for _, _, a, b, _ in rows:
        cnt.update(norm_text(a))
        if b:
            cnt.update(norm_text(b))
    chars = sorted(c for c, n in cnt.items() if n >= MIN_COUNT and script_of(c) != "OTHER")
    return Vocab(chars)


def batches(rows, toks, vocab, max_frames, rng, noise=0.3):
    rows = rows[:]
    rng.shuffle(rows)
    rows.sort(key=lambda r: toks[r[0]].shape[1])                       # length-grouped
    groups, cur, cur_max = [], [], 0
    for r in rows:
        T = toks[r[0]].shape[1]
        if cur and max(cur_max, T) * (len(cur) + 1) > max_frames:
            groups.append(cur)
            cur, cur_max = [], 0
        cur.append(r)
        cur_max = max(cur_max, T)
    if cur:
        groups.append(cur)
    rng.shuffle(groups)
    for g in groups:
        T = max(toks[r[0]].shape[1] for r in g)
        ids = torch.full((len(g), C, T), 0, dtype=torch.long)
        lens, tg, tl, langs = [], [], [], []
        for i, r in enumerate(g):
            x = toks[r[0]].long()
            ids[i, :, :x.shape[1]] = x
            lens.append(x.shape[1])
            text = r[3] if (r[3] and rng.random() < 0.5) else r[2]
            y = vocab.encode(text)
            tg += y
            tl.append(len(y))
            langs.append(r[1])
        if noise:
            p = torch.rand(len(g), 1, 1) * noise
            sub = torch.rand(ids.shape) < p
            ids[sub] = torch.randint(0, 1024, (int(sub.sum()),))
        yield ids, torch.tensor(lens), torch.tensor(tg), torch.tensor(tl), langs, g


def greedy(lp, lens):
    out = []
    for b in range(lp.shape[0]):
        a = lp[b, :lens[b]].argmax(-1).tolist()
        seq, prev = [], 0
        for x in a:
            if x != prev and x != 0:
                seq.append(x)
            prev = x
        out.append(seq)
    return out


def cer(h, r):
    import numpy as np
    if not r:
        return float(len(h) > 0)
    d = np.arange(len(r) + 1)
    for i, hc in enumerate(h, 1):
        prev, d[0] = d[0], i
        for j, rc in enumerate(r, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (hc != rc))
            prev, d[j] = d[j], cur
    return d[len(r)] / len(r)


def evaluate(model, dev, toks, vocab, dev_dev, n=400):
    rng = random.Random(1)
    model.eval()
    res = {}
    with torch.no_grad():
        for ids, lens, tg, tl, langs, g in batches(dev[:], toks, vocab, 20000, rng, noise=0.0):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp, ol = model(model.embed_ids(ids.to(dev_dev)), lens.to(dev_dev))
            hyp = greedy(lp, ol)
            off = 0
            for i, lg in enumerate(langs):
                ref = tg[off:off + tl[i]].tolist()
                off += tl[i]
                res.setdefault(lg, []).append(cer(hyp[i], ref))
            if sum(len(v) for v in res.values()) >= n * len(set(r[1] for r in dev)):
                break
    model.train()
    return {lg: (round(sum(v) / len(v), 4), len(v)) for lg, v in sorted(res.items())}


def main_train(a):
    global OUT
    OUT = Path(a.out)
    dev_dev = torch.device("cuda")
    seed_everything(a.seed)
    t0 = time.time()
    train, dev, toks = load_data(a.per_lang, system=a.system)
    vocab = build_vocab(train)
    OUT.mkdir(parents=True, exist_ok=True)
    vocab.save(OUT / "vocab.json")
    print(f"data: {len(train)} train / {len(dev)} dev clips, vocab {len(vocab)} "
          f"({sum(s == 'DEVANAGARI' for s in vocab.script)} deva, {sum(s == 'TAMIL' for s in vocab.script)} tamil, "
          f"{sum(s == 'LATIN' for s in vocab.script)} latin); load {time.time() - t0:.0f}s", flush=True)
    model = TokenASR(len(vocab)).to(dev_dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total_est = a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_est))))
    rng = random.Random(a.seed)
    step, t_start, log = 0, time.time(), open(OUT / "train_log.jsonl", "w")
    best = None
    def done():                                  # --stop_at (the shipped recipe), else --steps / --minutes
        if a.stop_at:
            return step >= a.stop_at
        return step >= a.steps or (time.time() - t_start) > a.minutes * 60

    while not done():
        for ids, lens, tg, tl, langs, g in batches(train, toks, vocab, a.max_frames, rng, noise=a.noise):
            ids, lens = ids.to(dev_dev), lens.to(dev_dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp, ol = model(model.embed_ids(ids), lens)
            loss = F.ctc_loss(lp.transpose(0, 1), tg.to(dev_dev), ol, tl.to(dev_dev), zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                rec = {"step": step, "loss": round(loss.item(), 4), "lr": sched.get_last_lr()[0],
                       "elapsed_min": round((time.time() - t_start) / 60, 1)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
            if step % 2000 == 0:
                ev = evaluate(model, dev, toks, vocab, dev_dev)
                print("dev CER", ev, flush=True)
                torch.save(model.state_dict(), OUT / "model.pt")
                best = ev
            if done():
                break
    torch.save(model.state_dict(), OUT / "model.pt")
    ev = evaluate(model, dev, toks, vocab, dev_dev, n=2000)
    msg = (f"token ASR: {step} steps, {(time.time() - t_start) / 60:.0f} min; held-out speakers, greedy CER "
           f"(normalised, main or alt script at random): {ev}")
    print(msg, flush=True)
    (OUT / "eval.txt").write_text(msg + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["train"])
    S.add_system_argument(ap)
    ap.add_argument("--out", default=None, help="default <work>/training/<system>/runs/gop_recognizer")
    ap.add_argument("--per-lang", "--per_lang", type=int, default=S.GOP["per_lang"])
    ap.add_argument("--minutes", type=float, default=S.GOP["minutes"])
    ap.add_argument("--steps", type=int, default=S.GOP["steps"])
    ap.add_argument("--max-frames", "--max_frames", type=int, default=S.GOP["max_frames"])
    ap.add_argument("--lr", type=float, default=S.GOP["lr"])
    ap.add_argument("--noise", type=float, default=S.GOP["noise"])   # max share of random-token substitutions
    ap.add_argument("--seed", type=int, default=S.GOP["seed"])
    ap.add_argument("--stop-at", "--stop_at", type=int, default=S.GOP["stop_at"],
                    help="stop at this step (the schedule still spans --steps); 0 = stop by --steps / --minutes")
    a = ap.parse_args()
    a.out = a.out or str(S.system_root(a.system) / "runs" / "gop_recognizer")
    main_train(a)
