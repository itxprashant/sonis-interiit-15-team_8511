"""Track P model (README P1 / P5): a learned pause predictor over word boundaries, its ablation, its baselines, its gate.

    python -m eval.experiments.prosody_goal.p_model featurize --labels <p_align/labels> --out <feats> --tagger <dir>   # GPU job step
    python -m eval.experiments.prosody_goal.p_model pretrain  --labels L --feats F --out <ckpt> [--arch transformer|mlp]
    python -m eval.experiments.prosody_goal.p_model finetune  --labels L --feats F --init <ckpt> --utts <list> --out <ckpt>
    python -m eval.experiments.prosody_goal.p_model evaluate  --labels L --feats F --ft <ckpt> --pre <ckpt> --mlp <ckpt> --out <dir>

Input: ``p_align``'s ``<set>/shard_NNNN.boundaries.jsonl`` (one row per word boundary; ``P_DESIGN.md``).

featurize  The tagger's MuRIL encoder (frozen) reads each utterance once (words + the mark after each, the way the tagger
           saw text); subword states are mean-pooled to words. Per shard, aligned with the shard's rows grouped by utterance:
           ``states.npy`` fp16 [boundaries, 2 * d] = [left word state ; right word state], ``scalars.npy`` float32 [boundaries,
           14] (mark one-hot none / comma / full stop / other, switch, left and right language one-hot hi / ta / en, log1p
           words and syllables since the last mark, protected group), ``pair.npy`` int8 (0 hi-en, 1 ta-en), ``meta.json``
           (written last: its presence is the shard's done marker; a rerun skips it).
model      Transformer encoder (2 layers, d 256, 4 heads, dropout 0.1) over the boundary sequence of one utterance; input = a
           linear projection of [states ; scalars ; pair embedding] + a learned position. Three heads: 5 bin logits
           (none, <= 0.05, <= 0.18, <= 0.4, > 0.4 s), log seconds (non-zero bins only), a sigmoid for the binary target
           ``gap >= 0.15 s`` (0.15 is not a bin edge, so it has its own head; P5's primary metrics are on it).
           Loss = CE(bins) + 0.5 * Huber(log seconds) + BCE(pause). Unlabelled boundaries stay in the sequence and out of the loss.
           ``--arch mlp``: the same inputs and heads, a per-boundary MLP, no position, no context (ablation, reported only).
baselines  rule "pause iff mark" (comma 0.30 s, full stop 0.50 s); class prior per (language, boundary type); the study's
           logistic (``prosody_research.pause_model`` features and fit, retrained here on the same train rows).
evaluate   README P5 (Amendment P5-2) on the test split, then its pass rule applied mechanically (``p5_verdict``): (a) the studio
           test speaker, marked boundaries, decision accuracy vs the rule, utterance bootstrap; (b) the test split without the studio
           speakers, unmarked / switch log-loss gain over the prior and the logistic, speaker bootstrap. Binary metrics only on
           boundaries where both aligners agree on pause >= 150 ms.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared.rng import rng_for

PAUSE_S = 0.15                                   # = prosody_research.acoustics.PAUSE_S (pause >= 150 ms)
N_BINS = 5
MARKS = ("none", "comma", "stop", "other")
LANGS = ("hi", "ta", "en")
PAIRS = ("hi-en", "ta-en")
N_SCALARS = len(MARKS) + 1 + 2 * len(LANGS) + 2 + 1
RULE_P = {"lo": 0.01, "hi": 0.99}
RULE_S = {"comma": 0.30, "stop": 0.50, "other": 0.30}         # "other" marks read as a comma: the README fixes only two lengths
RULE_BIN = {"comma": 3, "stop": 4, "other": 3}                # the bins of 0.30 s and 0.50 s
BOOT_B, BOOT_SEED = 10_000, 4
MIN_BIN_CASES = 50
MIN_MARKED = 200
MIN_B_BOUNDARIES, MIN_B_SPEAKERS = 300, 8                # P5 (b): a subset is gated only with this many boundaries from this many speakers
TYPES = ("marked", "unmarked", "switch", "group")
MAX_POS = 256


def log(**kw):
    print(json.dumps(kw, ensure_ascii=False, sort_keys=True), flush=True)


def seed_of(*parts) -> int:
    return rng_for("pgoal_p", "model", *map(str, parts)).getrandbits(31)


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------------------------------------ row -> numbers
def scalars(r: dict) -> list[float]:
    mark = r["mark"] if r["mark"] in MARKS else "other"
    return ([float(mark == m) for m in MARKS] + [float(bool(r["switch"]))]
            + [float(r["left_lang"] == l) for l in LANGS] + [float(r["right_lang"] == l) for l in LANGS]
            + [math.log1p(r["words_since"]), math.log1p(r["syllables_since"]), float(bool(r["in_group"]))])


def pair_index(r: dict) -> int:
    return PAIRS.index(r["pair"]) if r["pair"] in PAIRS else (1 if r["lang"] == "ta" else 0)


def qualified(set_name: str, utt: str) -> str:
    """``<set>/<id>``: the form ids have in every file this track writes (``p_manifest.qualified``)."""
    return utt if utt.startswith(set_name + "/") else f"{set_name}/{utt}"


def utterance_rows(rows: list[dict], set_name: str) -> dict[str, list[dict]]:
    """set-qualified utt -> its boundary rows sorted by index; utterances whose rows do not cover 0..n_boundaries-1 are left out."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(qualified(set_name, r["utt"]), []).append(r)
    out = {}
    for u, rs in by.items():
        rs.sort(key=lambda r: r["index"])
        if [r["index"] for r in rs] == list(range(rs[0]["n_boundaries"])):
            out[u] = rs
    return out


def utterance_words(rs: list[dict]) -> list[str]:
    """The words of the utterance as the tagger reads text: each word with the marks after it (whitespace tokens)."""
    words = [(r["left"] + (r.get("mark_chars") or "")).replace(" ", "") or "_" for r in rs]
    words.append(rs[-1]["right"].replace(" ", "") or "_")
    return words


# ------------------------------------------------------------------------------------------------------ encoders
class MurilEncoder:
    """The tagger's frozen MuRIL: ``encode([[word, ..], ..]) -> [float16 array [n_words, hidden], ..]`` (mean of the
    word's subword states, last layer). Words cut off by the tokenizer's length limit get a zero state."""

    def __init__(self, tagger_dir, encoder=None, device=None, batch=64):
        from tagger.muril import MurilTagger
        self.tagger, self.batch = MurilTagger(tagger_dir, encoder=encoder, device=device), batch
        self.dim = self.tagger.net.enc.config.hidden_size

    @torch.no_grad()
    def encode(self, texts):
        from tagger.muril import MAX_LEN, _windows
        tg = self.tagger
        jobs = [(u, s, e) for u, w in enumerate(texts) for s, e in _windows(w)]
        jobs.sort(key=lambda j: j[2] - j[1])
        out = [np.zeros((len(w), self.dim), dtype=np.float16) for w in texts]
        for i in range(0, len(jobs), self.batch):
            part = jobs[i:i + self.batch]
            enc = tg.tok([texts[u][s:e] for u, s, e in part], is_split_into_words=True, truncation=True, max_length=MAX_LEN,
                         padding=True, return_tensors="pt")
            ctx = torch.autocast("cuda", dtype=torch.float16) if tg.device == "cuda" else torch.autocast("cpu", enabled=False)
            with ctx:
                h = tg.net.enc(input_ids=enc["input_ids"].to(tg.device), attention_mask=enc["attention_mask"].to(tg.device)).last_hidden_state
            h = h.float()
            for b, (u, s, e) in enumerate(part):
                ids = torch.tensor([-1 if w is None else w for w in enc.word_ids(b)], device=h.device)
                keep = ids >= 0
                if not keep.any():
                    continue
                pooled = torch.zeros(e - s, h.size(-1), device=h.device).index_add_(0, ids[keep], h[b][keep])
                count = torch.bincount(ids[keep], minlength=e - s).clamp(min=1).unsqueeze(-1)
                out[u][s:e] = (pooled / count).half().cpu().numpy()
        return out


def boundary_states(word_states: np.ndarray) -> np.ndarray:
    return np.concatenate([word_states[:-1], word_states[1:]], axis=1)


# ------------------------------------------------------------------------------------------------------ featurize
def shards_of(labels: Path, sets=None):
    """[(set name, boundaries.jsonl path)]. ``labels`` is a folder of set folders, or itself holds the shards."""
    labels = Path(labels)
    if list(labels.glob("shard_*.boundaries.jsonl")):
        return [(labels.name, p) for p in sorted(labels.glob("shard_*.boundaries.jsonl"))]
    return [(d.name, p) for d in sorted(x for x in labels.iterdir() if x.is_dir()) if not sets or d.name in sets
            for p in sorted(d.glob("shard_*.boundaries.jsonl"))]


def featurize(labels, out, encoder, sets=None, limit=None, max_shards=None, chunk=1024):
    out, done_shards, t0 = Path(out), 0, time.time()
    for set_name, path in shards_of(labels, sets):
        stem = path.name.split(".")[0]
        dest = out / set_name
        if (dest / f"{stem}.meta.json").exists():
            continue
        if max_shards is not None and done_shards >= max_shards:
            break
        all_rows = read_jsonl(path)
        by = utterance_rows(all_rows, set_name)
        utts = sorted(by)[:limit] if limit else sorted(by)
        dest.mkdir(parents=True, exist_ok=True)
        states, scal, pair, offsets = [], [], [], []
        at = 0
        for i in range(0, len(utts), chunk):
            part = utts[i:i + chunk]
            enc = encoder.encode([utterance_words(by[u]) for u in part])
            for u, ws in zip(part, enc):
                rs = by[u]
                states.append(boundary_states(ws))
                scal.append(np.array([scalars(r) for r in rs], dtype=np.float32))
                pair.append(np.full(len(rs), pair_index(rs[0]), dtype=np.int8))
                offsets.append(at)
                at += len(rs)
        d = states[0].shape[1] // 2 if states else 0
        empty = {"states": (0, 2 * d), "scalars": (0, N_SCALARS), "pair": (0,)}
        for name, arrs, dt in (("states", states, np.float16), ("scalars", scal, np.float32), ("pair", pair, np.int8)):
            tmp = dest / f"{stem}.{name}.tmp.npy"
            np.save(tmp, np.concatenate(arrs) if arrs else np.zeros(empty[name], dtype=dt))
            os.replace(tmp, dest / f"{stem}.{name}.npy")
        meta = dest / f"{stem}.meta.json"
        tmp = dest / f"{stem}.meta.tmp"
        tmp.write_text(json.dumps({"utts": utts, "offsets": offsets, "boundaries": at, "d_state": d, "skipped": sorted({qualified(set_name, r["utt"]) for r in all_rows} - set(by))},
                                  ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(tmp, meta)
        done_shards += 1
        log(shard=f"{set_name}/{stem}", utterances=len(utts), boundaries=at, seconds=round(time.time() - t0, 1))
    return done_shards


# ---------------------------------------------------------------------------------------------------- data loading
def logistic_row(r: dict) -> dict:
    """The row ``frontend.handoff.pause.features`` reads: the study's mark strength in place of the mark class."""
    return dict(r, mark=r["strength"])


def load_utts(labels, feats, sets=None, splits=("train",), utts=None, corpora=None, states=True) -> list[dict]:
    """Utterances of the featurized shards in the given splits: dict(id (set-qualified), speaker, corpus, lang, split, n, X (fp16
    [n, 2d] or None), S, pair, y (int8 bin label, -1 = no label: the aligners disagree or the clip is not detector_ok), pb (int8
    pause target: 1 / 0 where both aligners agree on pause >= 150 ms and the clip is detector_ok, else -1), gap (the label's gap),
    mark, switch, group, feat (the study's logistic features), unverifiable (speaker keys cannot be checked: MUCS))."""
    from frontend.handoff.pause import features
    keep = set(utts) if utts is not None else None
    out = []
    for set_name, path in shards_of(labels, sets):
        dest = Path(feats) / set_name
        stem = path.name.split(".")[0]
        if not (dest / f"{stem}.meta.json").exists():
            continue
        meta = json.loads((dest / f"{stem}.meta.json").read_text(encoding="utf-8"))
        by = utterance_rows(read_jsonl(path), set_name)
        x = np.load(dest / f"{stem}.states.npy", mmap_mode="r") if states else None
        s = np.load(dest / f"{stem}.scalars.npy", mmap_mode="r")
        p = np.load(dest / f"{stem}.pair.npy", mmap_mode="r")
        for u, off in zip(meta["utts"], meta["offsets"]):
            rs = by[u]
            if rs[0].get("split") not in splits or (keep is not None and u not in keep) or (corpora and rs[0]["corpus"] not in corpora):
                continue
            n = len(rs)
            ok = [bool(r.get("detector_ok", True)) for r in rs]
            lab = [r["label"] is not None and k for r, k in zip(rs, ok)]
            out.append({
                "id": u, "speaker": rs[0]["speaker"], "corpus": rs[0]["corpus"], "lang": rs[0]["lang"], "split": rs[0]["split"], "n": n, "set": set_name,
                "unverifiable": bool(rs[0].get("speaker_unverifiable")) or rs[0]["corpus"] == "mucs",
                "X": np.array(x[off:off + n]) if states else None, "S": np.array(s[off:off + n]), "pair": np.array(p[off:off + n]).astype(np.int64),
                "y": np.array([r["label"] if l else -1 for r, l in zip(rs, lab)], dtype=np.int8),
                "pb": np.array([int(bool(r["pause_a"])) if k and r.get("pause_b") is not None and bool(r["pause_a"]) == bool(r["pause_b"]) else -1
                             for r, k in zip(rs, ok)], dtype=np.int8),
                "gap": np.array([r["gap"] if l else 0.0 for r, l in zip(rs, lab)], dtype=np.float32),
                "mark": np.array([r["mark"] for r in rs]), "switch": np.array([bool(r["switch"]) for r in rs]),
                "group": np.array([bool(r["in_group"]) for r in rs]),
                "feat": np.array([features(logistic_row(r)) for r in rs], dtype=np.float32)})
    return out


def flat(utts: list[dict]) -> dict:
    """All boundaries of ``utts`` as one table of arrays (labelled or not), plus ``lab`` / ``plab`` (bin / pause labelled), ``type``
    (exclusive: group > marked > switch > unmarked) and ``unit`` keys."""
    def cat(key, dtype=None):
        return np.concatenate([u[key] for u in utts]) if utts else np.zeros(0, dtype=dtype)
    rep = lambda key: np.concatenate([[u[key]] * u["n"] for u in utts]) if utts else np.zeros(0, dtype=object)
    t = {"y": cat("y", np.int8), "pb": cat("pb", np.int8), "gap": cat("gap", np.float32), "mark": cat("mark", object), "switch": cat("switch", bool), "group": cat("group", bool),
             "feat": np.concatenate([u["feat"] for u in utts]) if utts else np.zeros((0, 12), dtype=np.float32),
             "lang": rep("lang"), "corpus": rep("corpus"), "speaker": rep("speaker"), "utt": rep("id"),
             "unverifiable": np.concatenate([[u["unverifiable"]] * u["n"] for u in utts]) if utts else np.zeros(0, dtype=bool)}
    t["lab"] = t["y"] >= 0                                   # a bin label (the aligners agree on the bin)
    t["plab"] = t["pb"] >= 0                                 # a pause label (they agree on pause >= 150 ms); every binary metric uses these
    t["pause"] = t["pb"] == 1
    marked = t["mark"] != "none"
    t["type"] = np.where(t["group"], "group", np.where(marked, "marked", np.where(t["switch"], "switch", "unmarked")))
    return t


def take(t: dict, mask) -> dict:
    return {k: v[mask] for k, v in t.items()}


# ------------------------------------------------------------------------------------------------------- the model
class PauseNet(nn.Module):
    def __init__(self, d_state, d=256, heads=4, layers=2, dropout=0.1, context=True, pair_dim=8):
        super().__init__()
        self.context = context
        self.norm = nn.LayerNorm(2 * d_state)
        self.pair = nn.Embedding(len(PAIRS), pair_dim)
        self.proj = nn.Linear(2 * d_state + N_SCALARS + pair_dim, d)
        self.drop = nn.Dropout(dropout)
        if context:
            self.pos = nn.Embedding(MAX_POS, d)
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True),
                                              layers, enable_nested_tensor=False)
        else:
            self.body = nn.Sequential(*[Residual(d, 4 * d, dropout) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(d)
        self.bins, self.length, self.pause = nn.Linear(d, N_BINS), nn.Linear(d, 1), nn.Linear(d, 1)

    def forward(self, x, s, pair, pad):
        """x [B, T, 2 d_state], s [B, T, 14], pair [B, T], pad [B, T] True at padding -> (bin logits, log seconds, pause logit)."""
        h = self.drop(self.proj(torch.cat([self.norm(x), s, self.pair(pair)], -1)))
        if self.context:
            h = h + self.pos(torch.arange(h.size(1), device=h.device).clamp(max=MAX_POS - 1))
            h = self.body(h, src_key_padding_mask=pad)
        else:
            h = self.body(h)
        h = self.out_norm(h)
        return self.bins(h), self.length(h).squeeze(-1), self.pause(h).squeeze(-1)


class Residual(nn.Module):
    def __init__(self, d, ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.net(x)


def collate(utts, device):
    T, B = max(u["n"] for u in utts), len(utts)
    d = utts[0]["X"].shape[1]
    x, s = torch.zeros(B, T, d), torch.zeros(B, T, N_SCALARS)
    pair, y, gap = torch.zeros(B, T, dtype=torch.long), torch.full((B, T), -1, dtype=torch.long), torch.zeros(B, T)
    pb = torch.full((B, T), -1, dtype=torch.long)
    pad = torch.ones(B, T, dtype=torch.bool)
    for i, u in enumerate(utts):
        n = u["n"]
        x[i, :n], s[i, :n], pair[i, :n] = torch.from_numpy(u["X"].astype(np.float32)), torch.from_numpy(u["S"]), torch.from_numpy(u["pair"])
        y[i, :n], gap[i, :n], pad[i, :n] = torch.from_numpy(u["y"].astype(np.int64)), torch.from_numpy(u["gap"]), False
        pb[i, :n] = torch.from_numpy(u["pb"].astype(np.int64))
    return [t.to(device) for t in (x, s, pair, pad, y, gap, pb)]


def loss_of(net, batch):
    """CE on the bin labels + 0.5 Huber on log seconds (non-zero bins) + BCE on the pause label (both aligners agree on it)."""
    x, s, pair, pad, y, gap, pb = batch
    logits, log_len, pause = net(x, s, pair, pad)
    zero = logits.sum() * 0
    lab, plab, nz = y >= 0, pb >= 0, y >= 1
    ce = F.cross_entropy(logits[lab], y[lab]) if lab.any() else zero
    huber = F.huber_loss(log_len[nz], torch.log(gap[nz].clamp(min=0.01)), delta=1.0) if nz.any() else zero
    bce = F.binary_cross_entropy_with_logits(pause[plab], pb[plab].float()) if plab.any() else zero
    return ce + 0.5 * huber + bce


@torch.no_grad()
def predict_net(net, utts, device="cpu", batch=64):
    """-> (p_pause [N], bin probs [N, 5], seconds [N]) over every boundary of ``utts`` in order (labelled or not)."""
    net.eval()
    pp, pb, ln = [], [], []
    order = sorted(range(len(utts)), key=lambda i: utts[i]["n"])
    got = {}
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        x, s, pair, pad = collate([utts[i] for i in idx], device)[:4]
        logits, log_len, pause = net(x, s, pair, pad)
        probs, p, l = torch.softmax(logits, -1).cpu().numpy(), torch.sigmoid(pause).cpu().numpy(), torch.exp(log_len).cpu().numpy()
        for j, i in enumerate(idx):
            n = utts[i]["n"]
            got[i] = (p[j, :n], probs[j, :n], l[j, :n])
    for i in range(len(utts)):
        pp.append(got[i][0]), pb.append(got[i][1]), ln.append(got[i][2])
    if not utts:
        return np.zeros(0), np.zeros((0, N_BINS)), np.zeros(0)
    return np.concatenate(pp), np.concatenate(pb), np.concatenate(ln)


def dev_log_loss(net, utts, device):
    """Log-loss of the pause head on the pause-labelled boundaries of ``utts``; inf when there are none."""
    t = flat(utts)
    pp, _, _ = predict_net(net, utts, device)
    m = t["plab"]
    return logloss(t["pause"][m].astype(float), pp[m]) if m.any() else float("inf")


def make_net(cfg: dict) -> PauseNet:
    return PauseNet(cfg["d_state"], cfg["d"], cfg["heads"], cfg["layers"], cfg["dropout"], context=cfg["arch"] == "transformer")


def save_model(net, cfg, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def load_model(path, device="cpu") -> tuple[PauseNet, dict]:
    cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    net = make_net(cfg)
    net.load_state_dict(torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval(), cfg


def train(train_utts, dev_utts, out, stage="pretrain", arch="transformer", init=None, lr=3e-4, epochs=25, patience=4, batch=32,
          device="cpu", d=256, heads=4, layers=2, dropout=0.1, extra=None):
    """AdamW, cosine over ``epochs``, early stopping on the dev log-loss of the pause head; the best epoch is saved."""
    assert train_utts, "no labelled training utterances"
    seed = seed_of(stage, arch)
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    cfg = {"arch": arch, "d_state": train_utts[0]["X"].shape[1] // 2, "d": d, "heads": heads, "layers": layers, "dropout": dropout}
    if init:
        net, old = load_model(init, "cpu")
        cfg = {k: old[k] for k in cfg}
    else:
        net = make_net(cfg)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(train_utts) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, bad, history, checkpoint_by = float("inf"), None, -1, 0, [], None
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(train_utts), generator=gen).tolist()
        total = 0.0
        for k in range(0, len(order), batch):
            b = collate([train_utts[i] for i in order[k:k + batch]], device)
            loss = loss_of(net, b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(order[k:k + batch])
        dev = dev_log_loss(net, dev_utts, device) if dev_utts else float("inf")
        if not math.isfinite(dev):                              # no dev boundary with a pause label: choose by the train loss, and say so
            dev, by = total / len(order), "train_loss"
        else:
            by = "dev_log_loss"
        if checkpoint_by is not None and checkpoint_by != by:
            log(stage=stage, warning=f"checkpoint criterion changed from {checkpoint_by} to {by}")
        if checkpoint_by is None:
            log(stage=stage, checkpoint_by=by)
        checkpoint_by = by
        history.append({"epoch": epoch, "train_loss": round(total / len(order), 5), "dev_log_loss": round(dev, 5), "by": by})
        log(stage=stage, arch=arch, **history[-1])
        if dev < best - 1e-5:
            best, best_epoch, bad = dev, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    cfg.update(checkpoint_by=checkpoint_by,stage=stage, init=str(init) if init else None, lr=lr, epochs_max=epochs, patience=patience, batch=batch, seed=seed,
               best_epoch=best_epoch, dev_log_loss=round(best, 5), history=history, params=sum(p.numel() for p in net.parameters()),
               train_utts=len(train_utts), train_boundaries=int(sum((u["y"] >= 0).sum() for u in train_utts)), **(extra or {}))
    save_model(net, cfg, Path(out))
    return net, cfg


# ----------------------------------------------------------------------------------------------------------- metrics
def logloss(y, p, eps=1e-6) -> float:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y, dtype=float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()) if len(y) else float("nan")


def tie_ends(sorted_scores):
    n = len(sorted_scores)
    return np.concatenate([np.nonzero(sorted_scores[1:] != sorted_scores[:-1])[0], [n - 1]]) if n else np.zeros(0, dtype=int)


def auprc(y, s, w=None) -> float:
    """Average precision (step interpolation, ties collapsed). ``w``: optional row weights (bootstrap counts)."""
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    if not len(y):
        return float("nan")
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    ws = np.ones_like(ys) if w is None else np.asarray(w, dtype=float)[order]
    return float(_ap_rows((ws * ys)[None], ws[None], tie_ends(ss))[0])


def _ap_rows(wy, w, ends):
    """AP per row of ``wy`` (weight * label) / ``w`` (weight), both [R, N] already in descending score order."""
    tp, seen = np.cumsum(wy, axis=1)[:, ends], np.cumsum(w, axis=1)[:, ends]
    total = tp[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        precision, recall = tp / np.maximum(seen, 1e-12), tp / total
    prev = np.concatenate([np.zeros((len(tp), 1)), recall[:, :-1]], axis=1)
    ap = ((recall - prev) * precision).sum(axis=1)
    return np.where(total[:, 0] > 0, ap, np.nan)


def bin_groups(counts, floor=MIN_BIN_CASES):
    """Contiguous groups of bins; a group with fewer than ``floor`` cases joins its larger neighbour, smallest first."""
    groups = [[k] for k in range(len(counts))]
    size = lambda g: sum(counts[k] for k in g)
    while len(groups) > 1:
        i = min(range(len(groups)), key=lambda j: size(groups[j]))
        if size(groups[i]) >= floor:
            break
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
        j = max(nb, key=lambda j: size(groups[j]))
        lo, hi = min(i, j), max(i, j)
        groups[lo:hi + 1] = [groups[lo] + groups[hi]]
    return groups


def macro_f1(y_true, y_pred):
    """5-bin macro-F1 with bins of fewer than 50 true cases merged into a neighbour (None when everything merges)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    counts = [int((y_true == k).sum()) for k in range(N_BINS)]
    groups = bin_groups(counts)
    if len(groups) < 2:
        return None, groups
    to = {k: gi for gi, g in enumerate(groups) for k in g}
    t, p = np.array([to[v] for v in y_true]), np.array([to[v] for v in y_pred])
    f1 = []
    for gi in range(len(groups)):
        tp, fp, fn = int(((t == gi) & (p == gi)).sum()), int(((t != gi) & (p == gi)).sum()), int(((t == gi) & (p != gi)).sum())
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1)), groups


def subsets(t: dict) -> dict:
    marked = t["mark"] != "none"
    unmarked = ~marked & ~t["group"]
    return {"all": np.ones(len(marked), dtype=bool), "marked": marked, "unmarked": unmarked, "switch": unmarked & t["switch"], "group": t["group"]}


# -------------------------------------------------------------------------------------------------------- baselines
def rule_predict(t: dict) -> dict:
    """Pause iff mark: P = 0.99 at a mark, 0.01 at none; bins 3 (0.30 s) at a comma, 4 (0.50 s) at a full stop, 0 at none."""
    marked = t["mark"] != "none"
    pp = np.where(marked, RULE_P["hi"], RULE_P["lo"])
    sec = np.array([RULE_S.get(m, 0.0) for m in t["mark"]])
    probs = np.zeros((len(pp), N_BINS))
    for i, m in enumerate(t["mark"]):
        probs[i, RULE_BIN.get(m, 0)] = 1.0
    return {"pp": pp, "probs": probs, "sec": sec}


def fit_prior(t: dict) -> dict:
    """Per (language, boundary type): P(pause) on the pause-labelled rows, the bin distribution and the median gap of non-zero
    bins on the bin-labelled rows. Falls back to the language, then to all rows, for a key never seen."""
    out = {}
    for lang in sorted(set(t["lang"])) + [None]:
        for typ in list(TYPES) + [None]:
            sel = ((t["lang"] == lang) if lang else True) & ((t["type"] == typ) if typ else True)
            mp, mb = t["plab"] & sel, t["lab"] & sel
            if not mp.any() and not mb.any():
                continue
            y, gap = t["y"][mb], t["gap"][mb]
            out[f"{lang}|{typ}"] = {"n": int(mb.sum()), "n_pause_labelled": int(mp.sum()),
                                        "p": float((t["pause"][mp].sum() + 0.5) / (mp.sum() + 1.0)),
                                        "bins": [float((y == k).sum() + 0.1) / (mb.sum() + 0.5) for k in range(N_BINS)],
                                        "median_s": float(np.median(gap[y >= 1])) if (y >= 1).any() else 0.0}
    return out


def prior_predict(prior: dict, t: dict) -> dict:
    n = len(t["y"])
    pp, probs, sec = np.zeros(n), np.zeros((n, N_BINS)), np.zeros(n)
    for i in range(n):
        e = prior.get(f"{t['lang'][i]}|{t['type'][i]}") or prior.get(f"{t['lang'][i]}|None") or prior["None|None"]
        pp[i], probs[i], sec[i] = e["p"], e["bins"], e["median_s"]
    return {"pp": pp, "probs": probs / probs.sum(1, keepdims=True), "sec": sec}


def fit_logistic(t: dict) -> dict:
    """The study's logistic (C = 1, standardised ``frontend.handoff.pause`` features) for the pause label (rows where both aligners
    agree on it) and its ridge on log seconds over the non-zero bins, in numpy / scipy (no scikit-learn on the cluster)."""
    from scipy.optimize import minimize
    m = t["plab"]
    x, y = t["feat"][m].astype(float), t["pause"][m].astype(float)
    mean, scale = x.mean(0), x.std(0) + 1e-9
    z = np.concatenate([(x - mean) / scale, np.ones((len(x), 1))], 1)

    def fun(w):
        a = z @ w
        loss = np.logaddexp(0, a) - y * a
        grad = z.T @ (1 / (1 + np.exp(-a)) - y)
        reg = np.r_[w[:-1], 0.0]
        return loss.sum() + 0.5 * (reg @ reg), grad + reg

    w = minimize(fun, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x
    paused = t["lab"] & (t["y"] >= 1)
    xd = (t["feat"][paused].astype(float) - mean) / scale
    zd = np.concatenate([xd, np.ones((len(xd), 1))], 1)
    reg = np.eye(zd.shape[1])
    reg[-1, -1] = 0
    wd = np.linalg.solve(zd.T @ zd + reg, zd.T @ np.log(np.maximum(t["gap"][paused].astype(float), 0.01))) if len(zd) else np.zeros(z.shape[1])
    return {"mean": mean.tolist(), "scale": scale.tolist(), "pause": w.tolist(), "duration": wd.tolist()}


def logistic_predict(model: dict, t: dict) -> dict:
    z = np.concatenate([(t["feat"].astype(float) - model["mean"]) / model["scale"], np.ones((len(t["feat"]), 1))], 1)
    pp = 1 / (1 + np.exp(-np.clip(z @ np.array(model["pause"]), -30, 30)))
    sec = np.exp(np.clip(z @ np.array(model["duration"]), -5, 3))
    probs = np.zeros((len(pp), N_BINS))                                  # the study's model has no bin output: pause or none
    probs[:, 0] = 1 - pp
    probs[:, 2] = pp * (sec <= 0.18)
    probs[:, 3] = pp * ((sec > 0.18) & (sec <= 0.40))
    probs[:, 4] = pp * (sec > 0.40)
    return {"pp": pp, "probs": probs, "sec": sec}


def net_predict(net, utts, device="cpu") -> dict:
    pp, probs, sec = predict_net(net, utts, device)
    return {"pp": pp, "probs": probs, "sec": sec}


# ------------------------------------------------------------------------------------------------------- bootstrap
def unit_index(t: dict, mask, unit="speaker"):
    """(unit index per row of the subset, number of units): speakers, or utterances (the studio test speaker is one speaker)."""
    _, idx = np.unique(t["speaker" if unit == "speaker" else "utt"][mask], return_inverse=True)
    return idx, int(idx.max()) + 1 if len(idx) else 0


def boot_counts(n_units, B=BOOT_B, seed=BOOT_SEED, chunk=250):
    """Yield [<=chunk, n_units] multinomial resample counts, B in all; the same sequence for the same arguments."""
    rng = np.random.default_rng(seed)
    left = B
    while left > 0:
        k = min(chunk, left)
        yield rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=k).astype(np.float64)
        left -= k


def paired_boot(t, mask, y, a, b, metric, unit="speaker", B=BOOT_B, seed=BOOT_SEED):
    """Paired bootstrap of ``metric(a) - metric(b)`` over ``unit`` ("speaker" | "utterance") on the rows ``mask``; ``a`` / ``b`` are
    score arrays over the whole table. metric: "auprc" (scores), "logloss" (probabilities), "accuracy" (probabilities thresholded at 0.5).
    Returns point, lo, hi (95%), unit, n_units, n (rows), B."""
    idx, n_units = unit_index(t, mask, unit)
    ys = np.asarray(y, dtype=float)[mask]
    if not len(ys):
        return {"point": None, "lo": None, "hi": None, "unit": unit, "n_units": 0, "n": 0, "B": B}
    sa, sb = np.asarray(a, dtype=float)[mask], np.asarray(b, dtype=float)[mask]
    if metric in ("logloss", "accuracy"):
        def per_row(s):
            if metric == "accuracy":
                return ((s >= 0.5) == (ys > 0.5)).astype(float)
            s = np.clip(s, 1e-6, 1 - 1e-6)
            return -(ys * np.log(s) + (1 - ys) * np.log(1 - s))
        la, lb = per_row(sa), per_row(sb)
        su_a, su_b, nu = (np.bincount(idx, weights=v, minlength=n_units) for v in (la, lb, np.ones(len(ys))))
        point = la.mean() - lb.mean()
        diffs = np.concatenate([(c @ su_a - c @ su_b) / np.maximum(c @ nu, 1) for c in boot_counts(n_units, B, seed)])
    else:
        orders = [np.argsort(-s, kind="stable") for s in (sa, sb)]
        ends = [tie_ends(s[o]) for s, o in zip((sa, sb), orders)]
        point = auprc(ys, sa) - auprc(ys, sb)
        out = []
        for c in boot_counts(n_units, B, seed):
            w = c[:, idx]
            aps = [_ap_rows(w[:, o] * ys[o], w[:, o], e) for o, e in zip(orders, ends)]
            out.append(aps[0] - aps[1])
        diffs = np.concatenate(out)
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5]) if len(diffs) else (float("nan"), float("nan"))
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "unit": unit, "n_units": n_units, "n": int(len(ys)), "B": B}  # noqa: RUF046 - kept as written, the value may be a numpy scalar


# ------------------------------------------------------------------------------------------------------ P5 verdict
STUDIO_PREFIXES = ("rasa:", "indictts:")          # the pinned studio speakers (p_manifest.PINNED): P5 (a) lives on their test speaker


def is_studio(speakers) -> np.ndarray:
    return np.array([str(s).startswith(STUDIO_PREFIXES) for s in speakers], dtype=bool)


def p5_verdict(m: dict) -> dict:
    """README P5 pass rule as amended (P5-2), mechanical. ``m`` (one language):
         a: {n, lb}    marked boundaries of the studio test speaker (pause-labelled), lower bound of accuracy(P) - accuracy(rule)
                       (utterance bootstrap). (a) passes at lb >= -0.02; under 200 marked boundaries it is "not measurable".
         b: {"unmarked": {n, n_speakers, prior_lb, logistic_lb}, "switch": {...}}   boundaries of the test split without the studio
                       speakers; lower bounds (speaker bootstrap) of P's log-loss gain over the class prior and over the logistic.
                       A subset is gated only with >= 300 boundaries from >= 8 speakers, else "not measurable"; it passes when both
                       gains' lower bounds are > 0. (b) passes when a gated subset passes.
       status: "pass" = (a) pass and (b) pass; "fail" when a measured part fails; otherwise "not measurable" (never a pass).
       A missing or NaN bound counts as not met."""
    def ok(v, test):
        return v is not None and not (isinstance(v, float) and math.isnan(v)) and test(v)
    a = m["a"]
    a_status = "not measurable" if a["n"] < MIN_MARKED else ("pass" if ok(a.get("lb"), lambda v: v >= -0.02) else "fail")
    b_by = {}
    for k, v in m.get("b", {}).items():
        if not v or v.get("n", 0) < MIN_B_BOUNDARIES or v.get("n_speakers", 0) < MIN_B_SPEAKERS:
            b_by[k] = "not measurable"
        else:
            b_by[k] = "pass" if ok(v.get("prior_lb"), lambda x: x > 0) and ok(v.get("logistic_lb"), lambda x: x > 0) else "fail"
    b_status = "pass" if "pass" in b_by.values() else ("fail" if "fail" in b_by.values() else "not measurable")
    status = "pass" if a_status == b_status == "pass" else ("fail" if "fail" in (a_status, b_status) else "not measurable")
    return {"a": a_status, "b_by_type": b_by, "b": b_status, "status": status, "passed": status == "pass"}


def verdict_line(lang, v, m) -> str:
    b = ", ".join(f"{k} {st} (n={m['b'].get(k, {}).get('n', 0)}, speakers={m['b'].get(k, {}).get('n_speakers', 0)})" for k, st in v["b_by_type"].items())
    return (f"P5 {lang}: {v['status'].upper()} | (a) studio marked accuracy vs rule: {v['a']} (n={m['a']['n']}, lb={m['a'].get('lb')}) "
            f"| (b) unmarked / switch log-loss gain, non-studio test: {v['b']} [{b}]")


# ----------------------------------------------------------------------------------------------------------- evaluate
def metrics_of(t, methods):
    """method -> subset -> n, pauses, log_loss, auprc (pause-labelled rows: both aligners agree on pause >= 150 ms), f1, mae_s (bin-labelled rows)."""
    out = {}
    subs = subsets(t)
    for name, p in methods.items():
        out[name] = {}
        for sub, sm in subs.items():
            mp, mb = t["plab"] & sm, t["lab"] & sm
            if not mp.any() and not mb.any():
                out[name][sub] = {"n": 0}
                continue
            f1, groups = macro_f1(t["y"][mb], p["probs"][mb].argmax(1)) if mb.any() else (None, [])
            nz = mb & (t["y"] >= 1)
            out[name][sub] = {"n": int(mp.sum()), "pauses": int(t["pause"][mp].sum()), "n_bins": int(mb.sum()),
                                  "log_loss": logloss(t["pause"][mp], p["pp"][mp]) if mp.any() else None,
                                  "auprc": auprc(t["pause"][mp], p["pp"][mp]) if t["pause"][mp].any() else None, "f1": f1, "f1_groups": groups,
                                  "mae_s": float(np.abs(p["sec"][nz] - t["gap"][nz]).mean()) if nz.any() else None, "mae_n": int(nz.sum())}
    return out


def evaluate(labels, feats, ft, pre, mlp, out, device="cpu", corpora=None, boot=BOOT_B, sets=None):
    """README P5 (Amendment P5-2) per language on the test split. ``ft`` / ``pre`` / ``mlp``: checkpoint folders (``ft`` may be
    None: P is then the pretrained model). Every binary metric is on the pause label (both aligners agree on pause >= 150 ms)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train_t = flat(load_utts(labels, feats, sets, ("train",), states=False))
    test_u = load_utts(labels, feats, sets, ("test",), corpora=corpora)
    test_t = flat(test_u)
    nets = {name: load_model(path, device)[0] for name, path in (("P", ft or pre), ("MLP", mlp), ("Ppre", pre)) if path}
    report = {"counts": {}, "metrics": {}, "bootstrap": {}, "verdict": {}, "verdict_lines": {}, "speaker_unverifiable": {}, "n_train_pause_labelled": int(train_t["plab"].sum()),
                  "amendment": "P5-2"}
    if not len(test_t["y"]):
        print("no test-split utterances in the featurized shards: nothing to evaluate (P5 not measurable)")
        (out / "p5.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return report
    studio_all = is_studio(test_t["speaker"])
    print("## Test boundaries per corpus (pause-labelled: both aligners agree, detector_ok)\n")
    print("| language | corpus | marked | unmarked | switch | group | all |\n|---|---|---|---|---|---|---|")
    for lang in sorted(set(test_t["lang"])):
        for corpus in sorted(set(test_t["corpus"][test_t["lang"] == lang])):
            sel = (test_t["lang"] == lang) & (test_t["corpus"] == corpus)
            c = {k: int((test_t["plab"] & sel & s).sum()) for k, s in subsets(test_t).items()}
            c["speaker_unverifiable"] = bool(test_t["unverifiable"][sel].any())
            report["counts"][f"{lang}/{corpus}"] = c
            note = " (speaker disjointness unverifiable: its speaker keys are tutorials)" if c["speaker_unverifiable"] else ""
            print(f"| {lang} | {corpus}{note} | {c['marked']} | {c['unmarked']} | {c['switch']} | {c['group']} | {c['all']} |")
    print()
    pred_all = {name: net_predict(net, test_u, device) for name, net in nets.items()}
    for lang in sorted(set(test_t["lang"])):
        lm = test_t["lang"] == lang
        tr = take(train_t, train_t["lang"] == lang)
        methods = dict(pred_all)
        methods["rule"] = rule_predict(test_t)
        methods["prior"] = prior_predict(fit_prior(tr), test_t) if tr["plab"].any() else None
        methods["logistic"] = logistic_predict(fit_logistic(tr), test_t) if tr["plab"].sum() > 20 else None
        sub_methods = {k: {kk: vv[lm] for kk, vv in v.items()} for k, v in methods.items() if v is not None}
        sub_t = take(test_t, lm)
        studio = studio_all[lm]
        report["speaker_unverifiable"][lang] = float(sub_t["unverifiable"][sub_t["plab"]].mean()) if sub_t["plab"].any() else 0.0
        print(f"## {lang}: test boundaries. Cells: log-loss / AUPRC of pause >= 150 ms (both aligners agree); 5-bin macro-F1; length MAE (s, non-zero bins)\n")
        met = report["metrics"][lang] = metrics_of(sub_t, sub_methods)
        print("| method | " + " | ".join(subsets(sub_t)) + " |\n|---|" + "---|" * len(subsets(sub_t)))
        f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
        for name, per in met.items():
            print(f"| {name} | " + " | ".join("n=0" if not v["n"] else f"{f(v['log_loss'])} / {f(v['auprc'])} / F1 {f(v['f1'])} / MAE {f(v['mae_s'])}"
                                              for v in per.values()) + " |")
        if report["speaker_unverifiable"][lang]:
            print(f"\nMUCS: {100 * report['speaker_unverifiable'][lang]:.0f}% of the pause-labelled test boundaries come from a corpus whose speaker "
                  "keys are tutorials: speaker disjointness unverifiable.")
        print()
        sm = subsets(sub_t)
        y = sub_t["pause"].astype(float)
        bs = report["bootstrap"][lang] = {}

        def comp(key, mask, metric, a, b, unit):
            if a in sub_methods and b in sub_methods:  # noqa: B023 - local def, called only within the same iteration
                bs[key] = paired_boot(sub_t, mask, y, sub_methods[a]["pp"], sub_methods[b]["pp"], metric, unit=unit, B=boot)  # noqa: B023 - local def, called only within the same iteration
                return bs[key]  # noqa: B023 - local def, called only within the same iteration
        # (a): the studio test speaker, marked boundaries, utterance bootstrap, decision accuracy P (threshold 0.5) vs the rule
        mask_a = sub_t["plab"] & sm["marked"] & studio
        n_a = int(mask_a.sum())
        a_res = comp("accuracy_P_minus_rule_studio_marked", mask_a, "accuracy", "P", "rule", "utterance") if n_a >= MIN_MARKED else None
        if a_res:
            assert a_res["unit"] == "utterance" and a_res["n_units"] == len(set(sub_t["utt"][mask_a])), a_res
        if n_a:
            comp("auprc_P_minus_rule_studio_marked", mask_a, "auprc", "P", "rule", "utterance")          # reported only
        # (b): the test split without the studio speakers, speaker bootstrap, log-loss gain over the prior and the logistic
        b_in = {}
        for sub in ("unmarked", "switch"):
            mask_b = sub_t["plab"] & sm[sub] & ~studio
            n_b, n_spk = int(mask_b.sum()), len(set(sub_t["speaker"][mask_b]))
            b_in[sub] = {"n": n_b, "n_speakers": n_spk, "prior_lb": None, "logistic_lb": None}
            if n_b >= MIN_B_BOUNDARIES and n_spk >= MIN_B_SPEAKERS:
                for base in ("prior", "logistic"):
                    r = comp(f"logloss_gain_over_{base}_{sub}", mask_b, "logloss", base, "P", "speaker")
                    if r:
                        assert r["unit"] == "speaker" and r["n_units"] == n_spk and r["n"] == n_b, r
                        b_in[sub][f"{base}_lb"] = r["lo"]
            if n_spk >= 2:                                               # reported only: fine-tuned vs pretrained, P vs the MLP
                if ft:
                    comp(f"logloss_gain_ft_over_pre_{sub}", mask_b, "logloss", "Ppre", "P", "speaker")
                comp(f"logloss_gain_P_over_mlp_{sub}", mask_b, "logloss", "MLP", "P", "speaker")
        if n_a and ft:
            comp("logloss_gain_ft_over_pre_studio_marked", mask_a, "logloss", "Ppre", "P", "utterance")
        print("| comparison (paired bootstrap, 95%) | rows | point | lower | upper | units |\n|---|---|---|---|---|---|")
        for k, v in bs.items():
            r4 = lambda x: x if x is None else round(x, 4)
            print(f"| {k} | {v['n']} | {r4(v['point'])} | {r4(v['lo'])} | {r4(v['hi'])} | {v['n_units']} {v['unit']} |")
        print()
        m = {"a": {"n": n_a, "lb": None if a_res is None else a_res["lo"], "unit": "utterance", "n_units": None if a_res is None else a_res["n_units"]}, "b": b_in}
        v = p5_verdict(m)
        report["verdict"][lang] = dict(inputs=m, **v)
        report["verdict_lines"][lang] = verdict_line(lang, v, m)
    for line in report["verdict_lines"].values():
        print(line)
    (out / "p5.json").write_text(json.dumps(report, indent=1, sort_keys=True, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return report


# -------------------------------------------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("featurize")
    f.add_argument("--labels", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--tagger", required=True, help="folder with model.pt, meta.json, tokenizer files (tagger/muril.py)")
    f.add_argument("--encoder", help="MuRIL config / folder when meta.json's path is not here")
    f.add_argument("--sets")
    f.add_argument("--limit", type=int, help="utterances per shard (smoke)")
    f.add_argument("--max-shards", type=int)
    f.add_argument("--batch", type=int, default=64)
    for name in ("pretrain", "finetune"):
        t = sub.add_parser(name)
        t.add_argument("--labels", type=Path, required=True)
        t.add_argument("--feats", type=Path, required=True)
        t.add_argument("--out", type=Path, required=True)
        t.add_argument("--sets")
        t.add_argument("--arch", choices=("transformer", "mlp"), default="transformer")
        t.add_argument("--epochs", type=int, default=25)
        t.add_argument("--batch", type=int, default=32)
        t.add_argument("--lr", type=float, default=3e-4 if name == "pretrain" else 1e-4)
        t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        t.add_argument("--limit", type=int, help="utterances (smoke)")
        if name == "finetune":
            t.add_argument("--init", type=Path, required=True)
            t.add_argument("--utts", type=Path, required=True, help="one utterance id per line (the filter's choice)")
    e = sub.add_parser("evaluate")
    e.add_argument("--labels", type=Path, required=True)
    e.add_argument("--feats", type=Path, required=True)
    e.add_argument("--ft", type=Path)
    e.add_argument("--pre", type=Path, required=True)
    e.add_argument("--mlp", type=Path)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--sets")
    e.add_argument("--corpora", help="comma list (default: every corpus with test rows)")
    e.add_argument("--boot", type=int, default=BOOT_B)
    e.add_argument("--device", default="cpu")
    a = p.parse_args()
    sets = set(a.sets.split(",")) if getattr(a, "sets", None) else None
    if a.mode == "featurize":
        featurize(a.labels, a.out, MurilEncoder(a.tagger, a.encoder, batch=a.batch), sets, a.limit, a.max_shards)
    elif a.mode == "pretrain":
        tr = load_utts(a.labels, a.feats, sets, ("train",))[:a.limit]
        dev = load_utts(a.labels, a.feats, sets, ("dev",))[:a.limit]
        train(tr, dev, a.out, "pretrain", a.arch, None, a.lr, a.epochs, batch=a.batch, device=a.device)
    elif a.mode == "finetune":
        ids = [l.strip() for l in a.utts.read_text(encoding="utf-8").splitlines() if l.strip()]
        tr = load_utts(a.labels, a.feats, sets, ("train",), utts=ids)[:a.limit]
        corpora = {u["corpus"] for u in tr}
        dev = load_utts(a.labels, a.feats, sets, ("dev",), corpora=corpora)[:a.limit]
        log(finetune_utts=len(tr), listed=len(ids), corpora=sorted(corpora), dev_utts=len(dev))
        if not tr:
            raise SystemExit(f"none of the {len(ids)} listed utterance ids is a featurized train utterance (ids are set-qualified: <set>/<stem>:<rg>:<row>)")
        if len(tr) < len(ids):
            log(warning=f"{len(ids) - len(tr)} listed ids are not featurized train utterances", example=sorted(set(ids) - {u['id'] for u in tr})[:3])
        train(tr, dev, a.out, "finetune", a.arch, a.init, a.lr, a.epochs, batch=a.batch, device=a.device,
              extra={"utts_file": str(a.utts), "utts_listed": len(ids)})
    else:
        evaluate(a.labels, a.feats, a.ft, a.pre, a.mlp, a.out, a.device, set(a.corpora.split(",")) if a.corpora else None, a.boot, sets)


if __name__ == "__main__":
    main()
