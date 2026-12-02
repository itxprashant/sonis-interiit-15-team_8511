"""Joint prosody planner: pitch, loudness, spectral tilt and tempo from text, emotion and neutral registers.

Extends the 10k semantic pitch model with three more heads on the same trunk. All targets are relative to the
enrolled speaker's neutral material, as the pitch targets already were:
  pitch     centered shape + level offset + voicing (unchanged, from semantic_pitch_large.targets)
  loudness  centered dB shape on the 64-point grid + level offset from the neutral reference's mean dB
  tilt      utterance level offset in dB from the neutral reference (log power 1-5 kHz minus 50-1000 Hz)
  tempo     log2 characters-per-second minus the same speaker's neutral median in the same split
Arms: "joint" (all heads) and "pitch only" (same network, extra heads get zero loss), so we can see whether
joint training helps or hurts pitch. Baseline for every dimension is the per-emotion training average.
"""

import argparse
import hashlib
import math
import os
import warnings
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from semantic_pitch import EMOTIONS, GRID, SEED, embeddings, read, write
from semantic_pitch_large import BATCH, HOLDOUTS, LAYERS, SET_NAMES, WIDTH, objective, targets
from prosody_targets import load_prosody

warnings.filterwarnings("ignore", message="Mean of empty slice")
# Extra ESD test sets exist only in the v2 run; they are used when their manifests are present.
EXTRA_SETS = ("esd_acted", "esd_unseen_text")
TRAIN_TARGET = int(os.environ.get("PROSODY_TRAIN_TARGET", 10_000))     # English training clips expected (reserve fills a shortfall)
TRAIN_MIN = int(os.environ.get("PROSODY_TRAIN_MIN", 9_500))
PS, LS, TS, RS = 8., 6., 4., .3       # target scales: semitones, dB, tilt dB, log2 rate
METRICS = ("f0_mae", "p_level", "p_shape", "voiced_f1", "loud_shape", "loud_level", "tilt", "tempo")
HIGHER_BETTER = {"voiced_f1"}
WEIGHTS = {"joint": dict(loud=.5, tilt=.5, tempo=.5), "pitch only": dict(loud=0., tilt=0., tempo=0.)}


# ---------------------------------------------------------------- targets
def add_prosody(work, keep):
    """Attach loudness, tilt and tempo targets to rows that already have pitch targets."""
    grid = (np.arange(GRID) + .5) / GRID
    ref_cache = {}

    def reference(paths):
        if paths not in ref_cache:
            clips = [p for p in map(lambda x: load_prosody(work, x), paths) if p is not None]
            ref_cache[paths] = (None if not clips else (
                float(np.concatenate([c["db"][c["active"]] for c in clips]).mean()),
                float(np.concatenate([c["tilt"][c["active"]] for c in clips]).mean())))
        return ref_cache[paths]

    out = {}
    for split, rows in keep.items():
        out[split], dropped = [], 0
        rate = {}
        for row in rows:
            p = load_prosody(work, row["path"])
            ref = reference(tuple(row["refs"]))
            if p is None or ref is None:
                dropped += 1
                continue
            idx = np.arange(len(p["db"]))
            pos = np.clip(grid * len(p["db"]) - .5, 0, len(p["db"]) - 1)
            m = p["active"][np.rint(pos).astype(int)]
            if m.sum() < 5:
                dropped += 1
                continue
            curve = np.clip(np.interp(pos, idx[p["active"]], p["db"][p["active"]]) - ref[0], -24, 24)
            chars = max(1, len("".join(row["text"].split())))
            row = dict(row, lcurve=curve.astype(np.float32), lmask=m, llevel=float(curve[m].mean()),
                       tilt=float(np.clip(p["tilt"][p["active"]].mean() - ref[1], -15, 15)),
                       ref_db=ref[0], ref_tilt=ref[1], rate=math.log2(chars / max(float(p["dur"]), .2)))
            out[split].append(row)
            if row["emotion"] == "neutral":
                rate.setdefault(row["spk"], []).append(row["rate"])
        centre = {s: float(np.median(v)) for s, v in rate.items() if len(v) >= 3}
        for row in out[split]:
            ok = row["spk"] in centre
            row["tempo_ok"] = ok
            row["tempo"] = float(np.clip(row["rate"] - centre[row["spk"]], -1.2, 1.2)) if ok else 0.
        print(f"Prosody targets {split}: {len(out[split])}/{len(rows)} kept "
              f"({dropped} unusable); tempo reference for {sum(r['tempo_ok'] for r in out[split])} clips", flush=True)
    return out


def normaliser(rows):
    stats = np.array([[r["ref_db"], r["ref_tilt"]] for r in rows])
    return stats.mean(0), stats.std(0) + 1e-3


def to_arrays(rows, ids, device, norm):
    mean, std = norm
    regs = np.array([[(r["register"] - 7) / 8, (r["ref_db"] - mean[0]) / std[0], (r["ref_tilt"] - mean[1]) / std[1]]
                     for r in rows], dtype=np.float32)
    t = (torch.tensor([ids[r["text"]] for r in rows], dtype=torch.long),
         torch.tensor([EMOTIONS.index(r["emotion"]) for r in rows], dtype=torch.long),
         torch.from_numpy(regs),
         torch.tensor([r["level"] / PS for r in rows]),
         torch.from_numpy(np.stack([r["curve"] for r in rows])) / PS,
         torch.from_numpy(np.stack([r["mask"] for r in rows])).float(),
         torch.tensor([r["llevel"] / LS for r in rows]),
         torch.from_numpy(np.stack([r["lcurve"] for r in rows])) / LS,
         torch.from_numpy(np.stack([r["lmask"] for r in rows])).float(),
         torch.tensor([r["tilt"] / TS for r in rows]),
         torch.tensor([r["tempo"] / RS for r in rows]),
         torch.tensor([float(r["tempo_ok"]) for r in rows]))
    return tuple(x.to(device) for x in t)


# ---------------------------------------------------------------- model
class B1FrameTags(nn.Module):
    """Project the frozen B1 audio-frame vector for each emotion into planner space."""
    def __init__(self, condition):
        super().__init__()
        order = ("neutral", "happy", "angry", "sad")  # control3c inherits frame_tts3.EMOTIONS
        state = torch.load(condition, map_location="cpu", weights_only=True)
        table = state["frame_tag"].detach().float()
        if (table.ndim != 2 or table.shape != state["label"].shape or table.shape[0] != len(order)
                or not torch.isfinite(table).all() or not torch.all(table[1:].norm(dim=1) > 0)):
            raise ValueError("Expected four finite trained B1 frame-tag vectors")
        table = table.clone()
        table[0].zero_()  # B1 bypasses frame-tag injection for neutral
        self.register_buffer("tags", table[[order.index(e) for e in EMOTIONS]])
        self.projection = nn.Linear(table.shape[1], WIDTH)
        self.sha256 = hashlib.sha256(Path(condition).read_bytes()).hexdigest()

    def projected(self):
        # One fixed input per emotion. Materialize exactly this table for legacy inference.
        with torch.autocast(self.tags.device.type, enabled=False):
            return self.projection(self.tags)

    def forward(self, labels):
        return F.embedding(labels, self.projected())


def save_planner(net, path, step, score, norm):
    state = net.state_dict()
    checkpoint = dict(step=step, dev_ratio=score, norm=norm)
    if isinstance(net.emotion, B1FrameTags):
        checkpoint["b1_frame_tag"] = dict(emotions=list(EMOTIONS), condition_sha256=net.emotion.sha256,
                                           state=net.emotion.state_dict())
        state = {key: val for key, val in state.items() if not key.startswith("emotion.")}
        state["emotion.weight"] = net.emotion.projected().detach()
    checkpoint["model"] = state
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(checkpoint, tmp_path)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


class ProsodyTransformer(nn.Module):
    def __init__(self, text_width):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(text_width), nn.Linear(text_width, WIDTH))
        self.emotion = nn.Embedding(len(EMOTIONS), WIDTH)
        self.register = nn.Linear(3, WIDTH)
        self.position = nn.Parameter(torch.empty(GRID, WIDTH))
        nn.init.normal_(self.position, std=.015)
        block = nn.TransformerEncoderLayer(WIDTH, 8, dim_feedforward=1024, dropout=.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, LAYERS, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.level = nn.Linear(WIDTH, 4)    # pitch level, loudness level, tilt, tempo
        self.frame = nn.Linear(WIDTH, 3)    # pitch shape, voicing, loudness shape

    def forward(self, text, labels, regs):
        x = self.text(text.float()) + self.position + self.emotion(labels)[:, None] + self.register(regs)[:, None]
        x = self.encoder(x)
        pitch, voicing, loud = self.frame(x).float().unbind(-1)
        pl, ll, tilt, tempo = self.level(x.mean(dim=1)).float().unbind(-1)
        w = voicing.detach().sigmoid()
        centre = lambda s: s - (s * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True).clamp_min(.01)
        return pl, centre(pitch), voicing, ll, centre(loud), tilt, tempo


def loss_fn(out, batch, w):
    pl, ps, voice, ll, ls, tilt, tempo = out
    _, _, _, true_pl, true_pc, pm, true_ll, true_lc, lm, true_tilt, true_tempo, ok = batch
    total = objective(pl, ps, voice, true_pl, true_pc, pm)
    if w["loud"]:
        d = lm.sum(-1).clamp_min(1)
        m = lambda v: ((v * lm).sum(-1) / d).mean()
        sm = lambda a, b: F.smooth_l1_loss(a, b, reduction="none")
        total = total + w["loud"] * (F.smooth_l1_loss(ll, true_ll) + m(sm(ls, true_lc - true_ll[:, None]))
                                     + .5 * m(sm(ll[:, None] + ls, true_lc)))
    if w["tilt"]:
        total = total + w["tilt"] * F.smooth_l1_loss(tilt, true_tilt)
    if w["tempo"]:
        total = total + w["tempo"] * (F.smooth_l1_loss(tempo, true_tempo, reduction="none") * ok).sum() / ok.sum().clamp_min(1)
    return total


def predicted(net, arrays, text_bank, device):
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.inference_mode(), amp:
        outs = [net(text_bank[x], e, r) for x, e, r in zip(*(a.split(BATCH) for a in arrays[:3]))]
    keys = ("p_level", "p_shape", "voice", "l_level", "l_shape", "tilt", "tempo")
    return {k: torch.cat(v).float().cpu().numpy() for k, v in zip(keys, zip(*outs))}


# ---------------------------------------------------------------- baseline and metrics
def average_prediction(train_rows, rows):
    """Per-emotion training average for every dimension, in the model's scaled output units."""
    table = {}
    for e in EMOTIONS:
        sub = [r for r in train_rows if r["emotion"] == e]
        def curve(key, mask, scale):
            c, m = np.stack([r[key] for r in sub]), np.stack([r[mask] for r in sub])
            f = (c * m).sum(0) / np.maximum(1, m.sum(0)) / scale
            return f.mean(), f - f.mean(), m.sum(0) >= .5 * len(sub)
        pl, ps, voice = curve("curve", "mask", PS)
        ll, ls, _ = curve("lcurve", "lmask", LS)
        ok = [r for r in sub if r["tempo_ok"]]
        table[e] = (pl, ps, voice, ll, ls, np.mean([r["tilt"] for r in sub]) / TS,
                    (np.mean([r["tempo"] for r in ok]) / RS) if ok else 0.)
    cols = [np.asarray([table[r["emotion"]][i] for r in rows]) for i in range(7)]
    return dict(zip(("p_level", "p_shape", "voice", "l_level", "l_shape", "tilt", "tempo"), cols))


def clip_errors(rows, pred):
    """Per-clip metric matrix (n, len(METRICS)); NaN where a clip has no tempo reference."""
    out = np.full((len(rows), len(METRICS)), np.nan)
    for i, r in enumerate(rows):
        v, m = r["mask"], r["lmask"]
        got = ((pred["p_level"][i] + pred["p_shape"][i]) * PS)[v]
        true = r["curve"][v]
        voiced = pred["voice"][i] >= 0 if pred["voice"].dtype != bool else pred["voice"][i]
        lgot = ((pred["l_level"][i] + pred["l_shape"][i]) * LS)[m]
        ltrue = r["lcurve"][m]
        out[i] = [np.abs(got - true).mean(), abs(got.mean() - true.mean()),
                  np.abs((got - got.mean()) - (true - true.mean())).mean(),
                  2 * np.count_nonzero(voiced & v) / max(1, voiced.sum() + v.sum()),
                  np.abs((lgot - lgot.mean()) - (ltrue - ltrue.mean())).mean(), abs(lgot.mean() - ltrue.mean()),
                  abs(pred["tilt"][i] * TS - r["tilt"]),
                  abs(pred["tempo"][i] * RS - r["tempo"]) if r["tempo_ok"] else np.nan]
    return out


def by_speaker(rows, errors):
    groups = defaultdict(list)
    for r, e in zip(rows, errors):
        groups[r["spk"]].append(e)
    return np.stack([np.nanmean(np.stack(v), axis=0) for v in groups.values()])


def bootstrap_diff(a, b, reps=2000, seed=SEED):
    """Paired speaker bootstrap of mean(a) - mean(b) for each metric. NaN speakers are ignored per metric."""
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, (reps, n))
    d = a - b
    boots = np.stack([np.nanmean(d[i], axis=0) for i in idx])
    return np.nanmean(d, axis=0), np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)


def dev_score(rows, pred, base_pred, heads):
    """Mean error ratio to the emotion average on the heads an arm trains. Lower is better."""
    cols = [0, 2] + ([4, 6, 7] if heads else [])
    m, b = by_speaker(rows, clip_errors(rows, pred)), by_speaker(rows, clip_errors(rows, base_pred))
    return float(np.nanmean(np.nanmean(m[:, cols], axis=0) / np.nanmean(b[:, cols], axis=0)))


# ---------------------------------------------------------------- run
def text_bank_for(parts, work, smoke, device, fake, read_only=False):
    texts = sorted({r["text"] for rows in parts.values() for r in rows})
    if fake:   # local test only: deterministic stand-in for the frozen Gemma features
        rng = np.random.default_rng(0)
        feats = {t: rng.standard_normal((GRID, 640)).astype(np.float16) for t in texts}
    elif read_only:
        # Reuse the comparison run's exact encoder features without writing to its cache.
        with np.load(work / "prosody_context_full.npz", allow_pickle=False) as cache:
            lookup = {t: i for i, t in enumerate(cache["texts"].tolist())}
            values = cache["features"][[lookup[t] for t in texts]]
        if values.shape[1] != GRID or not np.isfinite(values).all():
            raise ValueError("Invalid cached text features for this grid")
        feats = dict(zip(texts, values))
    else:
        feats = embeddings(texts, "cuda", work / ("prosody_context_smoke.npz" if smoke else "prosody_context_full.npz"))
    ids = {t: i for i, t in enumerate(feats)}
    bank = torch.as_tensor(np.asarray(list(feats.values()), dtype=np.float16), device=device)
    return ids, bank


def train(work, steps, smoke, hindi, fake=False, only=None, b1_condition=None, output=None):
    begin = time.perf_counter()
    output = Path(output) if output is not None else (work / "b1_frame_tag" if b1_condition else work)
    if b1_condition and output.resolve() == work.resolve():
        raise ValueError("Write the B1 planner to a separate output directory from the baseline")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    parts = {k: read(work / f"{k}.json") for k in (*SET_NAMES, *EXTRA_SETS) if (work / f"{k}.json").is_file()}
    holdouts = tuple(k for k in (*HOLDOUTS, *EXTRA_SETS) if k in parts)
    if smoke:
        def short(rows):
            bins = defaultdict(list)
            for r in rows:
                bins[r["corpus"], r["emotion"]].append(r)
            return [r for v in bins.values() for r in v[:18]]
        parts = {k: short(v) for k, v in parts.items()}
    parts = add_prosody(work, targets(work, parts))
    english = parts["en_train"]
    if not smoke and (work / "en_reserve.json").is_file() and len(english) < TRAIN_TARGET:
        reserve = add_prosody(work, targets(work, {"reserve": read(work / "en_reserve.json")}))["reserve"]
        english = english + reserve[:TRAIN_TARGET - len(english)]
    parts["en_train"] = english     # text bank and the report's emotion average must see the reserve rows too
    if not smoke and len(english) < TRAIN_MIN:
        raise ValueError(f"Only {len(english)} usable English training clips; expected about {TRAIN_TARGET}")
    arms = {"joint": english, "pitch only": english}
    if hindi:
        arms["joint + Hindi"] = english + parts["hi_train"]
    if only:      # ablation runs train just the arms named here (same seeds and code as the full run)
        arms = {k: v for k, v in arms.items() if k in only}
        if not arms:
            raise ValueError(f"No arm called {only}")
    norm = normaliser(english)
    ids, bank = text_bank_for(parts, work, smoke, device, fake, read_only=b1_condition is not None)
    held = {k: to_arrays(parts[k], ids, device, norm) for k in holdouts}
    valid = to_arrays(parts["en_dev"], ids, device, norm)
    base = {k: average_prediction(english, parts[k]) for k in (*holdouts, "en_dev")}
    results = {k: {"emotion average": by_speaker(parts[k], clip_errors(parts[k], base[k]))} for k in holdouts}
    preds = {}
    for name, rows in arms.items():
        w = WEIGHTS["pitch only" if name == "pitch only" else "joint"]
        heads = name != "pitch only"
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        net = ProsodyTransformer(bank.size(-1)).to(device)
        if b1_condition:
            # Initialize the shared trunk exactly as in the ordinary label-based fit.
            net.emotion = B1FrameTags(b1_condition).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.02, fused=device.type == "cuda")
        arrays = to_arrays(rows, ids, device, norm)
        cells = Counter((r["lang"], r["emotion"]) for r in rows)
        has_hi = any(r["lang"] == "hi" for r in rows)
        frac = {"en": .85 if has_hi else 1., "hi": .15}
        p = np.array([frac[r["lang"]] / cells[r["lang"], r["emotion"]] for r in rows])
        p /= p.sum()
        first = rng.permutation(len(rows))
        ckpt = output / (("smoke_" if smoke else "") + "prosody_" + name.replace(" ", "_").replace("+", "plus") + ".pt")
        best = float("inf")
        print(f"Training {name}: {sum(q.numel() for q in net.parameters()):,} weights, {steps} updates", flush=True)
        for step in range(steps):
            opt.param_groups[0]["lr"] = 3e-4 * min(1., (step + 1) / 100) * (.2 + .8 * (.5 + .5 * math.cos(math.pi * step / steps)))
            index = first[step * BATCH:(step + 1) * BATCH]
            if len(index) < BATCH:
                index = np.concatenate((index, rng.choice(len(rows), BATCH - len(index), p=p)))
            batch = tuple(a[torch.as_tensor(index, device=device)] for a in arrays)
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
            with amp:
                loss = loss_fn(net(bank[batch[0]], batch[1], batch[2]), batch, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
                print(f"{name} {step + 1}/{steps}: loss={loss.item():.4f}", flush=True)
            if (step + 1) % 200 == 0 or step + 1 == steps:
                score = dev_score(parts["en_dev"], predicted(net.eval(), valid, bank, device), base["en_dev"], heads)
                if score < best and (step + 1) * BATCH >= len(rows):
                    best = score
                    save_planner(net, ckpt, step + 1, score, norm)
                net.train()
        if best == float("inf"):        # smoke runs are shorter than one epoch
            save_planner(net, ckpt, steps, best, norm)
        if b1_condition:
            net.emotion = nn.Embedding(len(EMOTIONS), WIDTH).to(device)
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
        for k in holdouts:
            preds[name, k] = predicted(net.eval(), held[k], bank, device)
            results[k][name] = by_speaker(parts[k], clip_errors(parts[k], preds[name, k]))
            if os.environ.get("PLANNER_SAVE_PREDS"):     # raw outputs and the emotion average, for comparing grids/encoders afterwards
                np.savez(output / f"preds_{name.replace(' ', '_').replace('+', 'plus')}_{k}.npz", ids=np.array([r["id"] for r in parts[k]]),
                         **{f"avg_{key}": np.asarray(v) for key, v in base[k].items()}, **preds[name, k])
            if name == "pitch only":      # these heads get no loss, so their errors are not meaningful
                results[k][name][:, 4:] = np.nan
        write(output / (ckpt.stem + "_ids.json"), [r["id"] for r in rows])
    report(output, parts, results, preds, arms, smoke, time.perf_counter() - begin)


def fmt(row):
    return " | ".join("n/a" if not np.isfinite(x) else f"{x:.3f}" for x in row)


def report(work, parts, results, preds, arms, smoke, seconds):
    L = ["# Joint prosody planner vs emotion average", "",
         "Errors are speaker-weighted (clips averaged within speaker). Units: semitones (f0, pitch level and shape), "
         "dB (loudness, tilt), log2 rate (tempo). Voiced F1 is higher-better; all else lower-better. "
         "Baseline is the per-emotion training average for every dimension.", "",
         "| Test set | Arm | Speakers | " + " | ".join(METRICS) + " |", "|---|---|---:|" + "---:|" * len(METRICS)]
    for split, arms_ in results.items():
        for name, mat in arms_.items():
            L.append(f"| {split} | {name} | {len(mat)} | " + fmt(np.nanmean(mat, axis=0)) + " |")
    L += ["", "## Paired speaker bootstrap, arm minus emotion average [95% CI]", "",
          "Negative is better except voiced_f1. An interval excluding zero on the good side is the only thing that counts as beating the average.", ""]
    for name in arms:
        L += [f"### {name}", "", "| Test set | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
        for split, arms_ in results.items():
            mean, lo, hi = bootstrap_diff(arms_[name], arms_["emotion average"])
            cells = ["n/a" if not np.isfinite(m) else f"{m:+.3f} [{a:+.3f}, {b:+.3f}]" for m, a, b in zip(mean, lo, hi)]
            L.append(f"| {split} | " + " | ".join(cells) + " |")
        L.append("")
    if "joint" in arms:
        rows = parts["en_acted"]
        L += ["## Emotion separation on en_acted (mean over clips)", "",
              "| Emotion | Dimension | True | Joint prediction | Emotion average |", "|---|---|---:|---:|---:|"]
        base = average_prediction(parts["en_train"], rows)
        pred = preds["joint", "en_acted"]
        dims = [("pitch level (st)", lambda r: r["level"], "p_level", PS), ("loudness level (dB)", lambda r: r["llevel"], "l_level", LS),
                ("tilt (dB)", lambda r: r["tilt"], "tilt", TS)]
        for e in EMOTIONS:
            sel = [i for i, r in enumerate(rows) if r["emotion"] == e]
            if not sel:
                continue
            for label, get, key, scale in dims:
                L.append(f"| {e} | {label} | {np.mean([get(rows[i]) for i in sel]):+.2f} | "
                         f"{np.mean(pred[key][sel]) * scale:+.2f} | {np.mean(base[key][sel]) * scale:+.2f} |")
            ok = [i for i in sel if rows[i]["tempo_ok"]]
            if ok:
                L.append(f"| {e} | tempo (log2) | {np.mean([rows[i]['tempo'] for i in ok]):+.3f} | "
                         f"{np.mean(pred['tempo'][ok]) * RS:+.3f} | {np.mean(base['tempo'][ok]) * RS:+.3f} |")
        L.append("")
    L += ["Caveats: these score contours on recordings, before synthesis. Loudness level is partly recording gain for the read-speech "
          "corpora, so loudness shape and tilt are the more trustworthy dimensions. Tempo uses each speaker's neutral rows in the same "
          "split as its reference (at inference this would come from the enrollment clip and its transcript). "
          f"Wall time {seconds:.1f}s."]
    (work / ("smoke_prosody_result.md" if smoke else "prosody_result.md")).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--hindi", action="store_true", help="also train a joint arm with the Hindi expressive clips")
    p.add_argument("--fake-text", action="store_true", help="local tests only")
    p.add_argument("--arms", nargs="*", default=None, help="train only these arms, e.g. --arms joint")
    p.add_argument("--b1-condition", type=Path, help="Final B1 adapter_J3/condition.pt containing frozen frame_tag")
    p.add_argument("--output", type=Path, help="Checkpoint and report directory")
    a = p.parse_args()
    train(a.work, a.steps, a.smoke, a.hindi, a.fake_text, a.arms, a.b1_condition, a.output)
