"""Train the same contextual text-to-F0 head on three fixed data mixtures."""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


SEED = 20261125
GRID = int(os.environ.get("PLANNER_GRID", "64"))   # plan points per sentence; must equal plan_frames.GRID. Use a NEW run directory when changing it (cached text features have this many points)
EMOTIONS = tuple(os.environ.get("PLANNER_EMOTIONS", "neutral,happy,angry").split(","))   # v2 run: neutral,happy,angry,sad
ROOT = Path("<ROOT>")
ENCODER_NAME = os.environ.get("PLANNER_ENCODER", "gemma-3-270m-it")   # folder under models/; the ablation runs set this per run directory
ENCODER = ROOT / "models" / ENCODER_NAME
SOURCE = ROOT / "t1_bench/runs/emo_f0_20261125"
ARMS = ("english_full", "english_plus_hindi", "english_20pct")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(work):
    import pyarrow.parquet as pq

    work.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for file in sorted((ROOT / "data/rasa/Hindi").glob("*.parquet")):
        for row in pq.read_table(file, columns=["filename", "duration", "text"]).to_pylist():
            if row["text"] and row["duration"] and 2.5 <= float(row["duration"]) <= 8:
                metadata[Path(row["filename"]).stem] = row["text"].strip()
    manifest = ROOT / "t1_bench/runs/emo_cr/rasa/manifest.json"
    cells = defaultdict(dict)
    for row in read(manifest):
        name = Path(row["path"]).stem
        if (row["lang"] == "hi" and row["ver"] == "orig" and row["emo"] in EMOTIONS
                and name in metadata and Path(row["path"]).is_file()):
            text = metadata[name]
            if any("\u0900" <= c <= "\u097f" for c in text):
                cells[row["spk"], row["emo"]].setdefault(text, dict(
                    id=name, spk=row["spk"], text=text, emotion=row["emo"], path=row["path"], lang="hi"))
    speakers = sorted({key[0] for key in cells})
    if len(speakers) != 2:
        raise ValueError(f"Expected two Hindi Rasa voices, got {speakers}")
    rng = random.Random(SEED)
    hindi = []
    for speaker in speakers:
        for emotion in EMOTIONS:
            pool = sorted(cells[speaker, emotion].values(), key=lambda row: row["id"])
            if len(pool) < 25:
                raise ValueError(f"Insufficient real Hindi data for {speaker}/{emotion}")
            chosen = rng.sample(pool, 25)
            if emotion == "neutral":
                ref = chosen.pop()["path"]
            hindi.extend(dict(row, ref=ref) for row in chosen[:24])
    write(work / "hindi.json", hindi)
    smoke = [r for i, r in enumerate(hindi) if i % 24 < 2]
    for name, rows in (("smoke", smoke), ("full", hindi)):
        write(work / f"hindi_pitch_{name}.json", sorted({r[k] for r in rows for k in ("path", "ref")}))
    print(f"Hindi manifest: {len(hindi)} real clips from {len(speakers)} voices; {len(smoke)} in smoke", flush=True)


def get_banks(work, smoke):
    held = set(read(SOURCE / "planner_split.json")["held_text"])
    english = [r for r in read(SOURCE / "train.json") if r["text"] not in held]
    grouped = {e: [r for r in english if r["emotion"] == e] for e in EMOTIONS[1:]}
    rng = random.Random(SEED)
    subset = [r for e in EMOTIONS[1:] for r in rng.sample(grouped[e], round(len(grouped[e]) * .2))]
    hindi = read(work / "hindi.json")
    if smoke:
        english = [r for group in grouped.values() for r in group[:12]]
        subset = [r for group in grouped.values() for r in group[:4]]
        hindi = [r for i, r in enumerate(hindi) if i % 24 < 2]

    def targets(rows):
        return [dict(r, path=r["emotional"]) for r in rows] + [
            dict(r, path=r["neutral"], emotion="neutral") for r in rows
        ]

    full = targets(english)
    print(f"English training pairs, full={len(english)}, subset={len(subset)}; Hindi targets={len(hindi)}", flush=True)
    return dict(zip(ARMS, (full, full + hindi, targets(subset)))), held


def load_encoder(device):
    """Frozen text encoder named by PLANNER_ENCODER. T5-type models give their encoder only; decoder-only models give their last
    hidden layer (after the final norm), exactly as the original gemma-3-270m-it path did."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    cfg = AutoConfig.from_pretrained(ENCODER)
    tok = AutoTokenizer.from_pretrained(ENCODER)
    if cfg.model_type in ("t5", "mt5", "umt5"):
        from transformers import T5EncoderModel
        mdl = T5EncoderModel.from_pretrained(ENCODER, dtype=torch.bfloat16)
    else:
        mdl = AutoModel.from_pretrained(ENCODER, dtype=torch.bfloat16)
    return tok, mdl.to(device).eval()


def hidden_states(mdl, x):
    kw = {} if "EncoderModel" in type(mdl).__name__ else {"use_cache": False}
    out = mdl(**x, **kw)
    return out.last_hidden_state


def embeddings(texts, device, cache, *, encoder=None):
    import torch

    texts = sorted(set(texts))
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            features = archive["features"]
            if "bf16" in archive.files and texts == archive["texts"].tolist() and np.isfinite(features).all():
                return dict(zip(texts, features))
    tok, mdl = encoder if encoder is not None else load_encoder(device)
    grid = (np.arange(GRID) + .5) / GRID
    features = []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            x = tok(batch, padding=True, truncation=True, max_length=192,
                    return_offsets_mapping=True, return_tensors="pt")
            bounds = x.pop("offset_mapping").numpy()
            states = hidden_states(mdl, x.to(device)).float().cpu().numpy()
            for text, offsets, state in zip(batch, bounds, states):
                valid = offsets[:, 1] > offsets[:, 0]
                if not valid.any():
                    raise ValueError(f"Text has no semantic tokens: {text!r}")
                if not np.isfinite(state[valid]).all():
                    raise ValueError(f"Non-finite semantic features for {text!r}")
                positions = offsets[valid].mean(1) / len(text)
                order = positions.argsort(kind="stable")
                features.append(np.stack([np.interp(grid, positions[order], v[order])
                                          for v in state[valid].T], -1).astype(np.float32))
    features = np.asarray(features)
    if not np.isfinite(features.astype(np.float16)).all():     # the planner stores the bank in float16
        raise ValueError(f"{ENCODER_NAME}: features overflow float16 (max abs {float(np.abs(features).max()):.0f})")
    np.savez(cache, texts=texts, features=features, bf16=True)
    return dict(zip(texts, features))


def train_all(work, smoke):
    import torch
    import torch.nn.functional as F
    from torch import nn
    from tracks import load_pitch, median, to_frames

    start = time.perf_counter()
    torch.set_num_threads(4)
    banks, held = get_banks(work.parent, smoke)
    evaluation = {s: [dict(r, path=r["emotional"]) for r in read(SOURCE / f"{s}.json")]
                  for s in ("dev", "lock")}
    if smoke:
        evaluation = {k: rows[:4] for k, rows in evaluation.items()}
    all_rows = [r for rows in (*banks.values(), *evaluation.values()) for r in rows]
    x = embeddings([r["text"] for r in all_rows], "cuda", work / "contexts.npz")
    print(f"Context and manifest staging: {time.perf_counter() - start:.1f}s", flush=True)
    device = "cpu"
    progress = (torch.arange(GRID, device=device, dtype=torch.float32) + .5) / GRID
    position = torch.stack((progress, torch.sin(torch.pi * progress), torch.cos(torch.pi * progress)), -1)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            width = next(iter(x.values())).shape[-1]
            self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU())
            self.emotion = nn.Embedding(len(EMOTIONS), 8)
            self.gru = nn.GRU(44, 48, batch_first=True, bidirectional=True)
            self.out = nn.Linear(96, 2)

        def forward(self, text, emotion, register):
            n = len(text)
            mood = self.emotion(emotion)[:, None].expand(-1, GRID, -1)
            features = torch.cat((self.project(text), mood, position.expand(n, -1, -1),
                                  register[:, None, None].expand(-1, GRID, 1)), -1)
            return self.out(self.gru(features)[0])

    def batch(rows):
        targets = []
        registers = []
        for r in rows:
            cache = SOURCE if r["lang"] == "en" else work.parent
            reg = median(load_pitch(cache, r["ref"]))
            target = to_frames(load_pitch(cache, r["path"]), GRID, reg)
            if not np.isfinite(target).all() or not target[:, 1].any():
                raise ValueError(f"Unusable pitch target for {r['id']}")
            targets.append(target)
            registers.append((reg - 7) / 8)
        return (torch.as_tensor(np.asarray([x[r["text"]] for r in rows]), device=device),
                torch.tensor([EMOTIONS.index(r["emotion"]) for r in rows], device=device),
                torch.tensor(registers, dtype=torch.float32, device=device),
                torch.as_tensor(np.asarray(targets), device=device))

    def metrics(targets, predictions):
        out = []
        for want, pred in zip(targets, predictions):
            valid, voiced = want[:, 1] >= .5, pred[:, 1] >= .5
            a, b = want[valid, 0], pred[valid, 0]
            if len(a) == 0:
                raise ValueError("Voiced metric requires at least one reference voiced frame")
            corr = np.corrcoef(a, b)[0, 1] if len(a) >= 3 and min(a.std(), b.std()) >= 1e-4 else np.nan
            out.append((np.abs(a - b).mean(), corr, 2 * (voiced & valid).sum() / (valid.sum() + voiced.sum())))
        return out

    def pitch_average(y, e):
        y = y.detach().cpu().numpy()
        e = e.detach().cpu().numpy()
        means = []
        for idx in range(len(EMOTIONS)):
            rows = y[e == idx]
            count = rows[..., 1].sum(0)
            valid = count >= .5 * len(rows)
            f0 = (rows[..., 0] * rows[..., 1]).sum(0) / np.maximum(count, 1)
            means.append(np.stack((f0 * valid, valid), -1))
        return np.asarray(means)

    results, models = [], {}
    batches = {split: batch(rows) for split, rows in evaluation.items()}
    for arm, rows in banks.items():
        begin = time.perf_counter()
        torch.manual_seed(SEED)
        rng = random.Random(SEED)
        model = Head().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        a, b, c, y = batch(rows)
        steps = 12 if smoke else 240
        for step in range(1, steps + 1):
            ids = rng.sample(range(len(y)), min(24, len(y)))
            target = y[ids]
            out = model(a[ids], b[ids], c[ids])
            voiced = target[..., 1] > .5
            loss = F.smooth_l1_loss(out[..., 0][voiced], target[..., 0][voiced] / 8)
            loss += .4 * F.binary_cross_entropy_with_logits(out[..., 1], target[..., 1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if step == 1 or step == steps or step % 60 == 0:
                print(f"{arm} {step}/{steps}: {loss.item():.4f}", flush=True)
        torch.save(model.state_dict(), work / f"{arm}.pt")
        write(work / f"{arm}_training_ids.json", [[r["id"], r["emotion"], r["lang"]] for r in rows])
        models[arm] = model.eval()
        if arm == "english_full":
            avg = pitch_average(y, b)
            np.save(work / "english_emotion_average.npy", avg)
        print(f"{arm} training and save: {time.perf_counter() - begin:.1f}s", flush=True)
    with torch.inference_mode():
        for split, (a, b, c, y) in batches.items():
            target = y.cpu().numpy()
            for name, model in models.items():
                out = model(a, b, c).cpu().numpy()
                voiced = out[..., 1] >= 0
                pred = np.stack((np.clip(8 * out[..., 0], -15, 15) * voiced, voiced), -1)
                for row, values in zip(evaluation[split], metrics(target, pred)):
                    results.append((split, row["id"], row["text"] in held, name, values))
            for row, values in zip(evaluation[split], metrics(target, avg[b.cpu().numpy()])):
                results.append((split, row["id"], row["text"] in held, "emotion average", values))

    lines = ["# Semantic pitch prediction", "",
             "A frozen multilingual Gemma encoder supplies contextual token features. An identical bidirectional GRU "
             "predicts F0 in speaker-relative semitones and voicing at 64 normalized positions in every arm.",
             "",
             "| Training arm | English targets | Hindi targets |",
             "|---|---:|---:|"]
    for label, rows in banks.items():
        lines.append(f"| {label} | {sum(r['lang'] == 'en' for r in rows)} | {sum(r['lang'] == 'hi' for r in rows)} |")
    lines.extend(["", "| English evaluation | Texts | Arm | Clips | Pitch MAE, st ↓ | Shape corr. ↑ | Voiced F1 ↑ |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for split in evaluation:
        for unseen in (False, True):
            for name in ("emotion average", *ARMS):
                vals = [r[4] for r in results if r[0] == split and r[3] == name and (not unseen or r[2])]
                if not vals:
                    continue
                means = [f"{np.mean(v[np.isfinite(v)]):.3f}" if np.isfinite(v).any() else "—"
                         for v in np.asarray(vals).T]
                lines.append(f"| {split} | {'held-out sentences' if unseen else 'all'} | {name} | {len(vals)} | "
                             + " | ".join(means) + " |")
    lines.extend(["", f"End-to-end Python fit and evaluation wall time: {time.perf_counter() - start:.1f}s.",
                  "All heads use the same update budget and English test clips. Hindi targets are real Rasa recordings "
                  "from two speakers with same-speaker neutral enrollment. The scripts differ across emotions."])
    (work / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Result: {work / 'result.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "full"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.work)
    else:
        directory = args.work / args.stage
        directory.mkdir(parents=True, exist_ok=True)
        train_all(directory, args.stage == "smoke")
