"""Train a deeper, level-and-shape text-to-pitch model on the fixed 10k manifests."""

import argparse
import math
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from semantic_pitch import EMOTIONS, GRID, SEED, embeddings, read, write
from semantic_pitch_data import hash_order
from tracks import load_pitch, median, usable


SET_NAMES = ("en_train", "en_dev", "en_acted", "en_unseen_text", "en_read", "hi_train", "hi_acted", "hi_read")
HOLDOUTS = ("en_acted", "en_unseen_text", "en_read", "hi_acted", "hi_read")
WIDTH = 256
LAYERS = 8
BATCH = 64


class PitchTransformer(nn.Module):
    def __init__(self, text_width):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(text_width), nn.Linear(text_width, WIDTH))
        self.emotion = nn.Embedding(len(EMOTIONS), WIDTH)
        self.register = nn.Linear(1, WIDTH)
        self.position = nn.Parameter(torch.empty(GRID, WIDTH))
        nn.init.normal_(self.position, std=.015)
        block = nn.TransformerEncoderLayer(WIDTH, 8, dim_feedforward=1024, dropout=.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, LAYERS, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.level = nn.Linear(WIDTH, 1)
        self.frame = nn.Linear(WIDTH, 2)

    def forward(self, text, labels, register):
        x = (self.text(text.float()) + self.position + self.emotion(labels)[:, None]
             + self.register(register[:, None])[:, None])
        x = self.encoder(x)
        shape, voicing = self.frame(x).float().unbind(-1)
        level = self.level(x.mean(dim=1)).float().squeeze(-1)
        weights = voicing.detach().sigmoid()
        shape = shape - (shape * weights).sum(-1, keepdim=True) / weights.sum(-1, keepdim=True).clamp_min(.01)
        return level, shape, voicing


def targets(work, parts):
    @lru_cache(maxsize=None)
    def pitch(path):
        return load_pitch(work, path)

    @lru_cache(maxsize=None)
    def register(paths):
        valid = [pitch(p) for p in paths if usable(pitch(p)).sum() >= 8]
        return median(np.concatenate(valid)) if valid else None

    keep = {}
    grid = (np.arange(GRID) + .5) / GRID
    for split, rows in parts.items():
        keep[split] = []
        for row in rows:
            hz = pitch(row["path"])
            center = register(tuple(row["refs"]))
            good = usable(hz)
            if center is None or good.sum() < 8:
                continue
            idx = np.arange(len(hz))
            grid_pos = np.clip(grid * len(hz) - .5, 0, len(hz) - 1)
            v = good[np.rint(grid_pos).astype(int)]
            if v.sum() < 5:
                continue
            pattern = np.interp(grid_pos, idx[good], 12 * np.log2(hz[good] / 100))
            curve = np.clip(pattern - center, -24, 24).astype(np.float32)
            level = float(np.mean(curve[v]))
            keep[split].append(dict(row, register=center, level=level, curve=curve, mask=v))
        print(f"Usable pitch targets {split}: {len(keep[split])}/{len(rows)}", flush=True)
    return keep


def small_subset(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[row["corpus"], row["emotion"]].append(row)
    ordered = sorted(cells)
    wanted = round(len(rows) / 5)
    allocations = {key: len(cells[key]) // 5 for key in ordered}
    for key in sorted(ordered, key=lambda k: -(len(cells[k]) % 5))[:wanted - sum(allocations.values())]:
        allocations[key] += 1
    return [r for key in ordered for r in sorted(cells[key], key=lambda row: hash_order(row["id"]))[:allocations[key]]]


def objective(level, shape, voice, true_level, true_curve, voiced):
    absolute = level[:, None] + shape
    denom = voiced.sum(-1).clamp_min(1)
    def masked(values):
        return ((values * voiced).sum(-1) / denom).mean()

    shape_ref = true_curve - true_level[:, None]
    return (F.smooth_l1_loss(level, true_level) +
            masked(F.smooth_l1_loss(shape, shape_ref, reduction="none")) +
            .5 * masked(F.smooth_l1_loss(absolute, true_curve, reduction="none")) +
            .5 * F.binary_cross_entropy_with_logits(voice, voiced))


def to_arrays(rows, text_ids, device):
    tensors = (torch.tensor([text_ids[r["text"]] for r in rows], dtype=torch.long),
               torch.tensor([EMOTIONS.index(r["emotion"]) for r in rows], dtype=torch.long),
               torch.tensor([(r["register"] - 7) / 8 for r in rows]),
               torch.tensor([r["level"] / 8 for r in rows]),
               torch.from_numpy(np.stack([r["curve"] for r in rows])) / 8,
               torch.from_numpy(np.stack([r["mask"] for r in rows])).float())
    return tuple(t.to(device) for t in tensors)


def predicted(net, arrays, text_bank):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        outs = [net(text_bank[idx], e, r) for idx, e, r in zip(*(a.split(BATCH) for a in arrays[:3]))]
        return [torch.cat(fields).cpu().numpy() for fields in zip(*outs)]


def measures(rows, level, shape, voicing):
    groups = defaultdict(list)
    for row, lev, pattern, voice in zip(rows, level, shape, voicing):
        valid = row["mask"]
        estimate = (lev + pattern) * 8
        true = row["curve"][valid]
        got = estimate[valid]
        error = np.abs(got - true)
        center_error = np.abs((got - got.mean()) - (true - true.mean())).mean()
        f1 = 2 * np.count_nonzero(voice & valid) / (voice.sum() + valid.sum())
        hit = np.mean((error <= .5) & voice[valid])
        groups[row["spk"]].append([error.mean(), abs(got.mean() - true.mean()), center_error, f1, hit])
    return np.mean([np.mean(v, axis=0) for v in groups.values()], axis=0)


def average_predictor(rows):
    avg = {}
    for emotion in EMOTIONS:
        subset = [r for r in rows if r["emotion"] == emotion]
        possible = np.stack([r["mask"] for r in subset])
        curve = np.stack([r["curve"] for r in subset])
        support = possible.sum(0)
        f = (curve * possible).sum(0) / np.maximum(1, support) / 8
        level = f.mean()
        avg[emotion] = (level, f - level, support >= .5 * len(subset))
    return avg


def train(work, steps, smoke):
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    begin = time.perf_counter()
    device = torch.device("cuda")
    parts = {key: read(work / f"{key}.json") for key in SET_NAMES}
    if smoke:
        def short(rows):
            bins = defaultdict(list)
            for row in rows:
                bins[row["corpus"], row["emotion"]].append(row)
            return [r for values in bins.values() for r in values[:18]]
        parts = {key: short(rows) for key, rows in parts.items()}
    parts = targets(work, parts)
    english = parts["en_train"]
    if not smoke and len(english) < 10_000 and (work / "en_reserve.json").is_file():
        reserve = targets(work, {"reserve": read(work / "en_reserve.json")})["reserve"]
        english.extend(reserve[:10_000 - len(english)])
    if not smoke and len(english) != 10_000:
        raise ValueError(f"Need exactly 10,000 usable unique English training clips; got {len(english)}")
    arms = {"full English": english, "English + Hindi": english + parts["hi_train"], "20% English": small_subset(english)}
    texts = embeddings((r["text"] for rows in parts.values() for r in rows),
                       "cuda", work / ("context_smoke.npz" if smoke else "context_full.npz"))
    ids = {text: i for i, text in enumerate(texts)}
    text_bank = torch.as_tensor(np.asarray(list(texts.values()), dtype=np.float16), device=device)
    del texts
    held = {label: to_arrays(parts[label], ids, device) for label in HOLDOUTS}
    valid = to_arrays(parts["en_dev"], ids, device)
    curves = average_predictor(english)
    all_scores = {split: {"English emotion average": measures(parts[split], *map(np.asarray, zip(
        *(curves[r["emotion"]] for r in parts[split]))))} for split in HOLDOUTS}
    notes = ["# 10,000-clip semantic pitch comparison", "",
             "| Arm | English clips | Hindi clips | English speakers | Hindi speakers |",
             "|---|---:|---:|---:|---:|"]
    for name, rows in arms.items():
        counts = Counter(r["lang"] for r in rows)
        voices = {lang: len({r["spk"] for r in rows if r["lang"] == lang}) for lang in ("en", "hi")}
        notes.append(f"| {name} | {counts['en']} | {counts['hi']} | {voices['en']} | {voices['hi']} |")
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        net = PitchTransformer(text_bank.size(-1)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.02, fused=True)
        arrays = to_arrays(rows, ids, device)
        cells = Counter((r["lang"], r["emotion"]) for r in rows)
        lang_fraction = {"en": .85 if counts["hi"] else 1., "hi": .15}
        p = np.array([lang_fraction[r["lang"]] / cells[r["lang"], r["emotion"]] for r in rows])
        p /= p.sum()
        first = rng.permutation(len(rows))
        stem = name.replace(" ", "_").replace("+", "plus")
        checkpoint = work / (("smoke_" if smoke else "") + stem + ".pt")
        best = float("inf")
        print(f"Training started: {name}; {sum(p.numel() for p in net.parameters()):,} trainable weights; {steps} updates",
              flush=True)
        for step in range(steps):
            lr = 3e-4 * min(1., (step + 1) / 100) * (.2 + .8 * (.5 + .5 * math.cos(math.pi * step / steps)))
            opt.param_groups[0]["lr"] = lr
            index = first[step * BATCH:(step + 1) * BATCH]
            if len(index) < BATCH:
                index = np.concatenate((index, rng.choice(len(rows), BATCH - len(index), p=p)))
            ix = torch.as_tensor(index, device=device)
            x, e, r, level, curve, mask = (a[ix] for a in arrays)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = net(text_bank[x], e, r)
                loss = objective(*outputs, level, curve, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
                print(f"{name} {step+1}/{steps}: loss={loss.item():.4f}", flush=True)
            if (step + 1) % 200 == 0 or step + 1 == steps:
                dev = predicted(net.eval(), valid, text_bank)
                metrics = measures(parts["en_dev"], dev[0], dev[1], dev[2] >= 0)
                score = float(metrics[0] + metrics[2] + 2 * (1 - metrics[3]))
                if score < best and (step + 1) * BATCH >= len(rows):
                    best = score
                    torch.save({"model": net.state_dict(), "step": step + 1, "dev": metrics.tolist()}, checkpoint)
                net.train()
        net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
        for split, arrays in held.items():
            lev, shape, voice = predicted(net.eval(), arrays, text_bank)
            all_scores[split][name] = measures(parts[split], lev, shape, voice >= 0)
        write(work / (checkpoint.stem + "_ids.json"), [r["id"] for r in rows])
    notes.extend(["", "Scores average clips within speaker, then weight speakers equally. Full F0 and shape use "
                  "reference-voiced frames. Shape is centered per clip. Joint RPA requires a voiced prediction within "
                  "0.5 semitones. The normalized time grid measures contour prediction separately from speech duration.",
                  "", "| Test set | Arm | Clips / speakers | F0 MAE ↓ | Level MAE ↓ | Shape MAE ↓ | Voiced F1 ↑ | Joint RPA ↑ |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for split, scores in all_scores.items():
        rows = parts[split]
        size = f"{len(rows)} / {len({r['spk'] for r in rows})}"
        for model, scores in scores.items():
            notes.append(f"| {split} | {model} | {size} | " + " | ".join(f"{m:.3f}" for m in scores) + " |")
    notes.extend(["", "F0 errors are in semitones. The English acted test uses held-out speakers. The English read and "
                  "Hindi Kathbath checks use held-out speakers and texts. The Hindi Rasa expressive test uses different "
                  "scripts on the same two speakers as the Hindi augmentation. Hindi clips were not used for checkpoint selection.",
                  f"Training and scoring wall time: {time.perf_counter() - begin:.1f}s."])
    (work / ("smoke_result.md" if smoke else "result.md")).write_text("\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int, default=1800)
    a = p.parse_args()
    train(a.work, a.steps, a.smoke)
