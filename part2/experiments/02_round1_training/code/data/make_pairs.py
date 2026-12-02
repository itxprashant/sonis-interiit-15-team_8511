"""(prompt, target) training samples in upstream's webdataset layout, one arm at a time (CPU, minutes).

  python train/data/make_pairs.py --arm a_full|a_cp0 [--num_shards 16] [--seed 0]

Per target clip of speaker X (TRAIN/manifests/omni.parquet), a layout is drawn:
  a_full : nat 0.30, mix 0.30, xl 0.25, plain 0.15      (prompts from train/data/build_prompts.py)
  a_cp0  : real 0.85, plain 0.15                         (control: same targets, real prompts only)
  plain  : target tokens only; upstream's own self-prompt masking and condition dropping (keeps CFG trained)
  paired : audio_tokens = [prompt | target], clean_start_token_idx = len(prompt),
           text = _combine_text(text=target, ref_text=add_punctuation(prompt text)), language_id = target language
A layout with no prompt for X falls back (xl -> nat -> mix -> real); a real/mix prompt is never the target clip.
Writes TRAIN/pairs/<arm>/<lang>_<k>.tar + labels, data_<lang>.lst, data_config.json, pairs.csv, summary.txt.
"""
import argparse
import io
import json
import random
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from train.paths import LANGS, TRAIN  # noqa: E402

FRAME_RATE = 25.0
ARMS = {"a_full": {"nat": 0.30, "mix": 0.30, "xl": 0.25, "plain": 0.15},
        "a_cp0": {"real": 0.85, "plain": 0.15}}
FALLBACK = {"xl": ["xl", "nat", "mix", "real"], "nat": ["nat", "mix", "real"], "mix": ["mix", "nat", "real"],
            "real": ["real"]}


def load_tokens(role):
    out = {}
    for f in sorted((TRAIN / "tokens" / role).glob("p*_*.pt")):
        out.update(torch.load(f))
    return out


def npy_bytes(arr):
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def main():
    from omnivoice.models.omnivoice import _combine_text
    from omnivoice.utils.text import add_punctuation

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--num_shards", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat_en", type=int, default=4, help="English has ~1-2 %% of the hours: each English target\n"
                    "is written this many times, each copy with its own freshly drawn layout and prompt")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    probs = ARMS[args.arm]

    targets = pd.read_parquet(TRAIN / "manifests" / "omni.parquet")
    prompts = pd.read_parquet(TRAIN / "prompts" / "prompts.parquet")
    ttok, ptok = load_tokens("target"), load_tokens("prompt")
    targets = targets[targets.clip_id.isin(ttok)]
    prompts = prompts[prompts.prompt_id.isin(ptok)]
    by = defaultdict(list)                     # (speaker, layout) -> prompt rows
    for r in prompts.itertuples():
        by[(r.speaker, r.layout)].append(r)

    out = TRAIN / "pairs" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    tars = {(lang, k): tarfile.open(out / f"{lang}_{k:03d}.tar", "w") for lang in LANGS for k in range(args.num_shards)}
    labs = {key: open(out / f"{key[0]}_{key[1]:03d}.jsonl", "w", encoding="utf-8") for key in tars}
    counts = defaultdict(lambda: [0, 0.0])
    rows = []
    order = [t for t in targets.itertuples() for _ in range(args.repeat_en if t.lang == "en" else 1)]
    rng.shuffle(order)
    layouts, weights = list(probs), list(probs.values())
    for i, t in enumerate(order):
        tt = ttok[t.clip_id].numpy()
        want = rng.choices(layouts, weights)[0]
        label = {"id": f"{args.arm}_{i:08d}", "language_id": t.lang, "tgt_clip": t.clip_id, "source": t.dataset,
                 "want": want}
        if want == "plain":
            tokens, label["text"], label["kind"] = tt, t.text, "plain"
        else:
            cands, kind = [], None
            for lay in FALLBACK[want]:
                cands = [p for p in by.get((t.speaker, lay), []) if p.real_clip != t.clip_id]
                if cands:
                    kind = lay
                    break
            if not cands:
                continue
            p = rng.choice(cands)
            pt = ptok[p.prompt_id].numpy()
            tokens = np.concatenate([pt, tt], axis=1)
            label.update(text=_combine_text(text=str(t.text), ref_text=add_punctuation(str(p.text))),
                         clean_start_token_idx=int(pt.shape[1]), kind=kind, prompt_id=p.prompt_id,
                         prompt_lang=p.prompt_lang)
        key = (t.lang, i % args.num_shards)
        data = npy_bytes(tokens.astype(np.int16))
        info = tarfile.TarInfo(name=f"{label['id']}.npy")
        info.size = len(data)
        tars[key].addfile(info, io.BytesIO(data))
        labs[key].write(json.dumps(label, ensure_ascii=False) + "\n")
        counts[key][0] += 1
        counts[key][1] += tokens.shape[1] / FRAME_RATE
        rows.append({k: v for k, v in label.items() if k != "text"} | {"lang": t.lang})
    for f in list(tars.values()) + list(labs.values()):
        f.close()

    train = []
    for lang in LANGS:
        lst = out / f"data_{lang}.lst"
        with open(lst, "w") as f:
            for k in range(args.num_shards):
                n, s = counts[(lang, k)]
                if n:
                    f.write(f"{out}/{lang}_{k:03d}.tar {out}/{lang}_{k:03d}.jsonl {n} {s:.1f}\n")
        if lst.stat().st_size:
            train.append({"language_id": lang, "manifest_path": [str(lst)]})
    (out / "data_config.json").write_text(json.dumps({"train": train}, indent=2))
    df = pd.DataFrame(rows)
    df.to_csv(out / "pairs.csv", index=False)
    msg = (f"{args.arm}: {len(df)} samples of {len(order)} targets\n"
           + df.groupby(["lang", "kind"]).size().unstack(fill_value=0).to_string()
           + "\n\nrequested -> used\n" + df.groupby(["want", "kind"]).size().to_string())
    print(msg)
    (out / "summary.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()
