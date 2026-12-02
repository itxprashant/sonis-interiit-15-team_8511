"""(prompt, target) samples for the emotion arm a_emo (CPU, minutes): make_pairs.py with emotion-matched prompts.

  P2C_TRAIN=<root> python train/data/make_pairs_emo.py [--num_shards 16] [--seed 0] [--repeat_en 4]

hi/ta target t of speaker X, Qwen label e of t's transcript (TRAIN/emotion/clip_labels.parquet):
  emomix 0.35   X's real_0 + 0.3 s + emotion-e Rasa clips converted into X     (the inference pvc_mix layout)
  emonat 0.30   the converted emotion-e Rasa clips alone
  xl     0.20   round-1 cross-lingual prompt (only ~2,500 round-1 speakers have one; otherwise the emonat chain)
  plain  0.15   target only (upstream self-prompting and condition dropping keep CFG trained)
  fallbacks: emomix(e) -> emonat(e) -> emomix(neutral) -> emonat(neutral) -> mix -> nat -> real
             emonat(e) -> emomix(e) -> emonat(neutral) -> emomix(neutral) -> nat -> mix -> real
en targets: a_full's layouts with round-1 prompts (nat 0.30 / mix 0.30 / xl 0.25 / plain 0.15), --repeat_en copies.
Prompts and prompt tokens: round 1 (BASE) + this root; target tokens: round 1 + this root (omni_new clips).
Writes TRAIN/pairs/a_emo/ in make_pairs.py's layout (+ "emotion" in every label).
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

from train.data.make_pairs import ARMS, FALLBACK, FRAME_RATE, npy_bytes  # noqa: E402
from train.paths import BASE_TRAIN, LANGS, TRAIN  # noqa: E402

ARM = "a_emo"
EMO_PROBS = {"emomix": 0.35, "emonat": 0.30, "xl": 0.20, "plain": 0.15}


def chain(want, e):
    emo = {"emomix": [("emomix", e), ("emonat", e), ("emomix", "neutral"), ("emonat", "neutral"), ("mix", None),
                      ("nat", None), ("real", None)],
           "emonat": [("emonat", e), ("emomix", e), ("emonat", "neutral"), ("emomix", "neutral"), ("nat", None),
                      ("mix", None), ("real", None)]}
    if want == "xl":
        return [("xl", None)] + emo["emonat"]
    return emo[want]


def load_tokens(role):
    out = {}
    for root in dict.fromkeys([BASE_TRAIN, TRAIN]):
        for f in sorted((root / "tokens" / role).glob("p*_*.pt")):
            out.update(torch.load(f))
    return out


def main():
    from omnivoice.models.omnivoice import _combine_text
    from omnivoice.utils.text import add_punctuation

    ap = argparse.ArgumentParser()
    ap.add_argument("--num_shards", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat_en", type=int, default=4)
    args = ap.parse_args()
    assert TRAIN != BASE_TRAIN, "set P2C_TRAIN to the emotion root"
    rng = random.Random(args.seed)

    targets = pd.read_parquet(TRAIN / "manifests" / "omni.parquet")
    labels = pd.read_parquet(TRAIN / "emotion" / "clip_labels.parquet")
    targets = targets.merge(labels, on="clip_id", how="left")
    prompts = pd.concat([pd.read_parquet(BASE_TRAIN / "prompts" / "prompts.parquet"),
                         pd.read_parquet(TRAIN / "prompts" / "prompts.parquet")]).drop_duplicates("prompt_id")
    ttok, ptok = load_tokens("target"), load_tokens("prompt")
    n_all = len(targets)
    targets = targets[targets.clip_id.isin(ttok)]
    prompts = prompts[prompts.prompt_id.isin(ptok)]
    print(f"{len(targets)} of {n_all} targets have tokens; {len(prompts)} prompts with tokens", flush=True)
    by = defaultdict(list)                  # (speaker, layout, emotion or None) -> prompt rows
    for r in prompts.itertuples():
        e = r.prompt_id.rsplit("_", 1)[-1] if r.layout in ("emomix", "emonat") else None
        by[(r.speaker, r.layout, e)].append(r)

    out = TRAIN / "pairs" / ARM
    out.mkdir(parents=True, exist_ok=True)
    tars = {(lang, k): tarfile.open(out / f"{lang}_{k:03d}.tar", "w") for lang in LANGS for k in range(args.num_shards)}
    labs = {key: open(out / f"{key[0]}_{key[1]:03d}.jsonl", "w", encoding="utf-8") for key in tars}
    counts = defaultdict(lambda: [0, 0.0])
    rows = []
    order = [t for t in targets.itertuples() for _ in range(args.repeat_en if t.lang == "en" else 1)]
    rng.shuffle(order)
    for i, t in enumerate(order):
        tt = ttok[t.clip_id].numpy()
        probs = ARMS["a_full"] if t.lang == "en" else EMO_PROBS
        want = rng.choices(list(probs), list(probs.values()))[0]
        e = t.emotion if isinstance(t.emotion, str) else "neutral"
        label = {"id": f"{ARM}_{i:08d}", "language_id": t.lang, "tgt_clip": t.clip_id, "source": t.dataset,
                 "want": want, "emotion": e if t.lang != "en" else None}
        if want == "plain":
            tokens, label["text"], label["kind"] = tt, t.text, "plain"
        else:
            steps = [(lay, None) for lay in FALLBACK[want]] if t.lang == "en" else chain(want, e)
            cands, kind = [], None
            for lay, em in steps:
                cands = [p for p in by.get((t.speaker, lay, em), []) if p.real_clip != t.clip_id]
                if cands:
                    kind = lay if em is None else f"{lay}:{'match' if em == e else 'neutral'}"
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
        rows.append({k: v for k, v in label.items() if k != "text"} | {"lang": t.lang,
                                                                         "frames": int(tokens.shape[1])})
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
    msg = (f"{ARM}: {len(df)} samples of {len(order)} targets, {df.frames.sum() / FRAME_RATE / 3600:.1f} h of tokens "
           f"(prompt + target)\n" + df.groupby(["lang", "kind"]).size().unstack(fill_value=0).to_string()
           + "\n\nemotion of hi/ta samples\n" + df[df.lang != "en"].groupby(["lang", "emotion"]).size()
           .unstack(fill_value=0).to_string()
           + "\n\nrequested -> used\n" + df.groupby(["want", "kind"]).size().to_string())
    print(msg)
    (out / "summary.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()
