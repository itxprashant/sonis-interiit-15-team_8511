"""Sentence emotion labels with Qwen3-4B-Instruct-2507 (GPU) for the emotion-matched native prompts (arm a_emo).

  P2C_TRAIN=<root> python train/data/emotion_label.py targets [--part k --parts N] [--limit N]   hi/ta targets
  python train/data/emotion_label.py evalset                      the v4 target sentences -> ASSETS/v4/emotion.json
  python train/data/emotion_label.py rasa_check [--limit 100]     text-only accuracy on Rasa's acted styles

One forward pass per sentence, no sampling: the chat prompt asks for one word out of LABELS, and p(label) is the
softmax of the next-token logits over each label's first token (lower-case and capitalised spellings summed),
renormalised over the 7 labels. The label is the argmax; build_prompts_emo.py applies --min_conf on top.
Only unique (language, text) pairs are labelled (Kathbath repeats sentences).
Model: models/qwen3-4b-instruct-2507 (Apache-2.0, open weights; PS: model-generated data from open models only).
Writes TRAIN/emotion/labels_p<k>.parquet (lang, text, emotion, p_<label>), ASSETS/v4/emotion.json,
TRAIN/emotion/rasa_check.txt.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ASSETS, MODELS  # noqa: E402
from train.paths import TRAIN  # noqa: E402

QWEN = MODELS / "qwen3-4b-instruct-2507"
LABELS = ["neutral", "happy", "sad", "angry", "fearful", "surprised", "disgusted"]
# Rasa "quality" (= recording style) -> label; the other styles (ALEXA, BB, DIGI, INDIC, PROPER NOUN, UMANG) are unused
RASA_STYLE = {"CONV": "neutral", "BOOK": "neutral", "NEWS": "neutral", "WIKI": "neutral", "HAPPY": "happy",
              "SAD": "sad", "ANGER": "angry", "FEAR": "fearful", "SURPRISE": "surprised", "DISGUST": "disgusted"}
LANG_NAME = {"hi": "Hindi", "ta": "Tamil", "en": "English"}
SYSTEM = ("You label the emotion a speaker would most naturally express when saying a sentence aloud. "
          "Most everyday sentences are neutral; choose another emotion only when the words clearly carry it.")
OUT = TRAIN / "emotion"


def user_msg(text, lang):
    return (f"Sentence ({LANG_NAME[lang]}): {text}\n"
            f"Emotion, one of: {', '.join(LABELS)}.\nAnswer with the single word only.")


class Labeler:
    def __init__(self, batch_size=64):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.bs = torch, batch_size
        self.tok = AutoTokenizer.from_pretrained(str(QWEN))
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(str(QWEN), dtype=torch.bfloat16, device_map="cuda").eval()
        self.ids = []
        for w in LABELS:
            self.ids.append(sorted({self.tok.encode(v, add_special_tokens=False)[0] for v in (w, w.capitalize())}))
        flat = [i for ids in self.ids for i in ids]
        assert len(flat) == len(set(flat)), f"label first tokens collide: {self.ids}"

    def prompt(self, text, lang):
        return self.tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": user_msg(text, lang)}],
                                            tokenize=False, add_generation_prompt=True)

    def __call__(self, texts, langs):
        """-> [n, 7] probabilities over LABELS."""
        torch = self.torch
        prompts = [self.prompt(t, lang) for t, lang in zip(texts, langs)]
        order = np.argsort([len(p) for p in prompts])
        probs = np.zeros((len(prompts), len(LABELS)), dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, len(order), self.bs):
                idx = order[s:s + self.bs]
                enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
                logp = self.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
                lab = torch.stack([logp[:, ids].logsumexp(-1) for ids in self.ids], -1).softmax(-1)
                probs[idx] = lab.cpu().numpy()
        return probs


def frame(texts, langs, probs):
    df = pd.DataFrame({"lang": langs, "text": texts, "emotion": [LABELS[i] for i in probs.argmax(1)]})
    for j, lab in enumerate(LABELS):
        df[f"p_{lab}"] = probs[:, j]
    return df


def run_targets(args):
    omni = pd.read_parquet(TRAIN / "manifests" / "omni.parquet")
    u = omni[omni.lang.isin(["hi", "ta"])][["lang", "text"]].drop_duplicates().sort_values(["lang", "text"])
    u = u.iloc[args.part::args.parts]
    if args.limit:
        u = u.groupby("lang").head(args.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"labels_p{args.part}.parquet"
    if out.exists() and not args.limit:
        print(f"{out} exists; nothing to do")
        return
    lab = Labeler(args.batch_size)
    t0 = time.time()
    df = frame(u.text.tolist(), u.lang.tolist(), lab(u.text.tolist(), u.lang.tolist()))
    el = time.time() - t0
    df.to_parquet(out, index=False)
    msg = (f"part {args.part}/{args.parts}: {len(df)} sentences in {el:.0f} s ({len(df) / el:.1f}/s)\n"
           + df.groupby(["lang", "emotion"]).size().unstack(fill_value=0).to_string())
    print(msg)
    with open(OUT / "stats.txt", "a") as f:
        f.write(msg + "\n")


def run_evalset(args):
    items = json.loads((ASSETS / "v4" / "items.json").read_text())
    u = sorted({(it["tgt"], it["text"]) for it in items})
    lab = Labeler(args.batch_size)
    df = frame([t for _, t in u], [lg for lg, _ in u], lab([t for _, t in u], [lg for lg, _ in u]))
    (ASSETS / "v4" / "emotion.json").write_text(df.to_json(orient="records", force_ascii=False, indent=1))
    print(df.groupby(["lang", "emotion"]).size().unstack(fill_value=0).to_string())
    for r in df.itertuples():
        print(f"{r.lang} {r.emotion:9s} {max(getattr(r, 'p_' + x) for x in LABELS):.2f}  {r.text}")


def run_rasa_check(args):
    """Rasa sentences were written for their style: the text alone should predict the emotional styles."""
    r = pd.read_parquet(TRAIN / "census" / "rasa.parquet")
    r = r[r.quality.isin(RASA_STYLE)].assign(gold=lambda d: d.quality.map(RASA_STYLE))
    r = r.drop_duplicates(["lang", "text"]).sample(frac=1.0, random_state=0)
    r = r.groupby(["lang", "quality"]).head(args.limit)
    lab = Labeler(args.batch_size)
    t0 = time.time()
    p = lab(r.text.tolist(), r.lang.tolist())
    el = time.time() - t0
    r["pred"] = [LABELS[i] for i in p.argmax(1)]
    r["conf"] = p.max(1)
    lines = [f"{len(r)} Rasa sentences, {len(r) / el:.1f}/s"]
    for lang, g in r.groupby("lang"):
        lines.append(f"\n== {lang}: accuracy {(g.pred == g.gold).mean():.3f} (n={len(g)}); rows gold style, cols predicted")
        lines.append(pd.crosstab(g.quality, g.pred).to_string())
    for thr in (0.0, 0.5, 0.7):
        pred = np.where((r.pred != "neutral") & (r.conf < thr), "neutral", r.pred)
        lines.append(f"min_conf {thr}: accuracy {(pred == r.gold).mean():.3f}, "
                     f"emotional styles {(pred == r.gold)[r.gold != 'neutral'].mean():.3f}, "
                     f"neutral styles {(pred == r.gold)[r.gold == 'neutral'].mean():.3f}")
    msg = "\n".join(lines)
    print(msg)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rasa_check.txt").write_text(msg + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["targets", "evalset", "rasa_check"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    a = ap.parse_args()
    if a.mode == "rasa_check" and not a.limit:
        a.limit = 100
    {"targets": run_targets, "evalset": run_evalset, "rasa_check": run_rasa_check}[a.mode](a)
