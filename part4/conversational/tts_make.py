"""Paired TTS clips: the same text in the same voice, once in a read tone and once in a conversational tone.

omni   OmniVoice; tone comes from the reference clip (a read vs an extempore clip of one IndicVoices speaker).
       Speakers follow the classifier's split (train / dev -> select + calib / test), texts come from other speakers of that split.
parler Indic Parler-TTS; tone comes from a written description. Used only as a test on a system never trained on.

Local research use only: omni voices are dataset speakers'."""
import argparse
import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from common import LANGS, SEED, SR, words_of

MODELS = os.environ.get("CONV_MODELS", "models")
SPEAKERS = dict(train=40, select=10, calib=10, test=20)
TEXTS = 15                                                  # per speaker
PARLER_PAIRS = 100                                          # per language
TONE = {
    "Read": "{n} reads aloud from a written script in a formal narration style, at a measured and even pace. "
            "The recording is very clear with no background noise.",
    "Extempore": "{n} speaks spontaneously in a casual conversational tone, like chatting with a friend, with natural pauses "
                 "and a varied pace. The recording is very clear with no background noise.",
}
VOICES = {"hi": ["Rohit", "Divya", "Aman", "Rani"], "ta": ["Kavitha", "Jaya"]}


def clean_texts(pool, n, rng):
    """Half written (read-prompt) sentences, half spoken ones, 7-22 words, no tags."""
    p = pool[pool.text.map(lambda x: 7 <= len(words_of(x)) <= 22 and "<" not in x and "[" not in x)].drop_duplicates("text")
    out = []
    for style, k in (("Read", n // 2), ("Extempore", n - n // 2)):
        g = p[p["style"] == style]
        out += [(" ".join(words_of(t)), style) for t in g.text.iloc[rng.choice(len(g), k, replace=False)]]
    return [out[i] for i in rng.permutation(len(out))]


def split_pool(man, lang, split):
    base = man[(man.source == "iv") & (man.lang == lang) & (man.speed == 1.0)]
    if split in ("select", "calib"):
        dev = base[base.split == "dev"]
        spk = sorted(dev.speaker.unique())
        half = set(np.random.default_rng(SEED).permutation(spk)[::2])
        return dev[dev.speaker.isin(half) == (split == "select")]
    return base[base.split == split]


def omni(man, out):
    from omnivoice import OmniVoice
    from extract import load_group
    rng = np.random.default_rng([SEED, 1])
    tts = OmniVoice.from_pretrained(f"{MODELS}/omnivoice", device_map="cuda:0", dtype=torch.float16)
    sr = int(tts.sampling_rate)
    rows = []
    for lang in LANGS:
        for split, n_spk in SPEAKERS.items():
            pool = split_pool(man, lang, split)
            t = pool[pool.duration.between(5, 10)]
            c = t.groupby(["speaker", "style"]).size().unstack().dropna()
            speakers = rng.choice(sorted(c.index), min(n_spk, len(c)), replace=False)
            texts = clean_texts(pool[~pool.speaker.isin(speakers)], len(speakers) * TEXTS, rng)
            for si, s in enumerate(speakers):
                refs = {}
                for tone in ("Read", "Extempore"):
                    g = t[(t.speaker == s) & (t["style"] == tone)]
                    r = g.iloc[[int(rng.integers(len(g)))]]
                    refs[tone] = (load_group("iv", r.file.iloc[0], r)[0][1], " ".join(words_of(r.text.iloc[0])))
                mine = texts[si * TEXTS:(si + 1) * TEXTS]
                for tone, (wav, ref_text) in refs.items():
                    for b in range(0, len(mine), 5):
                        chunk = mine[b:b + 5]
                        keys = [f"omni_{lang}_{split}_{si:02d}_{b + k:02d}_{tone}" for k in range(len(chunk))]
                        torch.manual_seed(SEED + si * 100 + b)          # same seed for both tones
                        o = tts.generate(text=[x for x, _ in chunk], language=[lang] * len(chunk),
                                         ref_audio=[(torch.from_numpy(wav)[None], SR)] * len(chunk), ref_text=[ref_text] * len(chunk))
                        for k, (key, (text, ts), y) in enumerate(zip(keys, chunk, o)):
                            sf.write(f"{out}/wav/{key}.wav", np.asarray(y, np.float32).reshape(-1), sr)
                            rows.append(dict(key=key, system="omni", lang=lang, split=split, speaker=str(s), style=tone,
                                             pair=key.rsplit("_", 1)[0], text_style=ts, text=text))
            print(f"omni {lang} {split}: {len(rows)} clips", flush=True)
            pd.DataFrame(rows).to_csv(f"{out}/meta_omni.csv", index=False)


def parler(man, out):
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer, set_seed
    rng = np.random.default_rng([SEED, 2])
    m = ParlerTTSForConditionalGeneration.from_pretrained(f"{MODELS}/indic-parler-tts").to("cuda:0").eval()
    tok = AutoTokenizer.from_pretrained(f"{MODELS}/indic-parler-tts")
    dtok = AutoTokenizer.from_pretrained(f"{MODELS}/flan-t5-large")
    sr = int(m.config.sampling_rate)
    rows = []
    for lang in LANGS:
        texts = clean_texts(split_pool(man, lang, "test"), PARLER_PAIRS, rng)
        for i, (text, ts) in enumerate(texts):
            name = VOICES[lang][i % len(VOICES[lang])]
            for tone in ("Read", "Extempore"):
                d = dtok(TONE[tone].format(n=name), return_tensors="pt").to("cuda:0")
                p = tok(text, return_tensors="pt").to("cuda:0")
                set_seed(SEED + i)
                with torch.inference_mode():
                    y = m.generate(input_ids=d.input_ids, attention_mask=d.attention_mask, prompt_input_ids=p.input_ids,
                                   prompt_attention_mask=p.attention_mask, do_sample=True, temperature=1.0)
                key = f"parler_{lang}_test_{i:03d}_{tone}"
                sf.write(f"{out}/wav/{key}.wav", y.float().cpu().numpy().reshape(-1), sr)
                rows.append(dict(key=key, system="parler", lang=lang, split="test", speaker=name, style=tone,
                                 pair=key.rsplit("_", 1)[0], text_style=ts, text=text))
            if i % 25 == 0:
                print(f"parler {lang} {i + 1}/{len(texts)}", flush=True)
                pd.DataFrame(rows).to_csv(f"{out}/meta_parler.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{out}/meta_parler.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=["omni", "parler"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out + "/wav", exist_ok=True)
    {"omni": omni, "parler": parler}[a.system](pd.read_parquet(a.manifest), a.out)
