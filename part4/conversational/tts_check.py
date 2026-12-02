"""Step 4: does the metric separate TTS delivery? OmniVoice reads the SAME text in the SAME voice twice, once prompted by a
read clip of a held-out speaker and once by an extempore clip of that speaker. Writes the clips, their scores and a blind
listening pack (listen.html; the key stays in listen_key.csv). Local research use only: the voices are dataset speakers'."""
import argparse
import html
import json
import os

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from omnivoice import OmniVoice

from common import LANGS, SEED, SR, features, silence_mask, words_of
from extract import Aligner, Encoder, load_group, lowpass, trim
import train  # noqa: F401  (the pickled models are train.Model)

OMNI = os.environ.get("CONV_OMNI", "k2-fsa/OmniVoice")
N_SPEAKERS, N_TEXTS, N_PAIRS = 6, 60, 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output folder of train.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out + "/wav", exist_ok=True)
    rng = np.random.default_rng(SEED)
    man = pd.read_parquet(a.run + "/manifest.parquet")
    test = man[(man.source == "iv") & (man.split == "test") & (man.speed == 1.0)]

    jobs, prompts = [], {}
    for lang in LANGS:
        t = test[(test.lang == lang) & test.duration.between(5, 10)]
        n = t.groupby(["speaker", "style"]).size().unstack().dropna()
        speakers = rng.choice(sorted(n.index), N_SPEAKERS, replace=False)
        for s in speakers:
            for style in ("Read", "Extempore"):
                g = t[(t.speaker == s) & (t["style"] == style)]
                r = g.iloc[int(rng.integers(len(g)))]
                wav = load_group("iv", r.file, g[g.uid == r.uid])[0][1]
                prompts[lang, s, style] = (wav, " ".join(words_of(r.text)))
        pool = test[(test.lang == lang) & ~test.speaker.isin(speakers)]
        pool = pool[pool.text.map(lambda x: 7 <= len(words_of(x)) <= 22 and "<" not in x and "[" not in x)]
        k = 0
        for text_style in ("Read", "Extempore"):                    # half written sentences, half spoken ones
            g = pool[pool["style"] == text_style]
            for r in g.iloc[rng.choice(len(g), N_TEXTS // 2, replace=False)].itertuples():
                for style in ("Read", "Extempore"):
                    jobs.append(dict(key=f"{lang}_{k:02d}_{style}", lang=lang, item=k, speaker=speakers[k % N_SPEAKERS], prompt=style,
                                     text_style=text_style, text=" ".join(words_of(r.text))))
                k += 1

    tts = OmniVoice.from_pretrained(OMNI, device_map="cuda:0", dtype=torch.float16)
    sr_out = int(tts.sampling_rate)
    for j, job in enumerate(jobs):
        wav, ref_text = prompts[job["lang"], job["speaker"], job["prompt"]]
        torch.manual_seed(SEED + job["item"])
        out = tts.generate(text=[job["text"]], language=job["lang"], ref_audio=[(torch.from_numpy(wav)[None], SR)], ref_text=[ref_text])[0]
        sf.write(f"{a.out}/wav/{job['key']}.wav", np.asarray(out, np.float32).reshape(-1), sr_out)
        if j % 40 == 0:
            print(f"tts {j + 1}/{len(jobs)}", flush=True)
    del tts
    torch.cuda.empty_cache()

    import librosa
    models = {n: joblib.load(f"{a.run}/model_{n}.joblib") for n in ("rate", "timing", "lowpass", "lowpass+timing", "wavlm", "wavlm+timing")}
    enc, rows, full, low = Encoder("cuda"), [], [], []
    for lang in LANGS:
        al = Aligner(LANGS[lang][2], "cuda")
        real = [dict(key=f"prompt_{lang}_{s}_{st}", lang=lang, item=-1, speaker=s, prompt=st, text_style="real", text=txt, wav=w)
                for (l, s, st), (w, txt) in prompts.items() if l == lang]
        for job in [x for x in jobs if x["lang"] == lang] + real:
            y = job.pop("wav", None)
            if y is None:
                y, sr = sf.read(f"{a.out}/wav/{job['key']}.wav", dtype="float32")
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            v = np.flatnonzero(~silence_mask(y))
            words = words_of(job["text"])
            spans, _ = al.align(al.emissions([y])[0], words, len(y) / SR, speech_end=v[-1] * 0.01 if len(v) else None)
            f = features(y, words, spans) if spans and all(s[0] is not None for s in spans) else None
            if f is None:
                continue
            c = trim(y)
            full.append(enc([c])[0]); low.append(enc([lowpass(c)])[0]); rows.append(dict(job, **f))
        del al
        torch.cuda.empty_cache()
    d = pd.DataFrame(rows)
    S = dict(d=d, full=np.array(full, np.float32), low=np.array(low, np.float32))
    for n, m in models.items():
        d["p_" + n] = m(S, np.arange(len(d)))
    d.to_csv(a.out + "/scores.csv", index=False)

    summary = {}
    for n in models:
        for lang in LANGS:
            x = d[(d.lang == lang) & (d.item >= 0)].pivot_table(index="item", columns="prompt", values="p_" + n).dropna()
            p = d[(d.lang == lang) & (d.item < 0)]
            summary[f"{n}/{lang}"] = dict(
                n_pairs=len(x), read_prompt=round(float(x.Read.mean()), 3), extempore_prompt=round(float(x.Extempore.mean()), 3),
                share_extempore_higher=round(float((x.Extempore > x.Read).mean()), 3),
                balanced_acc_vs_prompt=round(float(((x.Read < .5).mean() + (x.Extempore > .5).mean()) / 2), 3),
                real_prompts_read=round(float(p[p.prompt == "Read"]["p_" + n].mean()), 3),
                real_prompts_extempore=round(float(p[p.prompt == "Extempore"]["p_" + n].mean()), 3))
    json.dump(summary, open(a.out + "/summary.json", "w"), indent=1)
    print(pd.DataFrame(summary).T.to_string())

    # blind listening pack: same text, same voice, two prompts, random order
    parts, key = [], []
    for lang in LANGS:
        items = rng.choice(N_TEXTS, N_PAIRS, replace=False)
        for i in sorted(items):
            order = ["Read", "Extempore"] if rng.random() < 0.5 else ["Extempore", "Read"]
            pid = f"{lang}_{i:02d}"
            text = next(j["text"] for j in jobs if j["lang"] == lang and j["item"] == i)
            players = "".join(f'<p>{c}: <audio controls preload="none" src="wav/{pid}_{s}.wav"></audio></p>' for c, s in zip("AB", order))
            radios = "".join(f'<label><input type="radio" name="{pid}" value="{c}"> {c}</label> ' for c in ("A", "B", "same"))
            parts.append(f"<div><h3>{pid}</h3><p>{html.escape(text)}</p>{players}<p>Which sounds more conversational (less like reading aloud)? {radios}</p></div>")
            key.append(dict(pair=pid, A=order[0], B=order[1]))
    page = ('<!doctype html><meta charset="utf-8"><title>Listening pack</title><body style="font-family:sans-serif;max-width:46em;margin:auto">'
            '<p>Native listeners only. Judge the delivery, not the words. Rater name: <input id="r"></p>' + "".join(parts) +
            '<button onclick="save()">Save answers</button><script>function save(){const r=document.getElementById("r").value||"rater";'
            'let s="rater,pair,answer\\n";document.querySelectorAll("input[type=radio]:checked").forEach(e=>s+=r+","+e.name+","+e.value+"\\n");'
            'const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([s],{type:"text/csv"}));a.download="answers_"+r+".csv";a.click()}</script>')
    open(a.out + "/listen.html", "w", encoding="utf-8").write(page)
    pd.DataFrame(key).to_csv(a.out + "/listen_key.csv", index=False)
    print("listening pairs", len(key))


if __name__ == "__main__":
    main()
