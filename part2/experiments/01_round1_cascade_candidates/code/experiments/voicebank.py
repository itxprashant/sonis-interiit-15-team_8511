"""Voice-bank test on one enrollee: does a native Hindi voice closer to the enrollment make a better pvc_mix prompt?

One enrollment (one test enrollee, English), Hindi targets. The native part of the pvc_mix prompt (enrollment, 0.3 s,
≤ 10 s of native clips converted into the test enrollee's voice by Seed-VC) comes from one of:
  ivr_near1, ivr_near2, ivr_median, ivr_far   IndicVoices-R Hindi male speakers ranked by ECAPA cosine
                                              between their native part and the enrollment
  indictts                                    the IndicTTS Hindi male artist (the current base system)
plus zeroshot (enrollment only). Every system speaks the same 10 texts with the same seeds (sha1("42|key")).

Stages (env from jobs/env.sh), outputs in OUTPUTS/voicebank_one_speaker/:
  pool      omni  filter IndicVoices-R Hindi and cut each speaker's ≤ 10 s native part
  rank      omni  ECAPA ranking against the enrollment, pick the four voices, write the Seed-VC jobs
  (pipeline/seedvc.py jobs, svc env)
  generate  omni  build the prompts and generate
  score     omni  Whisper-large-v3 CER, MMS-LID p(hi); ECAPA and WavLM via scoring/pair_sim.py
  page      omni  blind page (systems as letters, key in key.json), open page, mel spectrograms
"""
import html
import io
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from common import (DATA, GAP, MIX_NATIVE_MAX, MODELS, NATIVE_DIR, OUTPUTS, SR, cer, load24, peak,  # noqa: E402
                    seed_for, sha as h, write_concat)
from experiments.one_speaker_pvc import ENROLL, ENROLL_TEXT, TEXTS  # noqa: E402
from scoring.pair_sim import PAIR_SIM  # noqa: E402

IVR = DATA / "indicvoices_r" / "Hindi"
OUT = OUTPUTS / "voicebank_one_speaker"
BANK = OUT / "bank"
PROMPTS = OUT / "prompts"
HINDI_BELT = {"Uttar Pradesh", "Madhya Pradesh", "Bihar", "Rajasthan", "Del" "hi", "Haryana", "Uttarakhand",
              "Jharkhand", "Chhattisgarh", "Himachal Pradesh", "Chandigarh"}
MIN_CLIPS = 3
MIN_NATIVE_SEC = 6.0
POOL_MAX = 200
VOICES = ["indictts", "ivr_near1", "ivr_near2", "ivr_median", "ivr_far"]
SYSTEMS = ["zeroshot"] + VOICES
EXTRA_HI = [
    "मेरे गाँव में हर साल मेला लगता है, जहाँ दूर-दूर से लोग आते हैं।",
    "क्या आप मुझे रेलवे स्टेशन जाने का रास्ता बता सकते हैं?",
    "माँ ने आज खाने में दाल, चावल और आलू की सब्ज़ी बनाई है।",
    "ढोल की आवाज़ सुनकर बच्चे घर से बाहर दौड़ पड़े।",
    "हमें अपने पर्यावरण को साफ़ रखने के लिए ज़्यादा पेड़ लगाने चाहिए।",
]
ITEMS = [{"key": f"hi_{i:02d}", "text": t} for i, t in enumerate(TEXTS["hi"] + EXTRA_HI)]


def cer_zero(s):
    m = re.findall(r"[\d.]+", str(s))
    return bool(m) and float(m[0]) == 0.0


def stage_pool():
    import pyarrow.parquet as pq

    meta = ["speaker_id", "gender", "state", "district", "scenario", "snr", "c50", "cer", "duration", "text"]
    rows, n_all = [], 0
    files = sorted(IVR.glob("train-*.parquet"))
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for i, r in enumerate(pf.read_row_group(rg, columns=meta).to_pylist()):
                n_all += 1
                if (r["gender"] == "Male" and r["state"] in HINDI_BELT and r["snr"] >= 40 and r["c50"] >= 40
                        and cer_zero(r["cer"]) and 3 <= r["duration"] <= 10):
                    rows.append({**r, "file": f.name, "rg": rg, "idx": i})
    by = defaultdict(list)
    for r in rows:
        by[r["speaker_id"]].append(r)
    speakers = {}
    for spk, clips in by.items():
        if len(clips) < MIN_CLIPS:
            continue
        chosen, total = [], 0.0
        for c in sorted(clips, key=lambda c: -c["snr"]):
            if total + c["duration"] <= MIX_NATIVE_MAX:
                chosen.append(c)
                total += c["duration"]
        if total >= MIN_NATIVE_SEC:
            speakers[spk] = chosen
    pool = sorted(speakers, key=lambda s: h(f"42|ivr_pool|{s}"))[:POOL_MAX]
    print(f"{len(files)} files, {n_all} clips; {len(rows)} pass the clip filters; {len(by)} speakers, "
          f"{len(speakers)} with ≥ {MIN_CLIPS} clips and ≥ {MIN_NATIVE_SEC} s; pool {len(pool)}", flush=True)

    need = defaultdict(list)
    for spk in pool:
        for k, c in enumerate(speakers[spk]):
            need[(c["file"], c["rg"])].append((c["idx"], spk, k))
    (BANK / "clips").mkdir(parents=True, exist_ok=True)
    (BANK / "raw").mkdir(parents=True, exist_ok=True)
    for n, ((fname, rg), wanted) in enumerate(sorted(need.items())):
        audio = pq.ParquetFile(IVR / fname).read_row_group(rg, columns=["audio"]).column("audio")
        for idx, spk, k in wanted:
            wav, sr = sf.read(io.BytesIO(audio[idx].as_py()["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            wav = peak(librosa.resample(wav, orig_sr=sr, target_sr=SR) if sr != SR else wav)
            sf.write(BANK / "clips" / f"{spk}_{k}.wav", wav, SR, subtype="PCM_16")
        if (n + 1) % 50 == 0:
            print(f"  read {n + 1}/{len(need)} row groups", flush=True)
    out = []
    for spk in pool:
        clips = [{"path": str(BANK / "clips" / f"{spk}_{k}.wav"), "text": c["text"], "dur": c["duration"],
                  "snr": c["snr"], "c50": c["c50"], "scenario": c["scenario"]} for k, c in enumerate(speakers[spk])]
        raw = BANK / "raw" / f"{spk}.wav"
        sec = write_concat([c["path"] for c in clips], raw)
        c0 = speakers[spk][0]
        out.append({"speaker": spk, "state": c0["state"], "district": c0["district"], "clips": clips,
                    "raw": str(raw), "raw_sec": round(sec, 2)})
    (BANK / "pool.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def stage_rank():
    from scoring.models import Speaker
    pool = json.loads((BANK / "pool.json").read_text())
    spk = Speaker(wavlm=False)
    for s in pool:
        s["ecapa_enroll"] = spk.sim(s["raw"], ENROLL)[0]
    pool.sort(key=lambda s: -s["ecapa_enroll"])
    sims = np.array([s["ecapa_enroll"] for s in pool])
    picks = {"ivr_near1": 0, "ivr_near2": 1, "ivr_median": len(pool) // 2, "ivr_far": len(pool) - 1}

    native_ref = json.loads((NATIVE_DIR / "native_ref.json").read_text())
    nclips = {c["id"]: c for c in json.loads((NATIVE_DIR / "clips.json").read_text())}
    ids, total = [], 0.0
    for cid in native_ref["hi_male"]["ids"]:
        if ids and total + nclips[cid]["duration"] > MIX_NATIVE_MAX:
            break
        ids.append(cid)
        total += nclips[cid]["duration"]
    PROMPTS.mkdir(parents=True, exist_ok=True)
    it_raw = BANK / "raw" / "indictts_hi_male.wav"
    write_concat([nclips[i]["path"] for i in ids], it_raw)
    it_sim = spk.sim(it_raw, ENROLL)[0]
    voices = {"indictts": {"speaker": "IndicTTS hi_male", "state": "", "rank": None,
                           "ecapa_enroll": it_sim, "raw": str(it_raw),
                           "clips": [{"path": nclips[i]["path"], "text": nclips[i]["text"]} for i in ids]}}
    for name, r in picks.items():
        voices[name] = {**pool[r], "rank": r + 1}

    print(f"pool {len(pool)}: ECAPA to the test enrollee's enrollment max {sims.max():.3f}, median {np.median(sims):.3f}, "
          f"min {sims.min():.3f}")
    print(f"IndicTTS artist {it_sim:.3f}, above {(sims < it_sim).mean():.0%} of the pool")
    print("top 10:", [(s["speaker"], s["state"], round(s["ecapa_enroll"], 3)) for s in pool[:10]])
    for name in VOICES:
        v = voices[name]
        print(f"  {name}: {v['speaker']} ({v['state'] or '-'}), rank {v['rank']}, ECAPA {v['ecapa_enroll']:.3f}, "
              f"{len(v['clips'])} clips")

    jobs = []
    for name in VOICES:
        v = voices[name]
        v["converted"] = []
        for k, c in enumerate(v["clips"]):
            out = PROMPTS / "clips" / f"{name}_{k}.wav"
            jobs.append({"src": c["path"], "ref": str(ENROLL), "out": str(out)})
            v["converted"].append(str(out))
        v["mixnat"] = str(PROMPTS / f"{name}_mixnat.wav")
        v["mix"] = str(PROMPTS / f"{name}_mix.wav")
        v["mix_text"] = ENROLL_TEXT + " " + " ".join(c["text"].strip() for c in v["clips"])
    (PROMPTS / "clips").mkdir(parents=True, exist_ok=True)
    (PROMPTS / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    (OUT / "voices.json").write_text(json.dumps(voices, ensure_ascii=False, indent=1))
    (BANK / "ranked.json").write_text(json.dumps(
        [{k: s[k] for k in ("speaker", "state", "district", "ecapa_enroll", "raw_sec")} for s in pool], indent=1))


def stage_generate():
    import torch
    from omnivoice import OmniVoice

    voices = json.loads((OUT / "voices.json").read_text())
    for name, v in voices.items():
        mixnat = write_concat(v["converted"], v["mixnat"])
        sf.write(v["mix"], np.concatenate([load24(ENROLL), GAP, load24(v["mixnat"])]), SR, subtype="PCM_16")
        print(f"{name}: native part {mixnat:.1f} s, prompt {sf.info(v['mix']).duration:.1f} s")

    model = OmniVoice.from_pretrained(str(MODELS / "omnivoice"), device_map="cuda", dtype=torch.float16,
                                      load_asr=False)
    cache = {}
    for system in SYSTEMS:
        (OUT / "gen" / system).mkdir(parents=True, exist_ok=True)
        audio_path, text = (str(ENROLL), ENROLL_TEXT) if system == "zeroshot" else \
            (voices[system]["mix"], voices[system]["mix_text"])
        if audio_path not in cache:
            cache[audio_path] = model.create_voice_clone_prompt(ref_audio=audio_path, ref_text=text)
        for it in ITEMS:
            path = OUT / "gen" / system / f"{it['key']}.wav"
            if path.exists():
                continue
            torch.manual_seed(seed_for(it["key"]))
            audio = model.generate(text=it["text"], language="hi", voice_clone_prompt=cache[audio_path],
                                   denoise=True, num_step=32)
            sf.write(path, np.asarray(audio[0], dtype=np.float32).squeeze(), SR)
        print("generated", system, flush=True)


def stage_score():
    import pandas as pd
    import torch

    from scoring.models import LID, Whisper

    voices = json.loads((OUT / "voices.json").read_text())
    asr, lid = Whisper(), LID()
    rows = []
    for system in SYSTEMS:
        for it in ITEMS:
            path = OUT / "gen" / system / f"{it['key']}.wav"
            hyp = asr(path, "hi")
            pr = lid(path)
            rows.append({"system": system, "key": it["key"], "cer": cer(it["text"], hyp),
                         "lid_hi": pr[lid.label["hin"]].item(), "lid_en": pr[lid.label["eng"]].item(),
                         "dur": sf.info(str(path)).duration, "hyp": hyp, "text": it["text"]})
    del asr, lid
    torch.cuda.empty_cache()

    pairs = []
    for system in SYSTEMS:
        for it in ITEMS:
            out = str(OUT / "gen" / system / f"{it['key']}.wav")
            pairs.append({"id": f"{system}::{it['key']}::enroll", "a": out, "b": str(ENROLL)})
            if system != "zeroshot":
                pairs.append({"id": f"{system}::{it['key']}::native", "a": out, "b": voices[system]["raw"]})
    for name in VOICES:
        pairs += [{"id": f"prompt::{name}::raw", "a": voices[name]["raw"], "b": str(ENROLL)},
                  {"id": f"prompt::{name}::converted", "a": voices[name]["mixnat"], "b": str(ENROLL)}]
    (OUT / "pairs.json").write_text(json.dumps(pairs, indent=1))
    subprocess.run([sys.executable, str(PAIR_SIM),
                    str(OUT / "pairs.json"), str(OUT / "pair_sim.csv")], check=True)
    ps = pd.read_csv(OUT / "pair_sim.csv")
    ps[["kind", "a", "b"]] = ps["id"].str.split("::", expand=True)
    out_sim = ps[ps.kind != "prompt"].pivot_table(index=["kind", "a"], columns="b", values=["ecapa", "wavlm"])
    out_sim.columns = [f"{m}_{b}" for m, b in out_sim.columns]
    out_sim = out_sim.reset_index().rename(columns={"kind": "system", "a": "key", "ecapa_enroll": "ecapa",
                                                    "wavlm_enroll": "sim", "ecapa_native": "ecapa_native",
                                                    "wavlm_native": "sim_native"})
    df = pd.DataFrame(rows).merge(out_sim, on=["system", "key"])
    df.to_csv(OUT / "scores.csv", index=False)

    pr = ps[ps.kind == "prompt"].pivot_table(index="a", columns="b", values="ecapa")
    summary = df.groupby("system")[["ecapa", "sim", "ecapa_native", "cer", "lid_hi", "lid_en"]].mean().reindex(SYSTEMS)
    summary.insert(0, "native_to_enroll", [np.nan] + [pr.loc[v, "raw"] for v in VOICES])
    summary.insert(1, "converted_to_enroll", [np.nan] + [pr.loc[v, "converted"] for v in VOICES])
    summary.insert(0, "pool_rank", [None] + [voices[v]["rank"] for v in VOICES])
    summary.to_csv(OUT / "summary.csv")
    print("\nMeans over 10 Hindi texts (ECAPA columns are cosine to the test enrollee's enrollment unless noted)")
    print("native_to_enroll: native speaker before conversion; converted_to_enroll: the prompt's converted part;")
    print("ecapa_native: output against the native speaker (leakage)")
    print(summary.round(3).to_string())
    print("\nCER per text")
    print(df.pivot_table(index="key", columns="system", values="cer")[SYSTEMS].round(3).to_string())


def stage_page():
    import matplotlib
    matplotlib.use("Agg")
    import librosa.display
    import matplotlib.pyplot as plt
    import pandas as pd

    voices = json.loads((OUT / "voices.json").read_text())
    scores = pd.read_csv(OUT / "scores.csv").set_index(["system", "key"])
    page = OUT / "page"
    for d in ["audio", "spec"]:
        (page / "blind" / d).mkdir(parents=True, exist_ok=True)
    (page / "open").mkdir(parents=True, exist_ok=True)
    order = sorted(SYSTEMS, key=lambda s: h(f"42|vb_one_speaker_letters|{s}"))
    letter = {s: "ABCDEF"[i] for i, s in enumerate(order)}
    (page / "blind" / "key.json").write_text(json.dumps(letter, indent=1))
    sf.write(page / "blind" / "audio" / "enroll.wav", load24(ENROLL), SR, subtype="PCM_16")

    def spectrogram(wav_path, png):
        y = librosa.load(str(wav_path), sr=SR)[0]
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=80, hop_length=256), ref=np.max)
        fig, ax = plt.subplots(figsize=(4.2, 1.6), dpi=90)
        librosa.display.specshow(m, sr=SR, hop_length=256, x_axis="time", y_axis="mel", ax=ax, vmin=-80, vmax=0)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=6)
        fig.tight_layout(pad=0.1)
        fig.savefig(png)
        plt.close(fig)

    style = ('<style>body{font-family:sans-serif} td,th{border:1px solid #ccc;padding:4px;vertical-align:top}'
             'table{border-collapse:collapse} td:first-child{max-width:16em} img{display:block;width:300px}</style>')
    blind_rows, open_rows = [], []
    for it in ITEMS:
        b = [f'<td>{it["key"]}<br><small>{html.escape(it["text"])}</small></td>']
        o = list(b)
        for s in sorted(SYSTEMS, key=lambda s: letter[s]):
            src = OUT / "gen" / s / f"{it['key']}.wav"
            name = f"{letter[s]}_{it['key']}"
            (page / "blind" / "audio" / f"{name}.wav").write_bytes(src.read_bytes())
            spectrogram(src, page / "blind" / "spec" / f"{name}.png")
            b.append(f'<td><audio controls preload="none" src="audio/{name}.wav"></audio>'
                     f'<img src="spec/{name}.png"></td>')
        for s in SYSTEMS:
            r = scores.loc[(s, it["key"])]
            name = f"{letter[s]}_{it['key']}"
            o.append(f'<td><audio controls preload="none" src="../blind/audio/{name}.wav"></audio>'
                     f'<img src="../blind/spec/{name}.png"><small>ECAPA {r.ecapa:.3f} · WavLM {r.sim:.3f} · '
                     f'CER {r.cer:.3f} · LID hi {r.lid_hi:.2f}</small></td>')
        blind_rows.append("<tr>" + "".join(b) + "</tr>")
        open_rows.append("<tr>" + "".join(o) + "</tr>")

    enroll_cell = '<p>Enrollment (test enrollee): <audio controls preload="none" src="{}"></audio></p>'
    (page / "blind" / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>Voice bank, blind</title>{style}'
        '<h2>Test enrollee in Hindi: six systems, blind</h2>' + enroll_cell.format("audio/enroll.wav") +
        '<p>Each letter is one system for every row. Rank A–F twice: (1) sounds like the enrollee, (2) sounds like a '
        'native Hindi speaker. The key is in <code>key.json</code>; the labelled page is <code>../open/</code>.</p>'
        '<table><tr><th>text</th>' + "".join(f"<th>{c}</th>" for c in "ABCDEF") + "</tr>" +
        "".join(blind_rows) + "</table>")

    summary = pd.read_csv(OUT / "summary.csv", index_col=0)

    def head(s):
        if s == "zeroshot":
            return "zeroshot<br><small>enrollment only</small>"
        v, r = voices[s], summary.loc[s]
        return (f"{s}<br><small>{html.escape(v['speaker'])} {html.escape(v.get('state') or '')}<br>"
                f"pool rank {v['rank'] or '-'}; native→enrollee {r.native_to_enroll:.3f}; "
                f"converted→enrollee {r.converted_to_enroll:.3f}</small>")

    (page / "open" / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>Voice bank, labelled</title>{style}'
        '<h2>Test enrollee in Hindi: six systems, labelled</h2>' + enroll_cell.format("../blind/audio/enroll.wav") +
        '<table><tr><th>text</th>' + "".join(f"<th>{head(s)}</th>" for s in SYSTEMS) + "</tr>" +
        "".join(open_rows) + "</table>")
    print("blind page:", page / "blind" / "index.html")
    print("open page:", page / "open" / "index.html")


if __name__ == "__main__":
    {"pool": stage_pool, "rank": stage_rank, "generate": stage_generate, "score": stage_score,
     "page": stage_page}[sys.argv[1]]()
