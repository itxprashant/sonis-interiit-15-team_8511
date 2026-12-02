"""§4.2 written to spoken on the cluster: the spokenness meter (R2), the spontaneity probe and prompts (R4a), the R4a
synthesis and its measures.

    <python> -m eval.experiments.ps_optional.register_job --data-run r1_data2 --stages meter,probe,tts,measure --out {out}

Stages (all writes in ``--out``):
  meter    MuRIL (frozen, mean-pooled last layer) + logistic regression: spoken (Extempore/Conversation transcripts) vs
           written (Read prompts) of ``--data-run``; speakers split 80/20 by hash; AUC on held-out speakers and the
           content-matched pair test (human spoken vs its formal rewrite) -> meter.json, meter.pkl
  probe    IndicVoices Tamil audio, Read vs Extempore clips (2-15 s): three prompt speakers with a clean clip of each
           style (6-12 s, verification "excellent") are set apart; on the others (speakers split by hash) two logistic
           regressions: on delivery features (``delivery``) and on WavLM-large layer-12 mean/s.d. -> probe.json,
           probe.pkl, prompts/*.wav, prompts.json
  tts      R4a: held-out content-matched pairs, spoken and formal text, under each prompt (3 speakers x 2 styles, and the
           team speaker's Part 2 pvc_mix prompt), one seed per (pair, voice) -> wav/, tts.jsonl
  measure  per clip: delivery features, both probes' P(extempore), Whisper large-v3 and MMS (tam, greedy) word recovery
           against the clip's own text -> measure.jsonl
  agent_tts, agent_measure
           R4b: the rewriter's test messages (``--rewrite-run``): the formal original, the LoRA rewrite (a rewrite that lost
           an anchor falls back to the original, as at run time) and the prompted Sarvam-M rewrite, each read by the
           rules-only frontend (rule labels, IndicXlit + MuRIL rerank, the regex readers), then synthesised in three
           Part 2 voices with one seed per (message, voice); measured like R4a -> agent_*.jsonl
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import pickle
import random
import re
import socket
import time
import unicodedata
from pathlib import Path

import numpy as np

from eval.experiments.prosody_research import pitch as PT
from eval.experiments.written_form.job import (
    Ledger,
    log,
    read_jsonl,
    voice_path,
    voices,
)
from eval.experiments.written_form.keys import native_key

TA_CONS = set("கஙசஞடணதநபமயரலவழளறனஜஷஸஹஶ")
TA_IND = set("அஆஇஈஉஊஎஏஐஒஓஔ")
PULLI = "்"
FEATS = ["artic_rate", "pause_rate", "pause_mean", "f0_sd", "f0_range", "f0_slope", "level_sd"]


def fold(key: str) -> str:
    return "test" if int(hashlib.sha1(f"r2|{key}".encode()).hexdigest()[:8], 16) % 5 == 0 else "train"


def syllables(text: str) -> int:
    t = unicodedata.normalize("NFC", text)
    n = 0
    for i, ch in enumerate(t):
        if ch in TA_IND or ch in TA_CONS and t[i + 1:i + 2] != PULLI:
            n += 1
    return n


def delivery(y: np.ndarray, sr: int, text: str) -> dict | None:
    """Delivery features of one clip: articulation rate (syllables per second of speech), pauses (silent runs >= 150 ms
    between the first and last speech frame) per second and their mean length, F0 s.d., 5-95% range and slope
    (semitones; R03's autocorrelation tracker), and the s.d. of the speech frames' level (dB)."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    hop, win = int(0.010 * sr), int(0.025 * sr)
    if y.size < win * 4:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(y, win)[::hop]
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    speech = db > (np.percentile(db, 95) - 35)
    idx = np.flatnonzero(speech)
    if idx.size < 20:
        return None
    lo, hi = idx[0], idx[-1]
    inner = speech[lo:hi + 1]
    pauses, run = [], 0
    for v in inner:
        if not v:
            run += 1
        else:
            if run * 0.010 >= 0.150:
                pauses.append(run * 0.010)
            run = 0
    span = (hi - lo + 1) * 0.010
    talk = span - sum(pauses)
    syl = syllables(text)
    st = PT.semitones(PT.track(y.astype(np.float32), sr))
    voiced = np.flatnonzero(np.isfinite(st))
    if voiced.size < 20 or talk <= 0 or syl == 0:
        return None
    sv = st[voiced]
    slope = float(np.polyfit(voiced * PT.HOP_S, sv, 1)[0])
    return {"artic_rate": syl / talk, "pause_rate": len(pauses) / span, "pause_mean": float(np.mean(pauses)) if pauses else 0.0,
                "f0_sd": float(np.std(sv)), "f0_range": float(np.percentile(sv, 95) - np.percentile(sv, 5)), "f0_slope": slope,
                "level_sd": float(np.std(db[lo:hi + 1][inner])), "syllables": syl, "speech_s": talk, "pauses": len(pauses)}


def decode_bytes(b):
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


def to16k(y, sr):
    if sr == 16000:
        return y
    import torch
    import torchaudio
    return torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y)), sr, 16000).numpy()


# -------------------------------------------------------------------------------------------------------------- meter
def muril_embed(manifest, texts, batch=64):
    import torch
    from transformers import AutoModel, AutoTokenizer
    path = manifest["models"]["muril"]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).to("cuda").eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        with torch.inference_mode():
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"][..., None].float()
        out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out)


def stage_meter(out, manifest, data):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    spoken, written = read_jsonl(data / "spoken.jsonl"), read_jsonl(data / "written.jsonl")
    pairs = [p for p in read_jsonl(data / "pairs.jsonl") if p.get("formal") and p["formal"] != p["text"]]
    rows = [(r["text"], 1, r["speaker"]) for r in spoken] + [(r["text"], 0, r["speaker"]) for r in written]
    X = muril_embed(manifest, [t for t, _, _ in rows])
    y = np.array([l for _, l, _ in rows])
    tr = np.array([fold(s) == "train" for _, _, s in rows])
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(C=0.5, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
    auc = float(roc_auc_score(y[~tr], clf.predict_proba(sc.transform(X[~tr]))[:, 1]))
    test_pairs = [p for p in pairs if fold(p["speaker"]) == "test"]
    ps = clf.predict_proba(sc.transform(muril_embed(manifest, [p["text"] for p in test_pairs])))[:, 1]
    pf = clf.predict_proba(sc.transform(muril_embed(manifest, [p["formal"] for p in test_pairs])))[:, 1]
    res = {"n_train": int(tr.sum()), "n_test": int((~tr).sum()), "auc_heldout_speakers": round(auc, 4), "pairs_test": len(test_pairs),
               "pair_spoken_above_formal": round(float(np.mean(ps > pf)), 4), "mean_p_spoken": round(float(ps.mean()), 4),
               "mean_p_formal": round(float(pf.mean()), 4)}
    res["r2_passes"] = bool(res["auc_heldout_speakers"] >= 0.90 and res["pair_spoken_above_formal"] >= 0.85)
    (out / "meter.json").write_text(json.dumps(res, indent=1))
    (out / "meter.pkl").write_bytes(pickle.dumps({"scaler": sc, "clf": clf}))
    log(stage="meter", **res)


# -------------------------------------------------------------------------------------------------------------- probe
def verified(report: str) -> bool:
    return "'decision': 'excellent'" in (report or "")


def stage_probe(out, manifest, per_class=1500, n_files=16, seed=4):
    import pyarrow.parquet as pq
    import soundfile as sf
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    rng = random.Random(seed)
    files = sorted(glob.glob(str(Path(manifest["data"]["indicvoices"]) / "tamil" / "*.parquet")))
    rng.shuffle(files)
    meta = []
    for f in files[:n_files]:
        t = pq.read_table(f, columns=["text", "scenario", "speaker_id", "duration", "gender", "verification_report"]).to_pylist()
        for k, r in enumerate(t):
            if r["scenario"] in ("Read", "Extempore") and 2.0 <= r["duration"] <= 15.0 and r["text"] and "[" not in r["text"]:
                meta.append(dict(r, file=f, row=k))
    # prompt speakers: a clean Read and a clean Extempore clip, 6-12 s each
    by_spk = {}
    for m in meta:
        if 6.0 <= m["duration"] <= 12.0 and verified(m["verification_report"]):
            by_spk.setdefault(m["speaker_id"], {}).setdefault(m["scenario"], []).append(m)
    cands = sorted((s for s, d in by_spk.items() if "Read" in d and "Extempore" in d),
                   key=lambda s: hashlib.sha1(f"r4a|{s}".encode()).hexdigest())
    chosen, genders = [], []
    for s in cands:
        g = by_spk[s]["Read"][0]["gender"]
        if len(chosen) == 2 and g in genders and len(set(genders)) == 1:
            continue
        chosen.append(s)
        genders.append(g)
        if len(chosen) == 3:
            break
    (out / "prompts").mkdir(exist_ok=True)
    prompts = {}
    for s in chosen:
        for style in ("Read", "Extempore"):
            m = min(by_spk[s][style], key=lambda x: x["row"])
            b = pq.read_table(m["file"], columns=["audio_filepath"]).slice(m["row"], 1).column("audio_filepath").to_pylist()[0]["bytes"]
            y, sr = decode_bytes(b)
            name = f"iv_{s[-6:]}_{style.lower()}"
            sf.write(str(out / "prompts" / f"{name}.wav"), y, sr)
            prompts[name] = {"speaker": s, "style": style, "gender": m["gender"], "text": unicodedata.normalize("NFC", m["text"]),
                                 "duration": m["duration"], "sha256": hashlib.sha256((out / "prompts" / f"{name}.wav").read_bytes()).hexdigest()}
    (out / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
    # probe clips: other speakers
    pool = [m for m in meta if m["speaker_id"] not in chosen]
    rng.shuffle(pool)
    take = {"Read": [], "Extempore": []}
    per_spk = {}
    for m in pool:
        if len(take[m["scenario"]]) >= per_class or per_spk.get(m["speaker_id"], 0) >= 6:
            continue
        per_spk[m["speaker_id"]] = per_spk.get(m["speaker_id"], 0) + 1
        take[m["scenario"]].append(m)
    clips = take["Read"] + take["Extempore"]
    by_file = {}
    for m in clips:
        by_file.setdefault(m["file"], []).append(m)
    feats, wl, labels, spk = [], [], [], []
    W = WavLM(manifest)
    for f, ms in by_file.items():
        audio = pq.read_table(f, columns=["audio_filepath"]).take([m["row"] for m in ms]).column("audio_filepath").to_pylist()
        for m, a in zip(ms, audio):
            y, sr = decode_bytes(a["bytes"])
            d = delivery(y, sr, m["text"])
            if d is None:
                continue
            feats.append([d[k] for k in FEATS])
            wl.append(W(to16k(y, sr)))
            labels.append(1 if m["scenario"] == "Extempore" else 0)
            spk.append(m["speaker_id"])
    X, Xw, y = np.array(feats), np.array(wl), np.array(labels)
    tr = np.array([fold(s) == "train" for s in spk])
    res = {"clips": len(y), "extempore": int(y.sum()), "read": int((1 - y).sum()), "train": int(tr.sum()), "test": int((~tr).sum())}
    models = {}
    for name, Z in (("delivery", X), ("wavlm", Xw)):
        sc = StandardScaler().fit(Z[tr])
        clf = LogisticRegression(C=0.5, max_iter=3000).fit(sc.transform(Z[tr]), y[tr])
        res[f"auc_{name}"] = round(float(roc_auc_score(y[~tr], clf.predict_proba(sc.transform(Z[~tr]))[:, 1])), 4)
        models[name] = {"scaler": sc, "clf": clf}
    res["delivery_coef"] = dict(zip(FEATS, [round(float(c), 3) for c in models["delivery"]["clf"].coef_[0]]))
    res["means"] = {lab: {k: round(float(X[y == v, i].mean()), 3) for i, k in enumerate(FEATS)} for lab, v in (("read", 0), ("extempore", 1))}
    (out / "probe.json").write_text(json.dumps(res, indent=1))
    (out / "probe.pkl").write_bytes(pickle.dumps(models))
    log(stage="probe", **{k: v for k, v in res.items() if not isinstance(v, dict)})


class WavLM:
    """WavLM-large, layer 12: mean and s.d. over time (2,048 numbers)."""

    def __init__(self, manifest, layer=12):
        import torch
        from transformers import AutoFeatureExtractor, WavLMModel
        self.torch = torch
        path = manifest["models"]["wavlm_large"]
        self.fx = AutoFeatureExtractor.from_pretrained(path)
        self.model = WavLMModel.from_pretrained(path).to("cuda").eval()
        self.layer = layer

    def __call__(self, x):
        x = x[:16000 * 20]
        inp = self.fx(x, sampling_rate=16000, return_tensors="pt").input_values.to("cuda")
        with self.torch.inference_mode():
            h = self.model(inp, output_hidden_states=True).hidden_states[self.layer][0].float()
        return np.concatenate([h.mean(0).cpu().numpy(), h.std(0).cpu().numpy()])


# ---------------------------------------------------------------------------------------------------------------- tts
def r4a_pairs(data, n=120):
    rows = [p for p in read_jsonl(data / "pairs.jsonl") if fold(p["speaker"]) == "test" and p.get("formal")
            and p["formal"] != p["text"] and 6 <= len(p["formal"].split()) <= 30]
    rows.sort(key=lambda p: hashlib.sha1(f"r4a|{p['text']}".encode()).hexdigest())
    return [dict(p, pid=hashlib.sha1(p["text"].encode()).hexdigest()[:10]) for p in rows[:n]]


def r4a_requests(pairs, prompt_names):
    out = []
    for p in pairs:
        for v in prompt_names:
            seed = int(hashlib.sha1(f"4|r4a|{p['pid']}|{v}".encode()).hexdigest()[:8], 16)
            for reg in ("spoken", "formal"):
                text = p["text"] if reg == "spoken" else p["formal"]
                out.append({"id": hashlib.sha1(f"{p['pid']}|{v}|{reg}".encode()).hexdigest()[:16], "pid": p["pid"], "voice": v,
                                "register": reg, "text": text, "seed": seed, "language": "ta"})
    return out


def stage_tts(out, manifest, reqs, prompts_meta):
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    led = Ledger(out / "tts.jsonl")
    todo = [r for r in reqs if r["id"] not in led.rows]
    log(stage="tts", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    (out / "wav").mkdir(exist_ok=True)
    model = OmniVoice.from_pretrained(manifest["models"]["tts"], device_map="cuda:0", dtype=torch.float16)
    rate = int(model.sampling_rate)
    V = voices()
    prompts = {}
    for v in sorted({r["voice"] for r in todo}):
        if v in prompts_meta:
            prompts[v] = model.create_voice_clone_prompt(ref_audio=str(out / "prompts" / f"{v}.wav"), ref_text=prompts_meta[v]["text"])
        else:
            path = voice_path(manifest, V[v])
            prompts[v] = model.create_voice_clone_prompt(ref_audio=str(path), ref_text=V[v]["text"])
    for n, r in enumerate(todo):
        torch.manual_seed(r["seed"])
        t0 = time.time()
        wav = np.asarray(model.generate(text=r["text"], language="ta", voice_clone_prompt=prompts[r["voice"]])[0], dtype=np.float32).reshape(-1)
        sf.write(out / "wav" / f"{r['id']}.wav", wav, rate)
        led.add({"id": r["id"], "seconds": round(wav.size / rate, 3), "gen_seconds": round(time.time() - t0, 3)})
        if n % 200 == 0:
            log(stage="tts", done=n, of=len(todo))
    del model
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------------ measure
def stage_measure(out, manifest, reqs, ledger="measure.jsonl", probe_run=None):
    import torch
    from transformers import (
        AutoFeatureExtractor,
        Wav2Vec2ForCTC,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    from eval.experiments.written_form.job import greedy
    led = Ledger(out / ledger)
    tts = Ledger(out / "tts.jsonl").rows
    todo = [r for r in reqs if r["id"] in tts and r["id"] not in led.rows]
    log(stage="measure", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    pdir = Path(manifest["remote_workspace"]) / "runs" / probe_run / "out" if probe_run else out
    probe = pickle.loads((pdir / "probe.pkl").read_bytes())
    W = WavLM(manifest)
    wproc = WhisperProcessor.from_pretrained(manifest["models"]["whisper"])
    wmodel = WhisperForConditionalGeneration.from_pretrained(manifest["models"]["whisper"], dtype=torch.float16).to("cuda").eval()
    mpath = manifest["models"]["mms"]
    vocab = json.loads((Path(mpath) / "vocab.json").read_text(encoding="utf-8"))["tam"]
    inv = {i: c for c, i in vocab.items()}
    mfx = AutoFeatureExtractor.from_pretrained(mpath)
    mms = Wav2Vec2ForCTC.from_pretrained(mpath, target_lang="tam", ignore_mismatched_sizes=True).to("cuda").eval()
    mms.load_adapter("tam")

    def recovery(heard, text):
        keys = {native_key(w) for w in re.sub(r"[^\w஀-௿ ]", " ", heard).split()}
        words = re.sub(r"[^\w஀-௿ ]", " ", text).split()
        return sum(native_key(w) in keys for w in words) / max(1, len(words))

    for n, r in enumerate(todo):
        y, sr = read_audio_any(out / "wav" / f"{r['id']}.wav")
        x = to16k(y, sr)
        rec = {"id": r["id"]}
        d = delivery(y, sr, r["text"])
        rec["delivery"] = d
        if d is not None:
            z = np.array([[d[k] for k in FEATS]])
            m = probe["delivery"]
            rec["p_ext_delivery"] = round(float(m["clf"].predict_proba(m["scaler"].transform(z))[0, 1]), 4)
        mw = probe["wavlm"]
        rec["p_ext_wavlm"] = round(float(mw["clf"].predict_proba(mw["scaler"].transform(W(x)[None]))[0, 1]), 4)
        feats = wproc(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        with torch.inference_mode():
            ids = wmodel.generate(input_features=feats, language="ta", task="transcribe", max_new_tokens=220)
            logits = mms(mfx(x, sampling_rate=16000, return_tensors="pt").input_values.to("cuda")).logits[0]
        rec["whisper"] = wproc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        rec["mms"] = greedy(torch.log_softmax(logits.float(), -1).cpu().numpy(), inv, vocab["<pad>"])
        rec["rec_whisper"] = round(recovery(rec["whisper"], r["text"]), 4)
        rec["rec_mms"] = round(recovery(rec["mms"], r["text"]), 4)
        led.add(rec)
        if n % 200 == 0:
            log(stage="measure", done=n, of=len(todo))


# ---------------------------------------------------------------------------------------------------------------- R4b
AGENT_VOICES = ("member_k_pvcmix_ta", "v3_bn_male_bn_ta", "v3_gu_female_en_ta")
FACTS = "tokens"                     # R4b: R3's token anchors; R4c: "runs" (--facts runs)


def frontend_rules(texts, manifest, pair="ta-en"):
    """The rules-only frontend (``eval/runner/frontends.py`` Rules): no trained tagger, IndicXlit + MuRIL rerank for the
    words that need it, the regex readers for facts."""
    from frontend.common.reading.pipeline import render
    from frontend.common.reading.rule_labels import rule_labels

    from eval.runner.frontends import _name_fn
    from eval.runner.prep import xlit_for
    from frontend.common.xlit_rerank import Transliterator
    its = [{"id": str(i), "text": t, "words": t.split(), "pair": pair} for i, t in enumerate(texts)]
    L = {it["id"]: rule_labels(it["words"], pair) for it in its}
    X = xlit_for(its, L, Transliterator(manifest["models"]["xlit"], mlm=manifest["models"]["muril"]))
    out = []
    for it in its:
        try:
            out.append(render(it["text"], L[it["id"]], pair, X[it["id"]]["words"], _name_fn(X[it["id"]])))
        except Exception:                                      # the frontend's own fallback: the raw text  # noqa: BLE001 - broad catch kept as in the run
            out.append(it["text"])
    return out


def agent_requests(out, manifest, rewrite_run):
    import torch

    from eval.experiments.ps_optional.rewriter_job import anchors, fact_runs
    if FACTS == "runs":                                             # R4c: the digit / Latin runs (R3c's facts)
        anchors = fact_runs
    src = Path(manifest["remote_workspace"]) / "runs" / rewrite_run / "out"
    test = read_jsonl(src / "test_agent.jsonl")
    lora = {r["id"]: r["output"] for r in read_jsonl(src / "lora_agent.jsonl")}
    prom = {r["id"]: r["output"] for r in read_jsonl(src / "prompted_agent.jsonl")}
    rows = []
    for t in test:
        for system, text in (("identity", t["formal"]), ("lora", lora.get(t["id"]) or ""), ("prompted", prom.get(t["id"]) or "")):
            fell = system != "identity" and not (text and set(anchors(t["formal"])) <= set(anchors(text)))
            rows.append({"mid": t["id"], "system": system, "raw": t["formal"] if fell else text, "fallback": fell})
    spoken = frontend_rules([r["raw"] for r in rows], manifest)
    torch.cuda.empty_cache()
    reqs = []
    for r, sp in zip(rows, spoken):
        for v in AGENT_VOICES:
            seed = int(hashlib.sha1(f"4|r4b|{r['mid']}|{v}".encode()).hexdigest()[:8], 16)
            reqs.append(dict(r, id=hashlib.sha1(f"r4b|{r['mid']}|{r['system']}|{v}".encode()).hexdigest()[:16], voice=v, text=sp,
                             seed=seed, language="ta"))
    (out / "agent_requests.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in reqs), encoding="utf-8")
    return reqs


def read_audio_any(path):
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-run", required=True, help="the register_data run whose texts and pairs are used")
    p.add_argument("--rewrite-run", help="R4b: the rewriter run whose test messages are synthesised")
    p.add_argument("--stages", default="meter,probe,tts,measure")
    p.add_argument("--pairs", type=int, default=120)
    p.add_argument("--probe-run", help="read probe.pkl from this run (R4b runs in a run of its own)")
    p.add_argument("--facts", choices=("tokens", "runs"), default="tokens", help="R4b/R4c: what a rewrite must keep")
    p.add_argument("--part2-voice", default="member_k_pvcmix_ta")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    os.environ["RESEARCH_RUN_CODE"] = str(Path(os.environ["RESEARCH_MANIFEST"]).parent / "code")
    a.out.mkdir(parents=True, exist_ok=True)
    data = Path(manifest["remote_workspace"]) / "runs" / a.data_run / "out"
    global FACTS
    FACTS = a.facts
    reqs = None
    for st in a.stages.split(","):
        t0 = time.time()
        if st == "meter":
            stage_meter(a.out, manifest, data)
        elif st == "probe":
            stage_probe(a.out, manifest)
        elif st in ("agent_tts", "agent_measure"):
            f = a.out / "agent_requests.jsonl"
            areqs = read_jsonl(f) if f.exists() else agent_requests(a.out, manifest, a.rewrite_run)
            if st == "agent_tts":
                stage_tts(a.out, manifest, areqs, {})
            else:
                stage_measure(a.out, manifest, areqs, ledger="agent_measure.jsonl", probe_run=a.probe_run)
        elif st in ("tts", "measure"):
            if reqs is None:
                prompts_meta = json.loads((a.out / "prompts.json").read_text())
                pairs = r4a_pairs(data, a.pairs)
                (a.out / "pairs_r4a.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in pairs), encoding="utf-8")
                reqs = r4a_requests(pairs, sorted(prompts_meta) + [a.part2_voice])
                (a.out / "requests.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in reqs), encoding="utf-8")
            if st == "tts":
                stage_tts(a.out, manifest, reqs, prompts_meta)
            else:
                stage_measure(a.out, manifest, reqs)
        else:
            raise SystemExit(f"unknown stage {st}")
        log(stage=st, finished=True, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
