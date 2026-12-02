"""Delivery analyses of the FINAL Part 2 system (inference + analysis only; nothing in the system is trained).
Team request 2026-11-29: back the PS Part 2 optional items with numbers before the freeze.

Final system = P_G_beta075_g (train/pilots/systems_pilot.json): GOP-loss OmniVoice (runs/a_gop/checkpoint-30000),
adapter blend-back 0.75, separate guidance (w_text 3, w_voice 3, w_donor 0.5), trained Seed-VC donor from the current
bank (pset ours_new_nn). Reference "zs" = public OmniVoice zero-shot, enrollment-only prompt (no donor, no training).

Tasks (OUT = outputs/delivery, RES = results/delivery):
  expr  expressive prosody, Hindi only (train/pilots/expr_sentences.json, 60 sentences written for this test):
        30 statement/question pairs with the SAME words ('।' vs '?'), 30 particle/filler sentences; 8 enrollees
        (4 f, 4 m) x 90 texts, systems final and zs. Measures: terminal pitch rise (question minus statement, paired),
        particle/filler hit rate in the Whisper transcript, CER, WavLM-SV.
  pace  controllable pace: 120 v4b hi/ta items (5 per enrollee per language) x speed 0.8 / 1.0 / 1.25, final
        system (target length / speed). Measures: articulation rate ratio vs 1.0, CER, WavLM-SV.
  tone  controllable tone: same 120 items x calm / warm / urgent; the bank donor is replaced by a held-out Rasa clip
        of the mapped emotion (calm = neutral, warm = happy, urgent = fearful; team decision 2026-11-29) of the item's language
        and the enrollee's gender, converted into the enrollee with the trained Seed-VC (b_ws_cbt ema-8000).
        Measures: emotion2vec-plus-large (3-way neutral / happy / fearful), pitch, loudness, rate, CER, WavLM-SV.
  conv  conversational vs read: logistic-regression probe on mean-pooled WavLM features (wavlm-base-plus-sv encoder,
        mean over all hidden layers), trained on Rasa CONV vs BOOK / NEWS / WIKI (same actors, same studio; hi + ta,
        Rasa train split), tested on Rasa's test split; applied to existing outputs (v4b: zero-shot cascade, proposed,
        GOP-loss, GOP-loss + blend-back, final; dev24 donor-weight grid d0 / d05 / d1 on the trained and the untrained
        model). The probe is a measuring tool only.
Stages: build (CPU) | tone_jobs (CPU) | gen (GPU, TASK, SYSTEM, GEN_PART/GEN_PARTS) | score (GPU, TASK, SYSTEM,
        SCORE_PART/SCORE_PARTS) | prosody (CPU, TASK, SYSTEM) | emo (GPU, emo venv) | probe (GPU) | report (CPU)
All predicted measures; no listening test was run.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import MODELS, ROOT, cer, load16, safe, seed_for  # noqa: E402

OUT = ROOT / "outputs" / "delivery"
RES = ROOT / "results" / "delivery"
RASA_V4 = ROOT.parent / "part2_cascade" / "assets" / "v4" / "rasa"
FINAL = "P_G_beta075_g"
SPEEDS = [0.8, 1.0, 1.25]
TONES = {"calm": "neutral", "warm": "happy", "urgent": "fearful"}
TASKS = {"expr": ["final", "zs"], "pace": ["final"], "tone": ["final"]}


def v4b_items():
    return json.loads((ROOT / "outputs" / "v4b" / "items.json").read_text())


def items(task):
    return json.loads((OUT / f"items_{task}.json").read_text())


def wav_of(task, system, key):
    return OUT / "gen" / task / system / f"{safe(key)}.wav"


# ------------------------------------------------------------------ build
def stage_build(a):
    its = v4b_items()
    enr = {}
    for it in its:
        if it["tgt"] in ("hi", "ta"):
            enr.setdefault(it["speaker"], {"enroll": it["enroll"], "enroll_text": it["enroll_text"],
                                           "gender": it["gender"], "speaker": it["speaker"]})
    spk = sorted(enr)
    f = [s for s in spk if enr[s]["gender"].startswith("f")][:4]
    m = [s for s in spk if enr[s]["gender"].startswith("m")][:4]
    S = json.loads((ROOT / "train" / "pilots" / "expr_sentences.json").read_text())
    expr = []
    for s in f + m:
        e = enr[s]
        for i, t in enumerate(S["qpairs"]):
            for kind, txt in (("qs", t + "।"), ("qq", t + "?")):
                expr.append({**e, "key": f"{s}|expr|{kind}{i:02d}", "tgt": "hi", "kind": kind, "pair": i,
                             "text": txt, "tokens": []})
        for i, x in enumerate(S["fillers"]):
            expr.append({**e, "key": f"{s}|expr|fill{i:02d}", "tgt": "hi", "kind": "fill", "pair": i,
                         "text": x["text"], "tokens": x["tokens"]})
    base = []
    for s in spk:
        for lang in ("hi", "ta"):
            base += [it for it in its if it["speaker"] == s and it["tgt"] == lang][:5]
    pace = [{**it, "key": f"{it['key']}|pace{sp}", "base": it["key"], "speed": sp} for it in base for sp in SPEEDS]
    tone = [{**it, "key": f"{it['key']}|tone_{t}", "base": it["key"], "tone": t} for it in base for t in TONES]
    OUT.mkdir(parents=True, exist_ok=True)
    for n, x in (("expr", expr), ("pace", pace), ("tone", tone)):
        (OUT / f"items_{n}.json").write_text(json.dumps(x, ensure_ascii=False, indent=1))
    # tone donors: held-out Rasa clip (item language, enrollee gender, mapped emotion) -> Seed-VC into the enrollee
    jobs, plan = [], {}
    for it in base:
        g = "f" if it["gender"].startswith("f") else "m"
        for t, emo in TONES.items():
            k = f"{it['speaker']}_{it['tgt']}_{t}"
            if k in plan:
                continue
            src = RASA_V4 / f"rasa_{it['tgt']}_{g}_{emo}_00.wav"
            out = OUT / "tone_conv" / f"{k}.wav"
            jobs.append({"src": str(src), "ref": it["enroll"], "out": str(out)})
            plan[k] = {"src": str(src), "conv": str(out), "lang": it["tgt"]}
    plan_bank = json.loads((ROOT / "outputs" / "v4b" / "psets" / "ours_new_nn" / "plan.json").read_text())
    miss = sorted({f"{Path(it['enroll']).stem}_{it['tgt']}" for it in expr + base} - set(plan_bank))
    if miss:
        sys.exit(f"FAIL: no bank donor for {miss}")
    (OUT / "tone_conv").mkdir(parents=True, exist_ok=True)
    (OUT / "tone_vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    (OUT / "tone_plan.json").write_text(json.dumps(plan, indent=1))
    print(f"expr {len(expr)} items ({len(f)} f + {len(m)} m enrollees); pace {len(pace)}; tone {len(tone)}; "
          f"tone conversions {len(jobs)}; missing Rasa sources: {sum(not Path(j['src']).exists() for j in jobs)}")


# ------------------------------------------------------------------ gen
def stage_gen(a):
    import soundfile as sf
    import torch
    from train.eval.eval_cbt import anchor_for, cfg
    from train.pilots.guide import load_model_beta, quad_generate
    task, system = a.task, a.system
    its = items(task)
    part, parts = int(os.environ.get("GEN_PART", 0)), int(os.environ.get("GEN_PARTS", 1))
    its = its[part::parts]
    todo = [it for it in its if not wav_of(task, system, it["key"]).exists()]
    print(f"{task}/{system}: {len(todo)} of {len(its)} to generate (part {part}/{parts})", flush=True)
    if not todo:
        return
    s = cfg()["systems"][FINAL]
    inf = s["infer"]
    model = load_model_beta(s["ckpt"], float(s["lora_beta"])) if system == "final" else load_model_beta("", 0.0)
    model.eval()
    cache = {}

    def vcp(audio, text):
        if audio not in cache:
            cache[audio] = model.create_voice_clone_prompt(ref_audio=audio, ref_text=text)
        return cache[audio]
    tone_txt = {}
    if task == "tone":
        from scoring.models import Whisper
        plan = json.loads((OUT / "tone_plan.json").read_text())
        asr = Whisper()
        for k, p in plan.items():
            tone_txt[k] = asr(p["src"], p["lang"])
        del asr
        torch.cuda.empty_cache()
    for i, it in enumerate(todo):
        out = wav_of(task, system, it["key"])
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed_for(it.get("base", it["key"])))
        with torch.inference_mode():
            if system == "zs":
                wav = model.generate(text=it["text"], language=it["tgt"],
                                     voice_clone_prompt=vcp(it["enroll"], it["enroll_text"]),
                                     denoise=True, num_step=32)[0]
            else:
                if task == "tone":
                    k = f"{it['speaker']}_{it['tgt']}_{it['tone']}"
                    apath, atext = str(OUT / "tone_conv" / f"{k}.wav"), tone_txt[k]
                else:
                    apath, atext = anchor_for(FINAL, it)
                wav = quad_generate(model, it["text"], it["tgt"], vcp(it["enroll"], it["enroll_text"]),
                                    vcp(apath, atext), float(inf["w_text"]), float(inf["w_voice"]),
                                    float(inf["w_donor"]), float(inf.get("donor_frac", 1.0)),
                                    speed=float(it.get("speed", 1.0)))
        sf.write(out, np.asarray(wav, dtype=np.float32).squeeze(), 24000)
        if (i + 1) % 30 == 0:
            print(f"  {i + 1}/{len(todo)}", flush=True)


# ------------------------------------------------------------------ score (Whisper CER + WavLM-SV)
def stage_score(a):
    import torch
    from scoring.models import Speaker, Whisper
    task, system = a.task, a.system
    its = items(task)
    part, parts = int(os.environ.get("SCORE_PART", 0)), int(os.environ.get("SCORE_PARTS", 1))
    its = its[part::parts]
    asr = Whisper()
    rows = []
    for it in its:
        p = wav_of(task, system, it["key"])
        hyp = asr(p, it["tgt"])
        rows.append({"task": task, "system": system, "key": it["key"], "speaker": it["speaker"],
                     "gender": it["gender"], "tgt": it["tgt"], "text": it["text"], "hyp": hyp,
                     "cer": cer(it["text"], hyp), "path": str(p), "enroll": it["enroll"],
                     "kind": it.get("kind"), "pair": it.get("pair"), "tokens": json.dumps(it.get("tokens", []),
                                                                                         ensure_ascii=False),
                     "speed": it.get("speed"), "tone": it.get("tone"), "base": it.get("base")})
    del asr
    torch.cuda.empty_cache()
    spk = Speaker(ecapa=False)
    for r in rows:
        r["sim"] = spk.sim(r["path"], r["enroll"])[1]
    d = RES / "parts"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / f"score_{task}_{system}.part{part}of{parts}.csv", index=False)


# ------------------------------------------------------------------ prosody (CPU)
def prosody(path, text):
    import librosa
    y = load16(path)
    f0, vf, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    v = f0[vf & np.isfinite(f0)]
    r = {}
    if len(v) >= 10:
        st = 12 * np.log2(v / np.median(v))
        n = max(5, int(0.2 * len(st)))
        r.update(f0_mean=float(np.mean(v)), f0_std_st=float(np.std(st)),
                 f0_range_st=float(np.percentile(st, 95) - np.percentile(st, 5)),
                 rise_st=float(np.median(st[-n:]) - np.median(st[:-n])))
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    db = 20 * np.log10(rms + 1e-8)
    sp = db > db.max() - 35
    idx = np.where(sp)[0]
    if len(idx):
        seg = sp[idx[0]:idx[-1] + 1]
        pauses, run = 0, 0
        for x in seg:
            if not x:
                run += 1
            else:
                if run >= 15:
                    pauses += 1
                run = 0
        speech_s = seg.sum() * 0.01
        chars = sum(ch.isalnum() for ch in text)
        r.update(speech_s=float(speech_s), pause_rate=float(pauses / max(len(seg) * 0.01, 1e-3)),
                 artic_rate=float(chars / max(speech_s, 1e-3)), loud_db=float(db[sp].mean()))
    return r


def stage_prosody(a):
    """TASK + SYSTEM (a generated set), or TASK=conv: every clip in results/delivery/probe_clips.csv."""
    part, parts = int(os.environ.get("SCORE_PART", 0)), int(os.environ.get("SCORE_PARTS", 1))
    if a.task == "conv":
        df = pd.read_csv(RES / "probe_clips.csv")
        rows = df.iloc[part::parts].to_dict("records")
        name = "conv"
    else:
        rows = [{"key": it["key"], "path": str(wav_of(a.task, a.system, it["key"])), "text": it["text"]}
                for it in items(a.task)][part::parts]
        name = f"{a.task}_{a.system}"
    out = []
    for r in rows:
        out.append({"key": r["key"], "path": r["path"], **prosody(r["path"], str(r.get("text", "")))})
    d = RES / "parts"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(d / f"prosody_{name}.part{part}of{parts}.csv", index=False)


# ------------------------------------------------------------------ emotion2vec (emo venv)
def stage_emo(a):
    from funasr import AutoModel
    m = AutoModel(model=str(MODELS / "emotion2vec-plus-large"), disable_update=True)
    rows = []
    for it in items("tone"):
        p = str(wav_of("tone", "final", it["key"]))
        res = m.generate(p, granularity="utterance", extract_embedding=False)[0]
        sc = {lab.split("/")[-1]: float(s) for lab, s in zip(res["labels"], res["scores"])}
        three = {k: sc.get(k, 0.0) for k in ("neutral", "happy", "fearful")}
        tot = sum(three.values()) or 1.0
        rows.append({"key": it["key"], "tone": it["tone"], "tgt": it["tgt"], **{f"e_{k}": v for k, v in sc.items()},
                     **{f"p3_{k}": v / tot for k, v in three.items()},
                     "pred3": max(three, key=three.get), "target3": TONES[it["tone"]]})
    # the Rasa sources themselves (sanity: does emotion2vec recognise the donor emotions?)
    for k, p in json.loads((OUT / "tone_plan.json").read_text()).items():
        for kind, path in (("rasa_src", p["src"]), ("rasa_conv", p["conv"])):
            res = m.generate(path, granularity="utterance", extract_embedding=False)[0]
            sc = {lab.split("/")[-1]: float(s) for lab, s in zip(res["labels"], res["scores"])}
            three = {x: sc.get(x, 0.0) for x in ("neutral", "happy", "fearful")}
            rows.append({"key": f"{kind}|{k}", "tone": k.split("_")[-1], "tgt": p["lang"],
                         "pred3": max(three, key=three.get), "target3": TONES[k.split("_")[-1]]})
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "emo_tone.csv", index=False)
    print(pd.DataFrame(rows).groupby(["tone"]).apply(lambda g: (g.pred3 == g.target3).mean()))


# ------------------------------------------------------------------ conversational probe
def rasa_sample(split, n_per, seed=0):
    import glob
    import io
    import pyarrow.parquet as pq
    import soundfile as sf
    rng = np.random.default_rng(seed)
    out = []
    for lang, L in (("Hindi", "hi"), ("Tamil", "ta")):
        meta = []
        for f in sorted(glob.glob(str(ROOT.parents[1] / "data" / "rasa" / lang / f"{split}-*.parquet"))):
            t = pq.read_table(f, columns=["filename", "style", "duration"]).to_pandas()
            t["file"] = f
            meta.append(t)
        meta = pd.concat(meta)
        meta["duration"] = pd.to_numeric(meta["duration"], errors="coerce")     # stored as text in Rasa
        meta["style"] = meta["style"].astype(str).str.strip().str.upper()
        print(f"Rasa {lang} {split}: styles {meta['style'].value_counts().to_dict()}", flush=True)
        meta = meta[meta.duration.between(2.0, 12.0)]
        meta["cls"] = np.where(meta["style"] == "CONV", 1, np.where(meta["style"].isin(["BOOK", "NEWS", "WIKI"]), 0, -1))
        for c in (0, 1):
            pick = meta[meta.cls == c]
            pick = pick.iloc[rng.permutation(len(pick))[:n_per]]
            for f, g in pick.groupby("file"):
                tab = pq.read_table(f, columns=["filename", "audio"]).to_pandas().set_index("filename")
                for fn in g.filename:
                    au = tab.at[fn, "audio"]
                    wav, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(1)
                    out.append({"lang": L, "cls": c, "name": fn, "wav": wav, "sr": sr})
    return out


class Feat:
    def __init__(self):
        import torch
        from transformers import AutoFeatureExtractor, WavLMModel
        p = str(MODELS / "wavlm-base-plus-sv")
        self.fe = AutoFeatureExtractor.from_pretrained(p)
        self.m = WavLMModel.from_pretrained(p).to("cuda").eval()
        self.torch = torch

    def __call__(self, wav16):
        x = {k: v.to("cuda") for k, v in self.fe(wav16, sampling_rate=16000, return_tensors="pt").items()}
        with self.torch.inference_mode():
            hs = self.m(**x, output_hidden_states=True).hidden_states
        return self.torch.stack([h.mean(1) for h in hs]).mean(0).squeeze(0).float().cpu().numpy()


def probe_sets():
    """(set name, system label, wav paths with keys) of existing outputs to score with the probe (hi + ta only)."""
    sets = []
    v4 = [it for it in v4b_items() if it["tgt"] in ("hi", "ta")]
    for s in ("S0_zs", "S7_nn_nn", "S9_gop_nn", "P_G_beta075", FINAL):
        sets.append(("v4b", s, [(it["key"], ROOT / "outputs" / "v4b" / "gen" / s / f"{safe(it['key'])}.wav",
                                 it["text"], it["tgt"]) for it in v4]))
    dv = [it for it in json.loads((ROOT / "outputs" / "dev24" / "items.json").read_text()) if it["tgt"] in ("hi", "ta")]
    for s in ("P_t_g_v3_d0", "P_t_g_v3_d05", "P_t_g_v3_d1", "P_u_g_v3_d0", "P_u_g_v3_d05", "P_u_g_v3_d1"):
        sets.append(("dev24", s, [(it["key"], ROOT / "outputs" / "dev24" / "gen" / s / f"{safe(it['key'])}.wav",
                                   it["text"], it["tgt"]) for it in dv]))
    enr = {it["enroll"]: (it["enroll_text"], it["src"]) for it in v4b_items()}
    sets.append(("real", "enrollment", [(Path(p).stem, Path(p), t, l) for p, (t, l) in enr.items()]))
    return sets


def stage_probe(a):
    import librosa
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fx = Feat()

    def feats(rows):
        X = []
        for r in rows:
            w = r["wav"] if r["sr"] == 16000 else librosa.resample(r["wav"], orig_sr=r["sr"], target_sr=16000)
            X.append(fx(w[: 16000 * 12]))
        return np.stack(X)
    tr, te = rasa_sample("train", 600, 0), rasa_sample("test", 150, 1)
    Xtr, ytr = feats(tr), np.array([r["cls"] for r in tr])
    Xte, yte = feats(te), np.array([r["cls"] for r in te])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(Xtr, ytr)
    pte = clf.predict_proba(Xte)[:, 1]
    lang_te = np.array([r["lang"] for r in te])
    lines = [f"Rasa probe (CONV = 1 vs BOOK/NEWS/WIKI = 0): train n={len(ytr)} (hi+ta), test n={len(yte)}",
             f"test accuracy {((pte > 0.5) == yte).mean():.3f}, AUC {roc_auc_score(yte, pte):.3f}"]
    for L in ("hi", "ta"):
        mk = lang_te == L
        lines.append(f"  {L}: accuracy {((pte[mk] > 0.5) == yte[mk]).mean():.3f}, AUC {roc_auc_score(yte[mk], pte[mk]):.3f}")
    rows, clips = [], []
    for setname, sysname, lst in probe_sets():
        for key, p, text, lang in lst:
            if not Path(p).exists():
                continue
            pr = float(clf.predict_proba(fx(load16(p)[: 16000 * 12])[None])[0, 1])
            rows.append({"set": setname, "system": sysname, "key": key, "tgt": lang, "p_conv": pr, "path": str(p)})
            clips.append({"key": f"{setname}|{sysname}|{key}", "path": str(p), "text": text})
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "probe_scores.csv", index=False)
    pd.DataFrame(clips).to_csv(RES / "probe_clips.csv", index=False)
    pd.DataFrame({"lang": lang_te, "cls": yte, "p_conv": pte}).to_csv(RES / "probe_rasa_test.csv", index=False)
    (RES / "probe.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(pd.DataFrame(rows).groupby(["set", "system"]).p_conv.mean().round(3).to_string())


# ------------------------------------------------------------------ merge + report
def merged(prefix):
    fs = sorted((RES / "parts").glob(f"{prefix}.part*of*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None


def boot(d, measure):
    from train.eval.eval_cbt import ps_bootstrap
    d = d.dropna()
    if len(d) < 5:
        return float("nan"), float("nan"), float("nan"), len(d)
    return ps_bootstrap({str(k): float(v) for k, v in d.items()}, measure)


def fmt(m, lo, hi, n):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={n})"


def stage_report(a):
    md = ["# Delivery analyses of the final Part 2 system (inference + analysis only)", "",
          "Final system = GOP-loss OmniVoice + adapter blend-back 0.75 + separate guidance (enrollment 3, donor 0.5), "
          "trained Seed-VC, current bank. All numbers are predicted measures (Whisper-large-v3 CER, WavLM-SV, "
          "pYIN pitch, emotion2vec-plus-large, a WavLM probe); **no listening test was run**. CIs: PS Appendix A "
          "bootstrap (1000 replicates, 95%) over items, paired where stated.", ""]
    # ---- expressive prosody
    sc = {s: merged(f"score_expr_{s}") for s in ("final", "zs")}
    pr = {s: merged(f"prosody_expr_{s}") for s in ("final", "zs")}
    if all(x is not None for x in list(sc.values()) + list(pr.values())):
        md += ["## Expressive prosody (Hindi; 8 enrollees x 60 sentences written for this test)", ""]
        md += ["| system | terminal rise, statement (st) | terminal rise, question (st) | question - statement, paired "
               "| particle/filler hit rate | CER (all) | WavLM-SV |", "|---|---|---|---|---|---|---|"]
        diffs = {}
        for s in ("final", "zs"):
            d = sc[s].merge(pr[s][["key", "rise_st", "f0_range_st"]], on="key")
            d["spk"] = d.key.str.split("|").str[0]
            q = d[d.kind == "qq"].set_index(["spk", "pair"]).rise_st
            st = d[d.kind == "qs"].set_index(["spk", "pair"]).rise_st
            dd = (q - st).dropna()
            dd.index = [f"{x}|{y}" for x, y in dd.index]
            diffs[s] = dd
            fl = d[d.kind == "fill"]

            def norm_words(x):
                import unicodedata
                x = unicodedata.normalize("NFC", str(x)).replace("ँ", "ं")
                for ch in ",.।?!\"'()-–—:;":
                    x = x.replace(ch, " ")
                return x.split()

            def hit(r):     # every particle/filler occurs as whole word(s), contiguous, in the transcript
                h = norm_words(r.hyp)
                ok = True
                for t in json.loads(r.tokens):
                    tw = norm_words(t)
                    ok &= any(h[i:i + len(tw)] == tw for i in range(len(h) - len(tw) + 1))
                return float(ok)
            hr = fl.apply(hit, axis=1)
            m, lo, hi, n = boot(dd, f"expr_rise_{s}")
            hm, hlo, hhi, hn = boot(pd.Series(hr.values, index=fl.key.values), f"expr_hit_{s}")
            md.append(f"| {'final' if s == 'final' else 'OmniVoice zero-shot (enrollment only)'} | "
                      f"{st.mean():+.2f} | {q.mean():+.2f} | {fmt(m, lo, hi, n)} | {hm:.3f} [{hlo:.3f}, {hhi:.3f}] | "
                      f"{d.cer.mean():.3f} | {d.sim.mean():.3f} |")
        common = diffs["final"].index.intersection(diffs["zs"].index)
        m, lo, hi, n = boot(diffs["final"][common] - diffs["zs"][common], "expr_rise_final_minus_zs")
        md += ["", f"Question-minus-statement rise, final minus zero-shot (paired): {fmt(m, lo, hi, n)} semitones.",
               "Terminal rise = median pitch of the last 20% of voiced frames minus the median of the rest, in "
               "semitones. Hit = every particle/filler string of the sentence appears in the Whisper transcript.", ""]
    # ---- pace
    s, p = merged("score_pace_final"), merged("prosody_pace_final")
    if s is not None and p is not None:
        d = s.merge(p[["key", "artic_rate", "speech_s"]], on="key")
        ref = d[d.speed == 1.0].set_index("base")
        md += ["## Controllable pace (120 v4b hi/ta items, final system)", "",
               "| requested speed | articulation rate (chars/s) | ratio vs 1.0, paired | CER | WavLM-SV |",
               "|---|---|---|---|---|"]
        for sp in SPEEDS:
            x = d[d.speed == sp].set_index("base")
            ratio = (x.artic_rate / ref.artic_rate).dropna()
            m, lo, hi, n = boot(ratio, f"pace_{sp}")
            md.append(f"| {sp} | {x.artic_rate.mean():.2f} | {m:.3f} [{lo:.3f}, {hi:.3f}] (n={n}) | "
                      f"{x.cer.mean():.3f} | {x.sim.mean():.3f} |")
        for sp in (0.8, 1.25):
            x = d[d.speed == sp].set_index("base")
            for col in ("cer", "sim"):
                m, lo, hi, n = boot((x[col] - ref[col]).dropna(), f"pace_{sp}_{col}")
                md.append(f"- speed {sp} minus 1.0, {col}: {fmt(m, lo, hi, n)}")
        md.append("")
    # ---- tone
    s, p = merged("score_tone_final"), merged("prosody_tone_final")
    if s is not None and p is not None:
        d = s.merge(p[["key", "f0_mean", "f0_std_st", "loud_db", "artic_rate"]], on="key")
        emo = pd.read_csv(RES / "emo_tone.csv") if (RES / "emo_tone.csv").exists() else None
        if emo is not None:
            d = d.merge(emo[["key", "pred3"] + [c for c in emo if c.startswith("p3_")]], on="key", how="left")
        ref = d[d.tone == "calm"].set_index("base")
        md += ["## Controllable tone (120 v4b hi/ta items, final system; donor = held-out Rasa emotion clip "
               "converted into the enrollee)", "",
               "| tone (donor emotion) | emotion2vec 3-way accuracy | pitch mean (Hz) | pitch std (st) | loudness (dB) "
               "| articulation rate | CER | WavLM-SV |", "|---|---|---|---|---|---|---|---|"]
        for t, e in TONES.items():
            x = d[d.tone == t]
            acc = (x.pred3 == e).mean() if "pred3" in x else float("nan")
            md.append(f"| {t} ({e}) | {acc:.3f} | {x.f0_mean.mean():.1f} | {x.f0_std_st.mean():.2f} | "
                      f"{x.loud_db.mean():.1f} | {x.artic_rate.mean():.2f} | {x.cer.mean():.3f} | {x.sim.mean():.3f} |")
        for t in ("warm", "urgent"):
            x = d[d.tone == t].set_index("base")
            for col in ("f0_mean", "f0_std_st", "loud_db", "artic_rate", "cer", "sim") + (
                    (f"p3_{TONES[t]}",) if f"p3_{TONES[t]}" in d else ()):
                m, lo, hi, n = boot((x[col] - ref[col]).dropna(), f"tone_{t}_{col}")
                md.append(f"- {t} minus calm, {col}: {fmt(m, lo, hi, n)}")
        if emo is not None:
            src = emo[emo.key.str.startswith("rasa_src")]
            conv = emo[emo.key.str.startswith("rasa_conv")]
            md += ["", f"emotion2vec on the donors themselves (sanity): Rasa source clips 3-way accuracy "
                       f"{(src.pred3 == src.target3).mean():.3f} (n={len(src)}), after Seed-VC conversion "
                       f"{(conv.pred3 == conv.target3).mean():.3f} (n={len(conv)}). Chance = 0.333."]
        md.append("")
    # ---- conversational
    if (RES / "probe_scores.csv").exists():
        ps = pd.read_csv(RES / "probe_scores.csv")
        pc = merged("prosody_conv")
        md += ["## Conversational vs read (probe trained on Rasa conversational vs read styles, same actors)", "",
               (RES / "probe.txt").read_text(), "",
               "| set | system | P(conversational) | pitch range (st) | pause rate (/s) | articulation rate | n |",
               "|---|---|---|---|---|---|---|"]
        if pc is not None:
            pc = pc.assign(k2=pc.key)
            ps = ps.assign(k2=ps.set + "|" + ps.system + "|" + ps.key).merge(
                pc[["k2", "f0_range_st", "pause_rate", "artic_rate"]], on="k2", how="left")
        for (st_, sy), g in ps.groupby(["set", "system"], sort=False):
            md.append(f"| {st_} | {sy} | {g.p_conv.mean():.3f} | {g.get('f0_range_st', pd.Series(dtype=float)).mean():.2f} | "
                      f"{g.get('pause_rate', pd.Series(dtype=float)).mean():.3f} | "
                      f"{g.get('artic_rate', pd.Series(dtype=float)).mean():.2f} | {len(g)} |")
        md.append("")
        piv = ps.pivot_table(index=["set", "key"], columns="system", values="p_conv")
        for a_, b_, st_ in ((FINAL, "S0_zs", "v4b"), (FINAL, "P_G_beta075", "v4b"), ("S7_nn_nn", "S0_zs", "v4b"),
                            ("P_t_g_v3_d05", "P_t_g_v3_d0", "dev24"), ("P_t_g_v3_d1", "P_t_g_v3_d0", "dev24"),
                            ("P_u_g_v3_d05", "P_u_g_v3_d0", "dev24"), ("P_u_g_v3_d1", "P_u_g_v3_d0", "dev24")):
            if a_ in piv and b_ in piv:
                x = piv.loc[st_]
                dd = (x[a_] - x[b_]).dropna()
                m, lo, hi, n = boot(dd, f"conv_{a_}_{b_}")
                md.append(f"- {st_}: {a_} minus {b_}, P(conversational): {fmt(m, lo, hi, n)}")
        md.append("")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--task", default=os.environ.get("TASK", ""))
    ap.add_argument("--system", default=os.environ.get("DSYS", "final"))
    a = ap.parse_args()
    {"build": stage_build, "gen": stage_gen, "score": stage_score, "prosody": stage_prosody, "emo": stage_emo,
     "probe": stage_probe, "report": stage_report}[a.stage](a)
