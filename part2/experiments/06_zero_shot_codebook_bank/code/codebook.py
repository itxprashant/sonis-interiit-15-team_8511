"""The native-speaker codebook: a fixed bank of native voices per language, searched by speaker similarity to the
enrollment instead of the fixed / random donor of part2_cascade.

Stages (env from jobs/env.sh; outputs under cache/bank and results/eer):
  plan     CPU   bank speakers from part2_cascade's training pool (dev / eval speakers are not in it), native-region
                 filter, each speaker's <= 10 s native part, an EER trial set     -> bank.parquet, trials.parquet
  export   CPU   decode the clips (reuses part2_cascade's exported wavs), write each speaker's native part
                 (raw/) and the trial speakers' second, disjoint segment (alt/)   [--part k --parts N]
  embed    GPU   ECAPA, WavLM-SV and CAM++ embeddings of raw/, alt/ and the v4 enrollments  -> emb_<model>.npz
  eer      CPU   EER and top-1 identification per model x (raw | language-mean-centred) cosine x language;
                 the lowest mean EER is the ranking embedding                       -> results/eer/{eer.csv, choice.json}
  query    CPU   per v4 enrollment x target language: same-gender candidates ranked with the chosen embedding, the
                 same-person guard, nearest / top-5 / random picks                  -> picks_<guard>.json, report

Native filter (team choice 2026-11-02): hi = Hindi-belt states, ta = Tamil Nadu / Puducherry, from the dataset's
own state field (IndicVoices, IndicVoices-R, Vaani; Kathbath and Rasa have none and are left out); en = every Svarah
speaker and the IndicTTS-English artists (all Indian English).
Native part (inherited from experiments/voicebank.py): clips of 3-10 s, highest SNR first, added while the total stays
<= 10 s (MIX_NATIVE_MAX), speaker kept if >= 6 s. Bank capped at 5000 speakers per language (seeded).
"""
import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from paths import BANK, DATA, P2C_TRAIN, P2C_WAV, RES, SEED_VC_DIR, V4_ITEMS, WAV, MODELS  # noqa: E402
from common import MIX_NATIVE_MAX, SR, load16, peak, safe, sha, write_concat  # noqa: E402

LANGS = ["hi", "ta", "en"]
NATIVE = {"hi": {"uttarpradesh", "madhyapradesh", "bihar", "rajasthan", "del" "hi", "nctofdel" "hi", "haryana",
                 "uttarakhand", "jharkhand", "chhattisgarh", "himachalpradesh", "chandigarh"},
          "ta": {"tamilnadu", "puducherry", "pondicherry"}}
REGION_SETS = {"indicvoices": "speaker_id", "indicvoices_r": "speaker_id", "vaani": "speakerID"}
EN_SETS = {"svarah", "indictts_english"}
CLIP_MIN, CLIP_MAX = 3.0, 10.0
MIN_NATIVE_SEC = 6.0
MIN_ALT_SEC = 4.0
BANK_MAX = 5000
TRIAL_SPK = 300          # EER trial speakers per language
NONTARGET_PER = 20       # different-speaker trials per trial speaker (same language and gender)
EMB_MODELS = ["ecapa", "wavlm", "campplus"]
TOPK = 5
# per-language guards (team choice 2026-11-03): the EER threshold removed the 5-107 nearest DIFFERENT speakers per
# hi/ta query (nearest kept 0.30-0.32 vs 0.40-0.59 unguarded), while same-person matches appeared only en -> en
# (adjacent Svarah session ids at 0.62-0.82); so hi/ta use the FAR 0.1 % threshold and en the EER threshold
GUARD_BY_LANG = {"mixed": {"hi": "far0.1", "ta": "far0.1", "en": "eer"}}


def norm_region(s):
    return "".join(c for c in str(s or "").lower() if c.isalpha())


def hkey(s):
    return int(sha(s)[:12], 16)


def clip_path(cid):
    p = P2C_WAV / f"{safe(cid)}.wav"
    return p if p.exists() else WAV / f"{safe(cid)}.wav"


def speaker_regions(df):
    """(dataset, speaker) -> normalised state, the most frequent value in the dataset's own metadata."""
    import pyarrow.parquet as pq
    out = {}
    for ds, col in REGION_SETS.items():
        files = sorted(df[df.dataset == ds].parquet.unique())
        parts = []
        for f in files:
            t = pq.read_table(DATA / f, columns=[col, "state"]).to_pandas()
            parts.append(t.rename(columns={col: "speaker"}))
        if not parts:
            continue
        m = pd.concat(parts)
        m["speaker"] = m.speaker.astype(str)
        m["state"] = m.state.map(norm_region)
        mode = m.groupby("speaker").state.agg(lambda x: x.value_counts().index[0])
        out.update({(ds, s): r for s, r in mode.items()})
        print(f"  regions {ds}: {len(files)} files, {len(mode)} speakers; top states "
              f"{mode.value_counts().head(8).to_dict()}", flush=True)
    return out


def greedy(clips, max_sec):
    out, tot = [], 0.0
    for r in clips:
        if tot + r.duration <= max_sec:
            out.append(r)
            tot += r.duration
    return out, tot


def stage_plan(a):
    omni = pd.read_parquet(P2C_TRAIN / "manifests" / "omni.parquet")
    dev = set(pd.read_parquet(P2C_TRAIN / "manifests" / "dev.parquet").speaker)
    omni = omni[~omni.speaker.isin(dev) & omni.duration.between(CLIP_MIN, CLIP_MAX)].copy()
    omni["g"] = omni.gender.fillna("").str.lower().map({"female": "f", "male": "m", "f": "f", "m": "m"})
    omni = omni[omni.g.notna()]
    print(f"pool: {len(omni)} clips of 3-10 s, {omni.speaker.nunique()} speakers (dev speakers removed)", flush=True)
    regions = speaker_regions(omni[omni.lang.isin(["hi", "ta"])])
    omni["region"] = [regions.get((d, s), "") for d, s in zip(omni.dataset, omni.speaker)]
    keep = ((omni.lang == "en") & omni.dataset.isin(EN_SETS)) | \
           (omni.lang.isin(["hi", "ta"]) & omni.dataset.isin(REGION_SETS) &
            np.array([r in NATIVE.get(lg, ()) for lg, r in zip(omni.lang, omni.region)]))
    dropped = omni[~keep].groupby(["lang", "dataset"]).speaker.nunique()
    print(f"native filter drops (speakers): {dropped.to_dict()}", flush=True)
    omni = omni[keep]
    omni["snr_k"] = omni.snr.fillna(-1e9)
    omni["h"] = omni.clip_id.map(hkey)

    bank, trials, lines = [], [], []
    for (lang, spk), g in omni.groupby(["lang", "speaker"]):
        clips = list(g.sort_values(["snr_k", "h"], ascending=[False, True]).itertuples())
        chosen, sec = greedy(clips, MIX_NATIVE_MAX)
        if sec < MIN_NATIVE_SEC:
            continue
        used = {c.clip_id for c in chosen}
        rest, alt_sec = greedy([c for c in clips if c.clip_id not in used], MIX_NATIVE_MAX)
        bank.append({"speaker": spk, "lang": lang, "gender": chosen[0].g, "dataset": chosen[0].dataset,
                     "region": chosen[0].region, "clips": [c.clip_id for c in chosen],
                     "texts": [c.text.strip() for c in chosen], "durs": [c.duration for c in chosen],
                     "sec": round(sec, 2), "raw": str(BANK / "raw" / f"{safe(spk)}.wav"),
                     "alt_clips": [c.clip_id for c in rest] if alt_sec >= MIN_ALT_SEC else [],
                     "alt_sec": round(alt_sec, 2)})
    bank = pd.DataFrame(bank)
    out = []
    for lang, g in bank.groupby("lang"):
        g = g.iloc[np.argsort([hkey(f"42|bank|{s}") for s in g.speaker])].head(BANK_MAX)
        out.append(g)
        lines.append(f"bank {lang}: {len(g)} speakers ({g.gender.value_counts().to_dict()}), "
                     f"datasets {g.dataset.value_counts().to_dict()}, native part mean {g.sec.mean():.1f} s")
    bank = pd.concat(out, ignore_index=True)
    # EER trial speakers: a second segment of <= 10 s from clips not in the native part
    for lang, g in bank[bank.alt_clips.map(len) > 0].groupby("lang"):
        g = g.iloc[np.argsort([hkey(f"42|trial|{s}") for s in g.speaker])].head(TRIAL_SPK)
        trials += [{"speaker": s, "lang": lang, "alt": str(BANK / "alt" / f"{safe(s)}.wav")} for s in g.speaker]
        lines.append(f"trials {lang}: {len(g)} speakers ({g.gender.value_counts().to_dict()})")
    trials = pd.DataFrame(trials)
    need = set(c for cs in bank.clips for c in cs) | \
        set(c for cs in bank[bank.speaker.isin(trials.speaker)].alt_clips for c in cs)
    exp = omni[omni.clip_id.isin(need)][["clip_id", "parquet", "rg", "idx", "audio_col", "speaker"]]
    BANK.mkdir(parents=True, exist_ok=True)
    bank.to_parquet(BANK / "bank.parquet", index=False)
    trials.to_parquet(BANK / "trials.parquet", index=False)
    exp.to_parquet(BANK / "export.parquet", index=False)
    have = sum(1 for c in exp.clip_id if (P2C_WAV / f"{safe(c)}.wav").exists())
    lines.append(f"{len(exp)} clips needed, {have} already exported by part2_cascade")
    (BANK / "plan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def decode(blob):
    import librosa
    import soundfile as sf
    try:
        wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        wav = wav.mean(1)
    except Exception:
        wav, sr = librosa.load(io.BytesIO(blob), sr=None, mono=True)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return peak(wav)


def stage_export(a):
    import pyarrow.parquet as pq
    import soundfile as sf
    bank = pd.read_parquet(BANK / "bank.parquet")
    trials = set(pd.read_parquet(BANK / "trials.parquet").speaker)
    mine = bank[[hkey(s) % a.parts == a.part for s in bank.speaker]]
    exp = pd.read_parquet(BANK / "export.parquet")
    exp = exp[exp.speaker.isin(set(mine.speaker))]
    exp = exp[[not clip_path(c).exists() for c in exp.clip_id]]
    WAV.mkdir(parents=True, exist_ok=True)
    n = bad = 0
    for k, ((parquet, rg, col), g) in enumerate(exp.groupby(["parquet", "rg", "audio_col"])):
        audio = pq.ParquetFile(DATA / parquet).read_row_group(int(rg), columns=[col]).column(col)
        for r in g.itertuples():
            try:
                sf.write(WAV / f"{safe(r.clip_id)}.wav", decode(audio[int(r.idx)].as_py()["bytes"]), SR,
                         subtype="PCM_16")
                n += 1
            except Exception as e:
                bad += 1
                print(f"export failed {r.clip_id}: {e}", flush=True)
        if (k + 1) % 200 == 0:
            print(f"  {k + 1} row groups, {n} clips", flush=True)
    print(f"part {a.part}/{a.parts}: decoded {n} clips, {bad} failed", flush=True)
    for d in ("raw", "alt"):
        (BANK / d).mkdir(parents=True, exist_ok=True)
    m = 0
    for r in mine.itertuples():
        sets = [(r.raw, r.clips)] + ([(str(BANK / "alt" / f"{safe(r.speaker)}.wav"), r.alt_clips)]
                                     if r.speaker in trials else [])
        for out, cids in sets:
            paths = [clip_path(c) for c in cids]
            if Path(out).exists() or not all(p.exists() for p in paths):
                continue
            write_concat(paths, out)
            m += 1
    print(f"part {a.part}/{a.parts}: wrote {m} native parts / trial segments", flush=True)


class Embedder:
    """ECAPA (speechbrain voxceleb), WavLM-base-plus-sv x-vector and CAM++ (Seed-VC's style encoder, fbank-80 with
    per-utterance mean removal, as pipeline/seedvc.py feeds it); each unit-normalised, all from one 16 kHz load."""

    def __init__(self):
        import torch
        from scoring.models import Speaker
        self.spk = Speaker()
        if str(SEED_VC_DIR) not in sys.path:
            sys.path.append(str(SEED_VC_DIR))
        from modules.campplus.DTDNN import CAMPPlus
        self.cam = CAMPPlus(feat_dim=80, embedding_size=192)
        self.cam.load_state_dict(torch.load(MODELS / "campplus" / "campplus_cn_common.bin", map_location="cpu"))
        self.cam = self.cam.eval().to("cuda")

    def __call__(self, path):
        import torch
        import torch.nn.functional as F
        import torchaudio
        wav = load16(path)
        if len(wav) < 16000:
            wav = np.pad(wav, (0, 16000 - len(wav)))
        x = torch.tensor(wav)[None].to("cuda")
        with torch.inference_mode():
            e = F.normalize(self.spk.ecapa.encode_batch(x).squeeze(), dim=-1)
            z = {k: v.to("cuda") for k, v in self.spk.feat(wav, sampling_rate=16000, return_tensors="pt").items()}
            w = F.normalize(self.spk.sv(**z).embeddings, dim=-1).squeeze(0)
            fb = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, dither=0, sample_frequency=16000)
            c = F.normalize(self.cam((fb - fb.mean(0, keepdim=True))[None]).squeeze(0), dim=-1)
        return {"ecapa": e.cpu().numpy(), "wavlm": w.cpu().numpy(), "campplus": c.cpu().numpy()}


def enrollments():
    items = json.loads(V4_ITEMS.read_text())
    seen = {}
    for it in items:
        seen.setdefault(it["enroll"], {"enroll": it["enroll"], "stem": Path(it["enroll"]).stem, "lang": it["src"],
                                       "gender": it["gender"][0], "enroll_text": it["enroll_text"]})
    return list(seen.values())


def stage_embed(a):
    bank = pd.read_parquet(BANK / "bank.parquet")
    trials = pd.read_parquet(BANK / "trials.parquet")
    enr = enrollments()
    miss = [p for p in list(bank.raw) + list(trials.alt) if not Path(p).exists()]
    print(f"missing native parts / trial segments: {len(miss)} (left out)", flush=True)
    emb = Embedder()
    out = {m: {} for m in EMB_MODELS}
    groups = {"raw": list(bank.raw), "alt": list(trials.alt), "enroll": [e["enroll"] for e in enr]}
    for name, paths in groups.items():
        vecs = []
        for i, p in enumerate(paths):
            vecs.append(emb(p) if Path(p).exists() else None)
            if (i + 1) % 1000 == 0:
                print(f"  {name}: {i + 1}/{len(paths)}", flush=True)
        for m in EMB_MODELS:
            dim = next(len(v[m]) for v in vecs if v is not None)
            out[m][name] = np.stack([v[m] if v is not None else np.full(dim, np.nan) for v in vecs]).astype(np.float32)
    for m in EMB_MODELS:
        np.savez(BANK / f"emb_{m}.npz", **out[m])
    print("embeddings:", {m: {k: v.shape for k, v in out[m].items()} for m in EMB_MODELS})


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def lang_means(model):
    """Per-language mean of the bank's (unit) vectors: what centring subtracts."""
    bank = pd.read_parquet(BANK / "bank.parquet")
    raw = np.load(BANK / f"emb_{model}.npz")["raw"]
    ok = ~np.isnan(raw).any(1)
    return {lg: raw[ok & (bank.lang == lg).values].mean(0) for lg in LANGS}


def load_emb(model, center):
    """Bank / trial / enrollment vectors; centred = minus the bank mean of the vector's own language, renormalised."""
    bank = pd.read_parquet(BANK / "bank.parquet")
    trials = pd.read_parquet(BANK / "trials.parquet")
    z = np.load(BANK / f"emb_{model}.npz")
    raw, alt, enr = z["raw"].copy(), z["alt"].copy(), z["enroll"].copy()
    ok = ~np.isnan(raw).any(1)
    mu = lang_means(model)
    if center:
        raw = unit(raw - np.stack([mu[lg] for lg in bank.lang]))
        alt = unit(alt - np.stack([mu[lg] for lg in trials.lang]))
        enr = unit(enr - np.stack([mu[e["lang"]] for e in enrollments()]))
    return bank, trials, raw, alt, enr, ok


def eer(tgt, non):
    s = np.concatenate([tgt, non])
    y = np.r_[np.ones(len(tgt)), np.zeros(len(non))]
    o = np.argsort(-s)
    s, y = s[o], y[o]
    frr = 1 - np.cumsum(y) / len(tgt)
    far = np.cumsum(1 - y) / len(non)
    i = int(np.argmin(np.abs(frr - far)))
    return (frr[i] + far[i]) / 2, float(s[i])


def stage_eer(a):
    rng = np.random.default_rng(42)
    rows, thr = [], {}
    for model in EMB_MODELS:
        for center in (False, True):
            bank, trials, raw, alt, _, ok = load_emb(model, center)
            pos = {s: i for i, s in enumerate(bank.speaker)}
            for lang in LANGS:
                t = trials[(trials.lang == lang)].reset_index()
                t = t[[ok[pos[s]] and not np.isnan(alt[i]).any() for i, s in zip(t["index"], t.speaker)]]
                tgt, non, hit = [], [], 0
                for i, s in zip(t["index"], t.speaker):
                    b = pos[s]
                    g = bank.gender.iloc[b]
                    cand = np.where(ok & (bank.lang == lang).values & (bank.gender == g).values)[0]
                    sc = raw[cand] @ alt[i]
                    hit += int(cand[np.argmax(sc)] == b)
                    tgt.append(float(raw[b] @ alt[i]))
                    others = cand[cand != b]
                    non += list(raw[rng.choice(others, min(NONTARGET_PER, len(others)), replace=False)] @ alt[i])
                e, th = eer(np.array(tgt), np.array(non))
                far001 = float(np.quantile(non, 0.999))
                rows.append({"model": model, "center": center, "lang": lang, "n_target": len(tgt),
                             "n_nontarget": len(non), "eer": e, "thr_eer": th, "thr_far0.1": far001,
                             "top1_id": hit / max(1, len(tgt)),
                             "bank_same_gender_mean": float(np.mean([((bank.lang == lang) & (bank.gender == g)).sum()
                                                                     for g in "fm"]))})
                thr[(model, center, lang)] = {"eer": th, "far0.1": far001}
    df = pd.DataFrame(rows)
    (RES / "eer").mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "eer" / "eer.csv", index=False)
    mean = df.groupby(["model", "center"]).agg(eer=("eer", "mean"), top1_id=("top1_id", "mean")).reset_index()
    best = mean.sort_values("eer").iloc[0]
    choice = {"model": best.model, "center": bool(best.center), "mean_eer": float(best.eer),
              "thr": {lg: thr[(best.model, bool(best.center), lg)] for lg in LANGS}}
    (RES / "eer" / "choice.json").write_text(json.dumps(choice, indent=1))
    print(df.round(4).to_string(index=False))
    print("\nmean over hi / ta / en:\n" + mean.round(4).to_string(index=False))
    print("\nchosen:", json.dumps(choice))


def stage_query(a):
    choice = json.loads((RES / "eer" / "choice.json").read_text())
    bank, _, raw, _, enr, ok = load_emb(choice["model"], choice["center"])
    lines = [f"ranking embedding {choice['model']}, centred {choice['center']}, guard {a.guard}"]
    picks, top1, dropped = {}, [], []
    for e, v in zip(enrollments(), enr):
        for tgt in LANGS:
            cand = np.where(ok & (bank.lang == tgt).values & (bank.gender == e["gender"]).values)[0]
            sc = raw[cand] @ v
            o = np.argsort(-sc)
            cand, sc = cand[o], sc[o]
            g = np.inf if a.guard == "none" else choice["thr"][tgt][GUARD_BY_LANG.get(a.guard, {}).get(tgt, a.guard)]
            keep = sc < g
            dropped.append(int((~keep).sum()))
            ranked = [{"rank": int(r + 1), "speaker": bank.speaker.iloc[c], "score": float(s),
                       "dataset": bank.dataset.iloc[c], "region": bank.region.iloc[c]}
                      for r, (c, s) in enumerate(zip(cand, sc)) if keep[r]]
            if not ranked:
                raise SystemExit(f"{e['stem']} -> {tgt}: the guard removed every candidate")
            rand = ranked[hkey(f"42|cb_rand|{e['stem']}|{tgt}") % len(ranked)]
            picks[f"{e['stem']}_{tgt}"] = {**e, "tgt": tgt, "n_cand": len(cand), "n_guarded": int((~keep).sum()),
                                           "nn": ranked[0], "top": ranked[:TOPK], "rand": rand}
            top1.append(ranked[0]["score"])
            lines.append(f"{e['stem']} -> {tgt}: {len(cand)} candidates, {int((~keep).sum())} above guard; "
                         f"nn {ranked[0]['speaker']} ({ranked[0]['dataset']}, {ranked[0]['region'] or '-'}) "
                         f"{ranked[0]['score']:.3f}; 5th {ranked[min(4, len(ranked) - 1)]['score']:.3f}; "
                         f"rand rank {rand['rank']} {rand['score']:.3f}; median {np.median(sc):.3f}")
    lines.append(f"top-1 score mean {np.mean(top1):.3f}; candidates removed by the guard per query: "
                 f"mean {np.mean(dropped):.1f}, max {max(dropped)}")
    (BANK / f"picks_{a.guard}.json").write_text(json.dumps(picks, ensure_ascii=False, indent=1))
    (RES / "eer" / f"query_{a.guard}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "export", "embed", "eer", "query"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--guard", choices=["eer", "far0.1", "none", "mixed"], default="eer")
    a = ap.parse_args()
    {"plan": stage_plan, "export": stage_export, "embed": stage_embed, "eer": stage_eer, "query": stage_query}[a.stage](a)
