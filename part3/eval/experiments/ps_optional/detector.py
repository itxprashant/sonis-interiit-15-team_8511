"""D1 (README): a splice detector trained where the edit places are known, asked about the infill's edits. CPU, local.

    python -m eval.experiments.ps_optional.detector            # after the raw decodes of the runs below are pulled

Features: log-mel of 16 kHz audio (40 bands, 25 ms windows, 10 ms hop), each band minus the clip's mean; a window = the
21 frames centred on a frame (210 ms) plus the frame-to-frame change inside it. Trained on W1c's units (W6b's splices:
windows within 20 ms of a cut are positive; untouched `regen` clips and splice frames >= 100 ms from a cut are
negative), tested on W1d's units (other names): W6's splices, W1d's `learned_slot` edits, `regen`, `src`.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.experiments.ps_optional.score import RUNS, read_jsonl

SR = 16000
HOP, WIN, NB = 160, 400, 40
HALF = 10                       # 21-frame windows
EDGE = 20                       # frames (200 ms) ignored at each end for the clip score
VOICES = ("member_k", "bn", "gu")


def mel_filters(sr=SR, n_fft=WIN, nb=NB, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    m = lambda f: 2595 * np.log10(1 + f / 700)
    im = lambda x: 700 * (10 ** (x / 2595) - 1)
    pts = im(np.linspace(m(fmin), m(fmax), nb + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((nb, n_fft // 2 + 1))
    for i in range(nb):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        for k in range(a, b):
            fb[i, k] = (k - a) / max(1, b - a)
        for k in range(b, c):
            fb[i, k] = (c - k) / max(1, c - b)
    return fb


FB = mel_filters()


def logmel(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    y = np.pad(y, WIN // 2)
    fr = np.lib.stride_tricks.sliding_window_view(y, WIN)[::HOP] * np.hanning(WIN)
    spec = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    m = np.log(spec @ FB.T + 1e-8)
    return (m - m.mean(axis=0)).astype(np.float32)


def window(m, t):
    w = m[t - HALF:t + HALF + 1]
    d = np.linalg.norm(np.diff(w, axis=0), axis=1)
    return np.concatenate([w.reshape(-1), d])


def frames_ok(m):
    return range(max(HALF, EDGE), m.shape[0] - max(HALF, EDGE))


def load_units(src_run, paste_run, items_file):
    """(units: (item, voice) -> {arm: raw path}, cuts: paste path -> [cut seconds], broken: set of (item, voice))."""
    from eval.experiments.ps_optional.score import w1_units
    units, cuts = defaultdict(dict), {}
    for v in VOICES:
        for run in (f"{src_run}_{v}", f"{paste_run}_{v}"):
            out = RUNS / run / "out"
            req = {r["id"]: r for r in read_jsonl(out / "requests.jsonl")}
            eds = {r["id"]: r for r in read_jsonl(out / "edit.jsonl")}
            for i, r in req.items():
                p = out / "raw" / f"{i}.flac"
                if p.exists() and (run.startswith(src_run) and r["arm"] in ("regen", "src", "learned_slot") or run.startswith(paste_run) and i in eds):
                    units[(r["item"], r["voice"])][r["arm"]] = p
                    if i in eds and "cut1_s" in eds[i]:
                        cuts[p] = [eds[i]["cut1_s"], eds[i]["cut2_s"]]
    items, mu, _, _ = w1_units([f"{src_run}_{v}" for v in VOICES], items_file)
    broken = set()
    for k, m in mu.items():
        ref, g0 = (m.get("regen") or {}).get("gop_gold"), (m.get("src") or {}).get("gop_gold")
        if ref is not None and g0 is not None and g0 < ref - 0.25:
            broken.add(k)
    return units, cuts, broken, items


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos) + list(neg)))


def boot_auc(pos, neg, n=2000, seed=4):
    """pos / neg: {item: [scores]}; items resampled (an item's clips together)."""
    rng = np.random.default_rng(seed)
    keys = sorted(set(pos) | set(neg))
    vals = []
    for _ in range(n):
        ks = rng.choice(keys, size=len(keys))
        p = [s for k in ks for s in pos.get(k, [])]
        q = [s for k in ks for s in neg.get(k, [])]
        if p and q:
            vals.append(auc(p, q))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(4)
    tr_units, tr_cuts, _, _ = load_units("w1c", "w6b", "fixword_w1c.jsonl")
    X, y = [], []
    for (_item, _voice), m in sorted(tr_units.items()):
        for arm, p in m.items():
            if arm == "regen":
                mm = logmel(p)
                ok = list(frames_ok(mm))
                for t in rng.choice(ok, size=min(10, len(ok)), replace=False):
                    X.append(window(mm, t)); y.append(0)
            elif arm in ("paste", "paste_wide") and p in tr_cuts:
                mm = logmel(p)
                ok = set(frames_ok(mm))
                cf = [int(round(c * 100)) for c in tr_cuts[p]]  # noqa: RUF046 - value may be a numpy scalar
                for c in cf:
                    for t in range(c - 2, c + 3):
                        if t in ok:
                            X.append(window(mm, t)); y.append(1)
                far = [t for t in ok if all(abs(t - c) >= 10 for c in cf)]
                for t in rng.choice(far, size=min(10, len(far)), replace=False):
                    X.append(window(mm, t)); y.append(0)
    X, y = np.array(X), np.array(y)
    print(json.dumps({"train_windows": len(y), "positives": int(y.sum())}))
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=4).fit(X, y)

    te_units, te_cuts, _broken, items = load_units("w1d", "w6", "fixword_w1d.jsonl")
    te_src_region = {}                                       # an infill edit's clip -> its cut places in the source
    for v in VOICES:
        out = RUNS / f"w1d_{v}" / "out"
        tts = {r["id"]: r for r in read_jsonl(out / "tts.jsonl")}
        for e in read_jsonl(out / "edit.jsonl"):
            if e["arm"] == "learned_slot" and e["source"] in tts:
                hop, rate = tts[e["source"]]["hop"], tts[e["source"]]["rate"]
                te_src_region[out / "raw" / f"{e['id']}.flac"] = (e["bounds"]["a"] * hop / rate, e["bounds"]["b_src"] * hop / rate)
    scores = defaultdict(lambda: defaultdict(list))          # (pair, arm) -> item -> [clip score]
    where = defaultdict(list)
    for (item, _voice), m in sorted(te_units.items()):
        pair = items[item]["pair"]
        for arm, p in m.items():
            mm = logmel(p)
            ts = list(frames_ok(mm))
            if not ts:
                continue
            pr = clf.predict_proba(np.array([window(mm, t) for t in ts]))[:, 1]
            k = int(np.argmax(pr))
            scores[(pair, arm)][item].append(float(pr[k]))
            if arm in ("learned_slot", "paste", "paste_wide") and p in te_cuts:
                c1, c2 = te_cuts[p]
                where[(pair, arm)].append(float(c1 - 0.05 <= ts[k] / 100 <= c2 + 0.05))
            if arm == "src" and m.get("learned_slot") in te_src_region:
                # the baseline: the untouched source's top window, over the region the infill edits in it
                c1, c2 = te_src_region[m["learned_slot"]]
                where[(pair, "src@edit_region")].append(float(c1 - 0.05 <= ts[k] / 100 <= c2 + 0.05))
    report = {}
    for pair in ("hi-en", "ta-en"):
        r = {}
        flat = lambda arm: [s for v in scores[(pair, arm)].values() for s in v]  # noqa: B023 - closure left as written (frozen study)
        for arm, base in (("paste", "regen"), ("paste_wide", "regen"), ("learned_slot", "regen"), ("learned_slot", "src"), ("src", "regen")):
            a_ = auc(flat(arm), flat(base))
            lo, hi = boot_auc(scores[(pair, arm)], scores[(pair, base)])
            r[f"{arm}_vs_{base}"] = {"auc": round(a_, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": (len(flat(arm)), len(flat(base)))}
        spl = {k: scores[(pair, "paste")].get(k, []) + scores[(pair, "paste_wide")].get(k, []) for k in set(scores[(pair, "paste")]) | set(scores[(pair, "paste_wide")])}
        a_ = auc([s for v in spl.values() for s in v], flat("regen"))
        lo, hi = boot_auc(spl, scores[(pair, "regen")])
        r["splices_vs_regen"] = {"auc": round(a_, 3), "lo": round(lo, 3), "hi": round(hi, 3)}      # (i), the rule's sensitivity test
        sens = a_ >= 0.80
        q = r["learned_slot_vs_regen"]
        r["verdict"] = ("inconclusive (the detector does not find splices)" if not sens else
                        "the infill's edits escape a trained splice detector" if q["auc"] <= 0.60 else
                        "found" if q["lo"] > 0.60 else "partly found")
        r["top_window_in_edit"] = {arm: round(float(np.mean(v)), 3) for (pp, arm), v in where.items() if pp == pair}
        report[pair] = r
        print(pair, json.dumps(r))
    (RUNS.parent / "d1_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- D2
def logmel_e(path):
    """D2: log-mel (clip-mean removed) and the frame level (dB, not normalised)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    y = np.pad(y, WIN // 2)
    raw = np.lib.stride_tricks.sliding_window_view(y, WIN)[::HOP]
    spec = np.abs(np.fft.rfft(raw * np.hanning(WIN), axis=1)) ** 2
    m = np.log(spec @ FB.T + 1e-8)
    e = 10 * np.log10(np.mean(raw ** 2, axis=1) + 1e-10)
    return (m - m.mean(axis=0)).astype(np.float32), e.astype(np.float32)


def window2(m, e, t):
    """D1's window + the level and log-mel steps across t, t - 5 and t + 5 (10 frames before against 10 after)."""
    extra = []
    for c in (t, t - 5, t + 5):
        extra.append(abs(float(e[c - 10:c].mean() - e[c:c + 10].mean())))
        extra.append(float(np.linalg.norm(m[c - 10:c].mean(axis=0) - m[c:c + 10].mean(axis=0))))
    return np.concatenate([window(m, t), np.array(extra, dtype=np.float32)])


def frames_ok2(m):
    return range(max(HALF, EDGE, 15), m.shape[0] - max(HALF, EDGE, 15))


def main_d2():
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(4)
    X, y = [], []
    for src_run, paste_run, items_file in (("w1c", "w6b", "fixword_w1c.jsonl"), ("w1d", "w6", "fixword_w1d.jsonl")):
        units, cuts, _, _ = load_units(src_run, paste_run, items_file)
        for (_item, _voice), m in sorted(units.items()):
            for arm, p in m.items():
                if arm == "regen":
                    mm, ee = logmel_e(p)
                    ok = list(frames_ok2(mm))
                    for t in rng.choice(ok, size=min(10, len(ok)), replace=False):
                        X.append(window2(mm, ee, t)); y.append(0)
                elif arm in ("paste", "paste_wide") and p in cuts:
                    mm, ee = logmel_e(p)
                    ok = set(frames_ok2(mm))
                    cf = [int(round(c * 100)) for c in cuts[p]]  # noqa: RUF046 - value may be a numpy scalar
                    for c in cf:
                        for t in range(c - 2, c + 3):
                            if t in ok:
                                X.append(window2(mm, ee, t)); y.append(1)
                    far = [t for t in ok if all(abs(t - c) >= 10 for c in cf)]
                    for t in rng.choice(far, size=min(10, len(far)), replace=False):
                        X.append(window2(mm, ee, t)); y.append(0)
    X, y = np.array(X), np.array(y)
    print(json.dumps({"d2_train_windows": len(y), "positives": int(y.sum())}))
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=4).fit(X, y)
    units, cuts, _, items = load_units("w7", "w7", "fixword_w7.jsonl")
    scores = defaultdict(lambda: defaultdict(list))
    for (item, _voice), m in sorted(units.items()):
        pair = items[item]["pair"]
        for arm, p in m.items():
            mm, ee = logmel_e(p)
            ts = list(frames_ok2(mm))
            if not ts:
                continue
            pr = clf.predict_proba(np.array([window2(mm, ee, t) for t in ts]))[:, 1]
            scores[(pair, arm)][item].append(float(pr.max()))
    report = {}
    for pair in ("hi-en", "ta-en"):
        flat = lambda arm: [s_ for v in scores[(pair, arm)].values() for s_ in v]  # noqa: B023 - closure left as written (frozen study)
        r = {}
        spl = {k: scores[(pair, "paste")].get(k, []) + scores[(pair, "paste_wide")].get(k, []) for k in set(scores[(pair, "paste")]) | set(scores[(pair, "paste_wide")])}
        a_ = auc([s_ for v in spl.values() for s_ in v], flat("regen"))
        lo, hi = boot_auc(spl, scores[(pair, "regen")])
        r["splices_vs_regen"] = {"auc": round(a_, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
        for arm, base in (("paste", "regen"), ("paste_wide", "regen"), ("learned_slot", "regen"), ("learned_slot", "src"), ("src", "regen")):
            b_ = auc(flat(arm), flat(base))
            lo2, hi2 = boot_auc(scores[(pair, arm)], scores[(pair, base)])
            r[f"{arm}_vs_{base}"] = {"auc": round(b_, 3), "lo": round(lo2, 3), "hi": round(hi2, 3), "n": (len(flat(arm)), len(flat(base)))}
        q = r["learned_slot_vs_regen"]
        r["verdict"] = ("inconclusive (the detector does not find splices)" if a_ < 0.80 else
                        "the infill's edits escape the detector" if q["auc"] <= 0.60 else "found" if q["lo"] > 0.60 else "partly found")
        report[pair] = r
        print(pair, json.dumps(r))
    (RUNS.parent / "d2_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- D3
def load16k(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y


def main_d3(out_dir):
    """D3 (README), in a GPU job: WavLM-large layer 6, frame = [mean of 5 frames before, mean of 5 after, |difference|]."""
    import os

    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoFeatureExtractor, WavLMModel

    import eval.experiments.ps_optional.score as SC
    global RUNS
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    RUNS = SC.RUNS = Path(manifest["remote_workspace"]) / "runs"       # the runs where they were made
    fx = AutoFeatureExtractor.from_pretrained(manifest["models"]["wavlm_large"])
    model = WavLMModel.from_pretrained(manifest["models"]["wavlm_large"]).to("cuda").eval()

    def feats(path):
        y = load16k(path)
        inp = fx(y, sampling_rate=SR, return_tensors="pt")
        with torch.inference_mode():
            h = model(inp.input_values.to("cuda"), output_hidden_states=True).hidden_states[6][0]
        return h.float().cpu().numpy()

    def win(h, t):
        b, a = h[t - 5:t].mean(axis=0), h[t:t + 5].mean(axis=0)
        return np.concatenate([b, a, np.abs(a - b)]).astype(np.float32)

    ok_frames = lambda h: range(10, h.shape[0] - 10)                       # 200 ms from the ends (50 frames a second)
    rng = np.random.default_rng(4)
    X, y = [], []
    for src_run, paste_run, items_file in (("w1c", "w6b", "fixword_w1c.jsonl"), ("w1d", "w6", "fixword_w1d.jsonl")):
        units, cuts, _, _ = load_units(src_run, paste_run, items_file)
        for (_item, _voice), m in sorted(units.items()):
            for arm, p in m.items():
                if arm == "regen":
                    h = feats(p)
                    ok = list(ok_frames(h))
                    for t in rng.choice(ok, size=min(10, len(ok)), replace=False):
                        X.append(win(h, t)); y.append(0)
                elif arm in ("paste", "paste_wide") and p in cuts:
                    h = feats(p)
                    ok = set(ok_frames(h))
                    cf = [int(round(c * 50)) for c in cuts[p]]  # noqa: RUF046 - value may be a numpy scalar
                    for c in cf:
                        for t in (c - 1, c, c + 1):
                            if t in ok:
                                X.append(win(h, t)); y.append(1)
                    far = [t for t in ok if all(abs(t - c) >= 5 for c in cf)]
                    for t in rng.choice(far, size=min(10, len(far)), replace=False):
                        X.append(win(h, t)); y.append(0)
    X, y = np.array(X), np.array(y)
    print(json.dumps({"d3_train_windows": len(y), "positives": int(y.sum())}), flush=True)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=4)).fit(X, y)
    units, cuts, _, items = load_units("w7", "w7", "fixword_w7.jsonl")
    scores = defaultdict(lambda: defaultdict(list))
    for (item, _voice), m in sorted(units.items()):
        pair = items[item]["pair"]
        for arm, p in m.items():
            h = feats(p)
            ts = list(ok_frames(h))
            if ts:
                pr = clf.predict_proba(np.array([win(h, t) for t in ts]))[:, 1]
                scores[(pair, arm)][item].append(float(pr.max()))
    report = {}
    for pair in ("hi-en", "ta-en"):
        flat = lambda arm: [s_ for v in scores[(pair, arm)].values() for s_ in v]  # noqa: B023 - closure left as written (frozen study)
        r = {}
        spl = {k: scores[(pair, "paste")].get(k, []) + scores[(pair, "paste_wide")].get(k, []) for k in set(scores[(pair, "paste")]) | set(scores[(pair, "paste_wide")])}
        a_ = auc([s_ for v in spl.values() for s_ in v], flat("regen"))
        lo, hi = boot_auc(spl, scores[(pair, "regen")])
        r["splices_vs_regen"] = {"auc": round(a_, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
        for arm, base in (("paste", "regen"), ("paste_wide", "regen"), ("learned_slot", "regen"), ("learned_slot", "src"), ("src", "regen")):
            b_ = auc(flat(arm), flat(base))
            lo2, hi2 = boot_auc(scores[(pair, arm)], scores[(pair, base)])
            r[f"{arm}_vs_{base}"] = {"auc": round(b_, 3), "lo": round(lo2, 3), "hi": round(hi2, 3), "n": (len(flat(arm)), len(flat(base)))}
        q = r["learned_slot_vs_regen"]
        r["verdict"] = ("inconclusive (the detector does not find splices)" if a_ < 0.80 else
                        "the infill's edits escape the detector" if q["auc"] <= 0.60 else "found" if q["lo"] > 0.60 else "partly found")
        report[pair] = r
        print(pair, json.dumps(r), flush=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "d3_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- D4
def main_d4(out_dir, eq_run=None):
    """D4 (README): D3's detector on real studio recordings: trained on W2's splices (original + the tts word), tested on
    W2b's splices, `noref_slot` edits, originals and codec-only clips."""
    import os

    import soundfile as sf
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoFeatureExtractor, WavLMModel

    from eval.experiments.ps_optional.pack import cut_paste
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    root = Path(manifest["remote_workspace"]) / "runs"
    fx = AutoFeatureExtractor.from_pretrained(manifest["models"]["wavlm_large"])
    model = WavLMModel.from_pretrained(manifest["models"]["wavlm_large"]).to("cuda").eval()

    def read(path):
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return y.mean(axis=1), sr

    def feats(y, sr):
        from scipy.signal import resample_poly
        if sr != SR:
            g = np.gcd(sr, SR)
            y = resample_poly(y, SR // g, sr // g).astype(np.float32)
        inp = fx(y, sampling_rate=SR, return_tensors="pt")
        with torch.inference_mode():
            h = model(inp.input_values.to("cuda"), output_hidden_states=True).hidden_states[6][0]
        return h.float().cpu().numpy()

    def win(h, t):
        b, a = h[t - 5:t].mean(axis=0), h[t:t + 5].mean(axis=0)
        return np.concatenate([b, a, np.abs(a - b)]).astype(np.float32)

    ok_frames = lambda h: range(10, h.shape[0] - 10)

    def units(run, spans_run):
        out = root / run / "out"
        align = {r["id"]: r for r in read_jsonl(out / "align.jsonl")}
        spans = {r["id"]: r["span"] for r in read_jsonl(root / spans_run / "out" / "spans.jsonl")}
        res = []
        for it in read_jsonl(out / "items.jsonl"):
            i = it["item"]
            if not align.get(i, {}).get("aligned") or f"{i}_tts" not in spans or not (out / "raw" / f"{i}_tts.wav").exists():
                continue
            a0, b0 = spans[f"{i}_tts"]
            res.append({"item": i, "lang": it["lang"], "orig": out / "orig" / f"{i}.wav", "tts": out / "raw" / f"{i}_tts.wav",
                            "codec": out / "raw" / f"{i}_codec.wav", "edit": out / "raw" / f"{i}_noref_slot.wav",
                            "old": align[i]["seconds"], "new": [a0 * 0.02, (b0 + 1) * 0.02]})
        return res

    def splice(u):
        yo, sr = read(u["orig"])
        yt, _ = read(u["tts"])
        y = cut_paste(yo, yt, u["old"], u["new"], sr)
        xf = int(0.005 * sr)
        i0 = int(u["old"][0] * sr)
        j0, j1 = int(u["new"][0] * sr), int(u["new"][1] * sr)
        return y, sr, [(i0 - xf / 2) / sr, (i0 - xf + (j1 - j0) - xf / 2) / sr]

    rng = np.random.default_rng(4)
    X, yv = [], []
    for u in units("w2_main", "w2_spans"):
        y, sr, cuts = splice(u)
        h = feats(y, sr)
        ok = set(ok_frames(h))
        cf = [int(round(c * 50)) for c in cuts]  # noqa: RUF046 - value may be a numpy scalar
        for c in cf:
            for t in (c - 1, c, c + 1):
                if t in ok:
                    X.append(win(h, t)); yv.append(1)
        far = [t for t in ok if all(abs(t - c) >= 5 for c in cf)]
        for t in rng.choice(far, size=min(10, len(far)), replace=False):
            X.append(win(h, t)); yv.append(0)
        for key in ("orig", "codec"):
            if u[key].exists():
                h = feats(*read(u[key]))
                okl = list(ok_frames(h))
                for t in rng.choice(okl, size=min(10, len(okl)), replace=False):
                    X.append(win(h, t)); yv.append(0)
    X, yv = np.array(X), np.array(yv)
    print(json.dumps({"d4_train_windows": len(yv), "positives": int(yv.sum())}), flush=True)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=4)).fit(X, yv)

    def score(y, sr):
        h = feats(y, sr)
        ts = list(ok_frames(h))
        return float(clf.predict_proba(np.array([win(h, t) for t in ts]))[:, 1].max()) if ts else None

    sc = defaultdict(lambda: defaultdict(list))
    for u in units("w2b_main", "w2b_spans"):
        y, sr, _ = splice(u)
        sc[(u["lang"], "splice")][u["item"]].append(score(y, sr))
        for key in ("orig", "codec", "edit"):
            if u[key].exists():
                sc[(u["lang"], key)][u["item"]].append(score(*read(u[key])))
        eq = root / eq_run / "out" / "raw" / f"{u['item']}_noref_slot_eq.wav" if eq_run else None
        if eq is not None and eq.exists():                                   # W2d: the same edit, codec colour undone
            sc[(u["lang"], "edit_eq")][u["item"]].append(score(*read(eq)))
    report = {}
    for lang in ("hi", "ta"):
        flat = lambda k: [v for xs in sc[(lang, k)].values() for v in xs if v is not None]  # noqa: B023 - closure left as written (frozen study)
        r = {}
        pairs_ = [("splice", "orig"), ("edit", "orig"), ("edit", "codec"), ("codec", "orig"), ("splice", "codec")]
        if eq_run:
            pairs_ += [("edit_eq", "orig"), ("edit_eq", "codec")]
        for a, b in pairs_:
            a_ = auc(flat(a), flat(b))
            lo, hi = boot_auc(sc[(lang, a)], sc[(lang, b)])
            r[f"{a}_vs_{b}"] = {"auc": round(a_, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": (len(flat(a)), len(flat(b)))}
        if eq_run:                                                          # W2d-1: paired eq - edit clip scores
            g = {i: [sc[(lang, "edit_eq")][i][0] - sc[(lang, "edit")][i][0]] for i in sc[(lang, "edit_eq")] if i in sc[(lang, "edit")]}
            from eval.experiments.ps_optional.score import boot_ci
            m_, lo_, hi_ = boot_ci(g)
            r["eq_minus_edit_score"] = {"diff": round(m_, 4), "lo": round(lo_, 4), "hi": round(hi_, 4), "n": len(g)}
            r["w2d_1"] = bool(r["edit_eq_vs_orig"]["auc"] <= r["edit_vs_orig"]["auc"] - 0.03 and hi_ < 0)
        q = r["edit_vs_orig"]
        r["verdict"] = ("inconclusive (the detector does not find splices)" if r["splice_vs_orig"]["auc"] < 0.80 else
                        "the edits escape the detector" if q["auc"] <= 0.60 else "found" if q["lo"] > 0.60 else "partly found")
        report[lang] = r
        print(lang, json.dumps(r), flush=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "d4_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    import sys
    if "--d4" in sys.argv:
        main_d4(sys.argv[sys.argv.index("--out") + 1], sys.argv[sys.argv.index("--eq-run") + 1] if "--eq-run" in sys.argv else None)
    elif "--d3" in sys.argv:
        main_d3(sys.argv[sys.argv.index("--out") + 1])
    elif "--d2" in sys.argv:
        main_d2()
    else:
        main()
