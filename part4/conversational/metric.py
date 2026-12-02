"""The conversationality metric: 0 (sounds read) to 1 (sounds conversational).

    python metric.py before  --real <v2> --tts <v3_tts> --out <v3>    # report the real-speech-only models on the TTS pairs
    python metric.py train   ...                                      # add TTS to training, choose on select, calibrate, test

Splits are by speaker: train / dev-A+TTS select (choose epoch and model) / dev-B+TTS calib (calibrate) / test.
The score is a calibrated probability (Platt scaling per language, real and TTS weighted equally, 50/50 classes)."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import train
from common import SEED, SETS, Norm
from train import DEV, Model, bacc, matched

LANG = ("hi", "ta")
INPUTS = {"timing": (None, "all"), "delivery": ("low:12", "all"), "full": ("full:16", "all")}


def load(real, tts):
    a = train.load(real + "/features", real + "/manifest.parquet")
    b = train.load(tts + "/features", tts + "/manifest.parquet")
    d = pd.concat([a[0], b[0]], ignore_index=True)
    return dict(d=d, full=np.concatenate([a[1], b[1]]), low=np.concatenate([a[2], b[2]]))


def sets(d):
    """Index arrays of every split."""
    ix = lambda m: np.flatnonzero(m.to_numpy())
    iv, orig = (d.source == "iv") & d.y.notna(), d.aug == 0
    dev = d[iv & orig & (d.split == "dev")]
    half = set(np.random.default_rng(SEED).permutation(sorted(dev.speaker.unique()))[::2])
    tr = d[iv & (d.split == "train")]
    omni = d.source == "tts_omni"
    return dict(
        train=np.concatenate([matched(tr[tr.aug == k]).index.to_numpy() for k in (0, 1)]),
        select=matched(dev[dev.speaker.isin(half)]).index.to_numpy(),
        calib=matched(dev[~dev.speaker.isin(half)]).index.to_numpy(),
        test=matched(d[iv & orig & (d.split == "test")]).index.to_numpy(),
        tts_train=ix(omni & (d.split == "train")), tts_select=ix(omni & (d.split == "select")),
        tts_calib=ix(omni & (d.split == "calib")), tts_test=ix(omni & (d.split == "test")),
        parler=ix(d.source == "tts_parler"))


def pairs(d, ix):
    """-> (conversational-tone indices, read-tone indices) of complete pairs."""
    t = d.iloc[ix].assign(i=ix).pivot_table(index="pair", columns="style", values="i").dropna()
    return t.Extempore.to_numpy(int), t.Read.to_numpy(int)


def tts_scores(d, ix, p):
    out = {}
    for lang in LANG:
        j = ix[d.lang.to_numpy()[ix] == lang]
        e, r = pairs(d, j)
        out[lang] = dict(pairs=len(e), pair_acc=round(float(((p[e] > p[r]) + 0.5 * (p[e] == p[r])).mean()), 4),
                         bacc=round(bacc(d.y.to_numpy()[j], p[j]), 4), auc=round(float(roc_auc_score(d.y.to_numpy()[j], p[j])), 4),
                         mean_read=round(float(p[r].mean()), 3), mean_conv=round(float(p[e].mean()), 3))
    return out


def real_scores(d, S, p):
    ix = lambda m: np.flatnonzero(m.to_numpy())
    out = {}
    for lang in LANG:
        L = d.lang == lang
        r = {}
        j = S["test"][L.to_numpy()[S["test"]]]
        r["test"] = round(bacc(d.y.to_numpy()[j], p[j]), 4)
        for src in ("iv_raw", "rasa"):
            m = (d.source == src) & L
            if m.any():
                k = matched(d[m]).index.to_numpy()
                r[src] = round(bacc(d.y.to_numpy()[k], p[k]), 4)
        t = d[d.source.isin(["vaani", "kathbath"]) & L]
        t = t.assign(y=(t.source == "vaani").astype(float))
        k = matched(t).index.to_numpy()
        r["vaani_vs_kathbath"] = round(bacc(t.y.loc[k], p[k]), 4)
        base = d[(d.source == "iv") & (d.aug == 0) & (d.split == "test") & L]
        for sp in (1.25, 1.5, 0.8):
            x = d[(d.split == "x_speed") & L & (d.speed == sp)]
            m = x.reset_index().merge(base.reset_index()[["index", "file", "row"]], on=["file", "row"], suffixes=("", "_o"))
            r[f"speed_{sp}_flipped"] = round(float(((p[m.index_o.to_numpy()] > .5) != (p[m["index"].to_numpy()] > .5)).mean()), 4)
        out[lang] = r
    return out


class Net:
    """logit = MLP(standardised inputs); predict() returns the uncalibrated probability."""
    def __init__(self, n):
        self.net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(n, 256), torch.nn.ReLU(), torch.nn.Dropout(0.5),
                                       torch.nn.Linear(256, 1))

    @torch.inference_mode()
    def logit(self, X):
        self.net.to(DEV).eval()
        x = torch.tensor(X, device=DEV)
        return self.net((x - self.mu.to(DEV)) / self.sd.to(DEV))[:, 0].cpu().numpy()

    def predict(self, X):
        return 1 / (1 + np.exp(-self.logit(X)))


def fit(name, mode, S, I, epochs=40):
    """mode: real | tts (also cross-entropy on TTS clips) | tts+rank (also: conversational tone above read tone within a pair)."""
    d = S["d"]
    emb, timing = INPUTS[name]
    m = Model(emb, timing, "mlp", True)
    m.norm = Norm(d.iloc[I["train"]], SETS[timing])
    torch.manual_seed(SEED)
    T = lambda ix: torch.tensor(m.X(S, ix), device=DEV)
    y = torch.tensor(d.y.fillna(0).to_numpy(np.float32), device=DEV)
    Xr, yr = T(I["train"]), y[I["train"]]
    net = Net(Xr.shape[1])
    ref = Xr if mode == "real" else torch.cat([Xr, T(I["tts_train"])])
    sd = ref.std(0)
    net.mu, net.sd = ref.mean(0), torch.where(sd < 1e-3, torch.full_like(sd, 1e9), sd)
    z = lambda x: net.net((x - net.mu) / net.sd)[:, 0]
    if mode != "real":
        Xt, yt = T(I["tts_train"]), y[I["tts_train"]]
        e, r = pairs(d, I["tts_train"])
        Xe, Xp = T(e), T(r)
    net.net.to(DEV)
    opt = torch.optim.AdamW(net.net.parameters(), lr=3e-4, weight_decay=0.1)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    pos = (yr == 0).sum() / (yr == 1).sum()
    best = -1
    for ep in range(epochs):
        net.net.train()
        for b in torch.randperm(len(Xr), device=DEV).split(256):
            loss = bce(z(Xr[b]), yr[b], pos_weight=pos)
            if mode != "real":
                k = torch.randint(len(Xt), (64,), device=DEV)
                loss = loss + 0.5 * bce(z(Xt[k]), yt[k])
            if mode == "tts+rank":
                k = torch.randint(len(Xe), (64,), device=DEV)
                x = z(torch.cat([Xe[k], Xp[k]]))            # one pass, so both sides of a pair see the same mode
                loss = loss + 0.5 * torch.nn.functional.softplus(-(x[:64] - x[64:])).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
        m.m = net
        s = select_score(d, I, lambda ix: m(S, ix), mode)
        if s > best:
            best, state = s, {k: v.clone() for k, v in net.net.state_dict().items()}
    net.net.load_state_dict(state)
    net.net.cpu(); net.mu, net.sd = net.mu.cpu(), net.sd.cpu()
    m.m = net
    return m


def select_score(d, I, predict, mode):
    """Real dev-A balanced accuracy; for modes with TTS, averaged with the TTS select pair accuracy."""
    p = np.zeros(len(d))
    j = np.concatenate([I["select"], I["tts_select"]])
    p[j] = predict(j)
    lang = d.lang.to_numpy()
    real = np.mean([bacc(d.y.to_numpy()[I["select"][lang[I["select"]] == l]], p[I["select"][lang[I["select"]] == l]]) for l in LANG])
    if mode == "real":
        return float(real)
    tts = np.mean([v["pair_acc"] for v in tts_scores(d, I["tts_select"], p).values()])
    return float((real + tts) / 2)


def logits(models, S, ix):
    """Mean logit of the member models."""
    return np.mean([m.m.logit(m.X(S, ix)) for m in models], axis=0)


def calibrate(d, I, z):
    """Platt scaling per language on dev-B + TTS calib; real and TTS get equal weight, classes balanced within each."""
    cal = {}
    for lang in LANG:
        X, y, w = [], [], []
        for key in ("calib", "tts_calib"):
            j = I[key][d.lang.to_numpy()[I[key]] == lang]
            t = d.y.to_numpy()[j]
            X.append(z[j]); y.append(t); w.append(np.where(t == 1, 0.25 / (t == 1).sum(), 0.25 / (t == 0).sum()))
        X, y, w = map(np.concatenate, (X, y, w))
        c = LogisticRegression(C=1e6).fit(X[:, None], y, sample_weight=w * len(y))
        cal[lang] = (float(c.coef_[0, 0]), float(c.intercept_[0]))
    return cal


def apply_cal(d, z, cal):
    a = d.lang.map({k: v[0] for k, v in cal.items()}).to_numpy()
    b = d.lang.map({k: v[1] for k, v in cal.items()}).to_numpy()
    return 1 / (1 + np.exp(-(a * z + b)))


def calibration_quality(y, p):
    """Expected calibration error (10 bins), Brier score, log loss; plus the reliability table."""
    b = np.minimum((p * 10).astype(int), 9)
    table = [(f"{k / 10:.1f}-{(k + 1) / 10:.1f}", int((b == k).sum()), round(float(p[b == k].mean()), 3), round(float(y[b == k].mean()), 3))
             for k in range(10) if (b == k).any()]
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(ece=round(float(sum(n * abs(c - f) for _, n, c, f in table) / len(y)), 4), brier=round(float(np.mean((p - y) ** 2)), 4),
                logloss=round(float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), 4)), table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["before", "train"])
    ap.add_argument("--real", required=True)
    ap.add_argument("--tts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = load(a.real, a.tts)
    d = S["d"]
    I = sets(d)
    print({k: len(v) for k, v in I.items()})
    everything = np.arange(len(d))

    if a.step == "before":
        rep = {}
        for n in ("rate", "timing", "lowpass", "lowpass+timing", "wavlm", "wavlm+timing"):
            p = joblib.load(f"{a.real}/model_{n}.joblib")(S, everything)
            rep[n] = {k: tts_scores(d, I[k], p) for k in ("tts_test", "parler")}
        json.dump(rep, open(a.out + "/before.json", "w"), indent=1)
        t = pd.DataFrame([dict(model=n, set=k, lang=l, **v) for n, r in rep.items() for k, s in r.items() for l, v in s.items()])
        print(t.to_string(index=False))
        return

    fitted, report, score = {}, {}, {}
    for name in INPUTS:
        for mode in ("real", "tts", "tts+rank"):
            key = f"{name}/{mode}"
            m = fit(name, mode, S, I)
            fitted[key] = [m]
    fitted["delivery+full/tts+rank"] = fitted["delivery/tts+rank"] + fitted["full/tts+rank"]
    for key, ms in fitted.items():
        z = logits(ms, S, everything)
        p = 1 / (1 + np.exp(-z))
        score[key] = select_score(d, I, lambda ix: p[ix], "tts")
        report[key] = dict(select=round(score[key], 4), tts_test=tts_scores(d, I["tts_test"], p), parler=tts_scores(d, I["parler"], p),
                           real=real_scores(d, I, p))
        r = report[key]
        print(key, "select", r["select"], "| pair acc omni", [r["tts_test"][l]["pair_acc"] for l in LANG], "parler",
              [r["parler"][l]["pair_acc"] for l in LANG], "| real", [r["real"][l]["test"] for l in LANG], flush=True)

    best = max(score, key=score.get)
    delivery = max((k for k in score if k.startswith("delivery/")), key=score.get)
    final = {}
    for role, key in (("conversational", best), ("delivery", delivery)):
        z = logits(fitted[key], S, everything)
        cal = calibrate(d, I, z)
        p = apply_cal(d, z, cal)
        raw = 1 / (1 + np.exp(-z))
        out = dict(model=key, platt=cal, real=real_scores(d, I, p), tts_test=tts_scores(d, I["tts_test"], p), parler=tts_scores(d, I["parler"], p))
        for part in ("test", "tts_test", "parler"):
            for lang in LANG:
                j = I[part][d.lang.to_numpy()[I[part]] == lang]
                y = d.y.to_numpy()[j]
                q0, _ = calibration_quality(y, raw[j])
                q1, table = calibration_quality(y, p[j])
                out.setdefault("calibration", {})[f"{part}_{lang}"] = dict(before=q0, after=q1, reliability=table)
        # where each kind of clip lands on the 0-1 scale
        kinds = [("real read (test)", (d.source == "iv") & (d.split == "test") & (d.aug == 0) & (d["style"] == "Read")),
                 ("real extempore (test)", (d.source == "iv") & (d.split == "test") & (d.aug == 0) & (d["style"] == "Extempore")),
                 ("real two-party conversation", d.split == "x_conv"), ("Kathbath read", d.source == "kathbath"), ("Vaani spontaneous", d.source == "vaani")]
        for sysname in ("omni", "parler"):
            for tone in ("Read", "Extempore"):
                kinds.append((f"TTS {sysname} {tone} tone", (d.source == "tts_" + sysname) & (d.split == "test") & (d["style"] == tone)))
        out["scale"] = {n: {l: [round(float(q), 3) for q in np.percentile(p[(m & (d.lang == l)).to_numpy()], [25, 50, 75])] for l in LANG} for n, m in kinds}
        report["_" + role] = out
        for mm in fitted[key]:
            mm.m.net.cpu()
        joblib.dump(dict(models=fitted[key], platt=cal, name=key), f"{a.out}/metric_{role}.joblib")
        d.assign(score=p).loc[d.source.str.startswith("tts"), ["source", "lang", "split", "pair", "style", "score"]].to_csv(f"{a.out}/tts_scores_{role}.csv", index=False)
        print(f"\n== {role}: {key}")
        print("calibration", {k: (v["before"]["ece"], v["after"]["ece"], v["after"]["brier"]) for k, v in out["calibration"].items()})
        print("quartiles on the 0-1 scale"); print(pd.DataFrame(out["scale"]).T.to_string())
        print("real", json.dumps(out["real"])); print("tts_test", json.dumps(out["tts_test"])); print("parler", json.dumps(out["parler"]))
        for k, v in out["calibration"].items():
            print(k, "reliability (bin, n, mean score, share conversational):", v["reliability"])
    json.dump(report, open(a.out + "/report.json", "w"), indent=1)


if __name__ == "__main__":
    import metric                                            # so the saved models are importable as metric.Net
    metric.main()
