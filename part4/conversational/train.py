"""Step 3: train read (0) vs conversational (1) classifiers on IndicVoices and test how they generalise.

Everything is chosen on the length-matched DEV split only (epoch, encoder layer, final model). Test numbers are reports.
Accuracy is balanced accuracy at threshold 0.5 on single clips of unseen speakers, clip lengths matched between classes."""
import argparse
import glob
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import SEED, SETS, Norm, words_of

LABEL = {"Read": 0, "Extempore": 1}
LAYERS = (4, 8, 12, 16)
D = 2048                                                    # mean + s.d. of one WavLM-large layer
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(folder, manifest):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{folder}/*.parquet"))], ignore_index=True)
    uid, full, low = [], [], []
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        z = np.load(f)
        if len(z["uid"]):
            uid.append(z["uid"]); full.append(z["full"]); low.append(z["low"])
    uid, full, low = np.concatenate(uid), np.concatenate(full), np.concatenate(low)
    first = np.unique(uid, return_index=True)[1]
    d = d.drop_duplicates("uid").set_index("uid").loc[uid[first]].reset_index()
    m = pd.read_parquet(manifest)[["uid", "file", "row", "text"]]
    d["base"] = d.uid % 10_000_000
    d = d.merge(m.rename(columns={"uid": "base"}), on="base", how="left")
    d["y"] = d["style"].map(LABEL).astype(float)
    r = d.source == "rasa"
    d.loc[r, "y"] = (d.loc[r, "style"] == "CONV").astype(float)
    return d, full[first].astype(np.float32), low[first].astype(np.float32)


def matched(d):
    """Equal class counts in every (language, 1 s of speech) bin, so length cannot separate them."""
    rng = np.random.default_rng(SEED)
    keep = []
    for _, g in d.groupby(["lang", d.speech_dur.astype(int)]):
        parts = [g.index[g.y == c].to_numpy() for c in (0, 1)]
        n = min(map(len, parts))
        for p in parts:
            keep.extend(rng.choice(p, n, replace=False))
    return d.loc[keep]


def bacc(y, p):
    y, p = np.asarray(y), np.asarray(p) > 0.5
    return float((p[y == 1].mean() + (~p[y == 0]).mean()) / 2)


class MLP:
    """Standardised inputs -> 256 ReLU -> 1. The epoch with the best dev balanced accuracy is kept."""
    def __init__(self, epochs=40, hidden=256):
        self.epochs, self.hidden = epochs, hidden

    def fit(self, X, y, Xd, yd):
        torch.manual_seed(SEED)
        X, y = torch.tensor(X, device=DEV), torch.tensor(y, dtype=torch.float32, device=DEV)
        sd = X.std(0)                                       # a column constant in training (the language flag in a one-language fit) is ignored
        self.mu, self.sd = X.mean(0), torch.where(sd < 1e-3, torch.full_like(sd, 1e9), sd)
        net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(X.shape[1], self.hidden), torch.nn.ReLU(),
                                  torch.nn.Dropout(0.5), torch.nn.Linear(self.hidden, 1)).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.1)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        pos = (y == 0).sum() / (y == 1).sum()
        best = -1
        for _ in range(self.epochs):
            net.train()
            for b in torch.randperm(len(X), device=DEV).split(256):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net((X[b] - self.mu) / self.sd)[:, 0], y[b], pos_weight=pos)
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
            self.net = net
            s = bacc(yd, self.predict(Xd))
            if s > best:
                best, state = s, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(state)
        return self

    @torch.inference_mode()
    def predict(self, X):
        self.net.eval()
        return torch.sigmoid(self.net((torch.tensor(X, device=DEV) - self.mu) / self.sd)[:, 0]).cpu().numpy()


class Model:
    """inputs: any of 'full:<layer>', 'low:<layer>', and a timing feature set from common.SETS. kind: mlp | logreg | gbm."""
    def __init__(self, emb, timing, kind, aug):
        self.emb, self.timing, self.kind, self.aug = emb, timing, kind, aug

    def X(self, S, ix, norm_lang=None):
        d, parts = S["d"], []
        if self.emb:
            src, layer = self.emb.split(":")
            k = LAYERS.index(int(layer))
            parts.append(S[src][ix, k * D:(k + 1) * D])
        if self.timing:
            parts.append(self.norm(d.iloc[ix], norm_lang).astype(np.float32))
        parts.append((d.lang.to_numpy()[ix] == "ta").astype(np.float32)[:, None])
        return np.concatenate(parts, 1).astype(np.float32)

    def fit(self, S, tr, dev):
        d = S["d"]
        if not self.aug:
            tr = tr[d.aug.to_numpy()[tr] == 0]
        if self.timing:
            self.norm = Norm(d.iloc[tr], SETS[self.timing])
        y = d.y.to_numpy()
        if self.kind == "mlp":
            self.m = MLP().fit(self.X(S, tr), y[tr], self.X(S, dev), y[dev])
        else:
            m = LogisticRegression(C=0.5, max_iter=5000) if self.kind == "logreg" else HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=400, min_samples_leaf=100, l2_regularization=1.0, random_state=SEED)
            self.m = m.fit(self.X(S, tr), y[tr])
        return self

    def __call__(self, S, ix, norm_lang=None):
        if not len(ix):
            return np.zeros(0)
        X = self.X(S, ix, norm_lang)
        return self.m.predict(X) if self.kind == "mlp" else self.m.predict_proba(X)[:, 1]


def evaluate(model, S, train_ix, dev_ix):
    d = S["d"]
    ix = lambda mask: np.flatnonzero(mask.to_numpy())
    orig = d.aug == 0
    iv = (d.source == "iv") & orig
    r = {}
    p_all = model(S, np.arange(len(d)))
    score = lambda i: (round(bacc(d.y.to_numpy()[i], p_all[i]), 4), round(float(roc_auc_score(d.y.to_numpy()[i], p_all[i])), 4))
    mi = lambda mask: matched(d[mask & d.y.notna()]).index.to_numpy()
    r["dev"] = score(dev_ix)
    for lang in ("hi", "ta"):
        L = d.lang == lang
        r[f"test_{lang}"] = score(mi(iv & (d.split == "test") & L))
        r[f"test_{lang}_unmatched"] = score(ix(iv & (d.split == "test") & L & d.y.notna()))
        for src in ("iv_raw", "rasa"):
            if ((d.source == src) & L).any():
                r[f"{src}_{lang}"] = score(mi((d.source == src) & L))
        pair = d.source.isin(["vaani", "kathbath"]) & L
        if pair.any():
            t = d[pair].assign(y=(d[pair].source == "vaani").astype(float))
            i = matched(t).index.to_numpy()
            r[f"vaani_vs_kathbath_{lang}"] = (round(bacc(t.y.loc[i], p_all[i]), 4), round(float(roc_auc_score(t.y.loc[i], p_all[i])), 4))
        for tag, mask in (("conversation", d.split == "x_conv"), ("vaani", d.source == "vaani"), ("kathbath_read", d.source == "kathbath")):
            i = ix(mask & L)
            if len(i):
                r[f"{tag}_{lang}_called_conv"] = round(float((p_all[i] > 0.5).mean()), 4)
        # the same clips at another speed
        base = d[iv & (d.split == "test") & L]
        for sp in (1.25, 1.5, 0.8):
            x = d[(d.split == "x_speed") & L & (d.speed == sp)]
            j = x.reset_index().merge(base.reset_index()[["index", "file", "row"]], on=["file", "row"], suffixes=("", "_orig"))
            if len(j):
                p0, p1 = p_all[j.index_orig.to_numpy()], p_all[j["index"].to_numpy()]
                r[f"speed_{sp}_{lang}_flipped"] = round(float(((p0 > .5) != (p1 > .5)).mean()), 4)
        # cross-language: fit on the other language only
        other = "ta" if lang == "hi" else "hi"
        tr = train_ix[d.lang.to_numpy()[train_ix] == other]
        dv = dev_ix[d.lang.to_numpy()[dev_ix] == other]
        m2 = Model(model.emb, model.timing, model.kind, model.aug).fit(S, tr, dv)
        i = mi(iv & (d.split == "test") & L)
        if m2.timing:                                        # timing features keep the target language's own scale
            m2.norm = Norm(d.iloc[train_ix], SETS[m2.timing])
        r[f"cross_{other}_to_{lang}"] = (round(bacc(d.y.to_numpy()[i], m2(S, i)), 4), round(float(roc_auc_score(d.y.to_numpy()[i], m2(S, i))), 4))
    return r


def text_control(d):
    """How far do the words alone get? Character n-grams of the transcript, no audio at all."""
    iv = d[(d.source == "iv") & (d.aug == 0) & d.y.notna()]
    clean = iv.text.map(lambda t: " ".join(words_of(t)))
    tr, te = iv.split == "train", matched(iv[iv.split == "test"]).index
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True)
    m = LogisticRegression(C=4, max_iter=3000).fit(v.fit_transform(clean[tr]), iv.y[tr])
    p = pd.Series(m.predict_proba(v.transform(clean.loc[te]))[:, 1], index=te)
    return {f"test_{l}": (round(bacc(iv.y.loc[i], p.loc[i]), 4), round(float(roc_auc_score(iv.y.loc[i], p.loc[i])), 4))
            for l in ("hi", "ta") for i in [te[iv.lang.loc[te] == l]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, full, low = load(a.features, a.manifest)
    S = dict(d=d, full=full, low=low)
    iv = (d.source == "iv") & d.y.notna()
    train_ix = np.flatnonzero((iv & (d.split == "train")).to_numpy())
    # augmented copies are matched separately so that both stay balanced in length
    train_ix = np.concatenate([matched(d.loc[train_ix][d.aug.loc[train_ix] == k]).index.to_numpy() for k in (0, 1)])
    dev_ix = matched(d[iv & (d.split == "dev") & (d.aug == 0)]).index.to_numpy()
    print(f"clips {len(d)} | train {len(train_ix)} (augmented {int(d.aug.iloc[train_ix].sum())}) | dev {len(dev_ix)}")
    print("last_len medians (alignment check):", d[(d.source == "iv") & (d.aug == 0)].groupby(["lang", "style"]).last_len.median().round(2).to_dict())
    report = {"text_only_control": text_control(d)}
    print("text-only control:", report["text_only_control"], flush=True)

    # 1. which encoder layer, chosen on dev
    layer = {}
    for src in ("full", "low"):
        s = {k: bacc(d.y.iloc[dev_ix], Model(f"{src}:{k}", None, "mlp", True).fit(S, train_ix, dev_ix)(S, dev_ix)) for k in LAYERS}
        layer[src] = max(s, key=s.get)
        print(f"dev balanced accuracy by layer ({src}):", {k: round(v, 4) for k, v in s.items()}, flush=True)
    F, W = f"full:{layer['full']}", f"low:{layer['low']}"
    ladder = {
        "wpm": Model(None, "wpm", "logreg", True), "rate": Model(None, "clean_rate", "logreg", True),
        "rate_noaug": Model(None, "clean_rate", "logreg", False),
        "timing": Model(None, "all", "gbm", True), "timing_noaug": Model(None, "all", "gbm", False),
        "timing_mlp": Model(None, "all", "mlp", True), "speed_free": Model(None, "speed_free", "gbm", True),
        "lowpass": Model(W, None, "mlp", True), "lowpass+timing": Model(W, "all", "mlp", True),
        "wavlm": Model(F, None, "mlp", True), "wavlm_noaug": Model(F, None, "mlp", False),
        "wavlm+timing": Model(F, "all", "mlp", True),
    }
    for name, m in ladder.items():
        m.fit(S, train_ix, dev_ix)
        report[name] = evaluate(m, S, train_ix, dev_ix)
        joblib.dump(m, f"{a.out}/model_{name}.joblib")
        print(name, "dev", report[name]["dev"], "test hi", report[name]["test_hi"], "ta", report[name]["test_ta"], flush=True)
    report["_chosen_on_dev"] = max(ladder, key=lambda n: report[n]["dev"][0])
    report["_layers"] = layer
    json.dump(report, open(f"{a.out}/report.json", "w"), indent=1)
    names = list(ladder)
    tab = pd.DataFrame({n: {k: (f"{v[0]:.3f}/{v[1]:.3f}" if isinstance(v, (list, tuple)) else f"{v:.3f}") for k, v in report[n].items()} for n in names})
    pd.set_option("display.width", 260)
    print("\nbalanced accuracy/AUC, or share")
    for k in range(0, len(names), 6):
        print("\n" + tab.iloc[:, k:k + 6].to_string())
    print("chosen on dev:", report["_chosen_on_dev"], "layers", layer)


if __name__ == "__main__":
    import train                                             # so pickled classes are importable as train.Model
    train.main()
