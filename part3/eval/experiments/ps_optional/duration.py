"""W3: a learned length for the hole of a word edit (§4.1), on CPU.

    python -m eval.experiments.ps_optional.duration build     # word durations of the Part 2 voices (written-form runs)
    python -m eval.experiments.ps_optional.duration train     # fit, compare with the rules, save the model

The hole of an edit must have the new word's length *as this voice would say it here*. OmniVoice's own rule gives a
word frames in proportion to its per-character weights (``vendor/ov_duration.py``) at the reply's average rate. The
learned model predicts the word's aligned duration from the word's text and the measured durations of its neighbours in
the recording being edited (their local rate), trained on the voice's own renderings: the written-form study's runs
E1, E2 and C1 (about 21,000 replies in five Part 2 voices and FLEURS, every word force-aligned by MMS).

Splits: the voice `v3_gu_male_en` (E2's held-out voice) and FLEURS are never trained on; replies are split 80/20 by a
hash of the reply id. Rules decided before the fit (README, W3): the model must cut the median absolute error on
held-out replies in the held-out voice by >= 20% against the better of two rules (global rate, local rate).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import unicodedata
from pathlib import Path

import numpy as np

from eval.experiments.ps_optional.vendor.ov_duration import RuleDurationEstimator

HERE = Path(__file__).resolve().parent
WF_RUNS = Path("/path/to/part3-written-form/outputs/written_form/runs")
RUN_NAMES = ["wf_e1_a", "wf_e1_b", "wf_e1_c", "wf_e2_member_k", "wf_e2_bn_male_bn", "wf_e2_gu_female_en", "wf_e2_gu_female_gu",
             "wf_e2_gu_male_en", "wf_e2_fleurs", "wf_c1_a", "wf_c1_b", "wf_c1_c"]
HELD_VOICES = ("v3_gu_male_en", "fleurs")
ROWS = HERE.parents[2] / "outputs" / "ps_optional" / "duration_w3_rows.jsonl"   # 180 MB, not in git (rebuilt by `build`)
FRAME_S = 0.02
K = 3                                                     # neighbours on each side for the local rate
EST = RuleDurationEstimator()
PUNCT_AFTER = {",": 1, ".": 2, "।": 2, "?": 3, "!": 3, ";": 1, ":": 1}
TAMIL = re.compile(r"[஀-௿]")
DEVA = re.compile(r"[ऀ-ॿ]")
VOWEL_SIGNS = re.compile(r"[ािीुूृेैोौॅॉाிீுூெேைொோௌ]")


def weight(word: str) -> float:
    return EST.calculate_total_weight(re.sub(r"[^\wऀ-ॿ஀-௿]", "", word))


def word_feats(word: str) -> dict:
    core = re.sub(r"[^\wऀ-ॿ஀-௿]", "", unicodedata.normalize("NFC", word))
    script = 2 if TAMIL.search(core) else 1 if DEVA.search(core) else 0
    latin_v = len(re.findall(r"[aeiouy]+", core.lower())) if script == 0 else 0
    native_v = len(VOWEL_SIGNS.findall(core)) + len(re.findall(r"[अ-औஅ-ஔ]", core))
    tail = word.rstrip()[-1:] if word.rstrip() else ""
    return {"w": weight(word), "chars": len(core), "vowels": latin_v + native_v, "script": script, "punct": PUNCT_AFTER.get(tail, 0),
                "upper": float(core.isupper() and len(core) > 1)}


def voice_of(v: str) -> str:
    return "fleurs" if v.startswith("fleurs") else re.sub(r"_(hi|ta)$", "", v)


def slots(frames):
    """W3b: a word's *slot*, from the midpoint of the gap before it to the midpoint of the gap after it (the first and
    last words keep their own edges). A CTC span is the word's core; the slot is the room the word takes in the reply."""
    out = []
    n = len(frames)
    for i, f in enumerate(frames):
        if f is None:
            out.append(None)
            continue
        prev = next((frames[j] for j in range(i - 1, -1, -1) if frames[j] is not None), None)
        nxt = next((frames[j] for j in range(i + 1, n) if frames[j] is not None), None)
        lo = (prev[1] + f[0]) / 2 if prev else f[0]
        hi = (f[1] + nxt[0]) / 2 if nxt else f[1]
        out.append([lo, hi])
    return out


def rows_of_clip(words, frames, voice, reply, target="span"):
    """One row per aligned word: its features, the measured rate of its neighbours, the clip's rate, its duration
    (``target``: the CTC span, W3; or the slot, W3b)."""
    if target == "slot":
        frames = slots(frames)
    durs = [None if f is None else (f[1] - f[0] + 1) * FRAME_S for f in frames]
    ws = [weight(w) for w in words]
    total_w = sum(w for w, d in zip(ws, durs) if d is not None and w > 0)
    total_d = sum(d for w, d in zip(ws, durs) if d is not None and w > 0)
    out = []
    n = len(words)
    for i, (word, d) in enumerate(zip(words, durs)):
        if d is None or ws[i] <= 0:
            continue
        nb = [j for j in range(max(0, i - K), min(n, i + K + 1)) if j != i and durs[j] is not None and ws[j] > 0]
        if not nb or total_w - ws[i] <= 0:
            continue
        local = sum(durs[j] for j in nb) / sum(ws[j] for j in nb)               # seconds per unit weight
        clip = (total_d - d) / (total_w - ws[i])
        f = word_feats(word)
        out.append(dict(f, pos=i / max(1, n - 1), first=float(i == 0), last=float(i == n - 1), local=local, clip=clip,
                        nb=len(nb), dur=d, voice=voice, reply=reply, lang=1 if TAMIL.search("".join(words)) else 0))
    return out


def cmd_build(a):
    rows = []
    for run in RUN_NAMES:
        out = WF_RUNS / run / "out"
        with open(out / "requests.jsonl", encoding="utf-8") as _fh:
            req = {json.loads(l)["id"]: json.loads(l) for l in _fh}
        with open(out / "mms.jsonl", encoding="utf-8") as _fh:
            for line in _fh:
                m = json.loads(line)
                if not m.get("aligned") or not m.get("word_frames"):
                    continue
                r = req[m["id"]]
                words = r["text"].split()
                if len(words) != len(m["word_frames"]):
                    continue
                rows += rows_of_clip(words, m["word_frames"], voice_of(r["voice"]), r["reply"], a.target)
    path = ROWS if a.target == "span" else ROWS.with_name("duration_w3b_rows.jsonl")
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "voices": sorted({r["voice"] for r in rows})}))


FEATURES = ["w", "chars", "vowels", "script", "punct", "upper", "pos", "first", "last", "nb", "lang", "log_local", "log_clip",
            "log_rule_local", "log_rule_clip"]


def matrix(rows):
    X = []
    for r in rows:
        X.append([r["w"], r["chars"], r["vowels"], r["script"], r["punct"], r["upper"], r["pos"], r["first"], r["last"], r["nb"],
                  r["lang"], np.log(r["local"]), np.log(r["clip"]), np.log(r["w"] * r["local"]), np.log(r["w"] * r["clip"])])
    return np.asarray(X, dtype=float)


def fold(reply: str) -> str:
    return "test" if int(hashlib.sha1(f"w3|{reply}".encode()).hexdigest()[:8], 16) % 5 == 0 else "train"


def cmd_train(a):
    from sklearn.ensemble import HistGradientBoostingRegressor
    with open(ROWS if a.target == "span" else ROWS.with_name("duration_w3b_rows.jsonl"), encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh]
    train = [r for r in rows if r["voice"] not in HELD_VOICES and fold(r["reply"]) == "train"]
    Xtr, ytr = matrix(train), np.log([r["dur"] for r in train])
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=4)
    model.fit(Xtr, ytr)
    report = {"train_rows": len(train), "features": FEATURES}
    for name, sel in (("seen voices, held-out replies", lambda r: r["voice"] not in HELD_VOICES and fold(r["reply"]) == "test"),
                      ("held-out voice v3_gu_male_en, held-out replies", lambda r: r["voice"] == "v3_gu_male_en" and fold(r["reply"]) == "test"),
                      ("FLEURS, held-out replies", lambda r: r["voice"] == "fleurs" and fold(r["reply"]) == "test")):
        te = [r for r in rows if sel(r)]
        y = np.array([r["dur"] for r in te])
        pred = np.exp(model.predict(matrix(te)))
        rl = np.array([r["w"] * r["local"] for r in te])
        rc = np.array([r["w"] * r["clip"] for r in te])
        err = lambda p: float(np.median(np.abs(p - y)))  # noqa: B023 - closure left as written (frozen study)
        rel = lambda p: float(np.median(np.abs(p - y) / y))  # noqa: B023 - closure left as written (frozen study)
        rng = np.random.default_rng(4)
        replies = sorted({r["reply"] for r in te})
        idx = {rp: [i for i, r in enumerate(te) if r["reply"] == rp] for rp in replies}
        best_rule = rl if err(rl) <= err(rc) else rc
        gains = []
        for _ in range(2000):
            pick = rng.integers(0, len(replies), len(replies))
            ii = np.concatenate([idx[replies[k]] for k in pick])
            gains.append(1 - np.median(np.abs(pred[ii] - y[ii])) / np.median(np.abs(best_rule[ii] - y[ii])))
        report[name] = {"n": len(te), "mae_ms": {"model": round(1000 * err(pred), 1), "rule_local": round(1000 * err(rl), 1),
                                                   "rule_clip": round(1000 * err(rc), 1)},
                            "rel_err": {"model": round(rel(pred), 3), "rule_local": round(rel(rl), 3), "rule_clip": round(rel(rc), 3)},
                            "gain_vs_best_rule": round(1 - err(pred) / err(best_rule), 3),
                            "gain_ci": [round(float(np.percentile(gains, 2.5)), 3), round(float(np.percentile(gains, 97.5)), 3)]}
    held = report["held-out voice v3_gu_male_en, held-out replies"]
    report["w3_passes"] = bool(held["gain_vs_best_rule"] >= 0.20 and held["gain_ci"][0] > 0)
    tag = "w3" if a.target == "span" else "w3b"
    (HERE / "inputs" / f"duration_{tag}.pkl").write_bytes(pickle.dumps({"model": model, "features": FEATURES, "k": K, "target": a.target}))
    (HERE / "inputs" / f"duration_{tag}_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


class Predictor:
    """At edit time: the new word's duration (s) from its text and the aligned durations of the source's other words."""

    def __init__(self, path=HERE / "inputs" / "duration_w3.pkl"):
        d = pickle.loads(Path(path).read_bytes())
        self.model, self.k, self.target = d["model"], d["k"], d.get("target", "span")

    def __call__(self, words, frames, i, new_word):
        """``words``: the source's words with the new word at index ``i``; ``frames``: [first, last] MMS frames per
        word (the wrong word's own are ignored)."""
        frames = list(frames)
        if self.target == "span":
            frames[i] = [0, 0]                                    # placeholder: not used for the neighbours' rate
        # (slot: the old word's span stays: the neighbours' slots end at the midpoints of the gaps around it)
        rows = rows_of_clip(words[:i] + [new_word] + words[i + 1:], frames, "x", "x", self.target)
        row = next((r for r in rows if abs(r["pos"] - i / max(1, len(words) - 1)) < 1e-9), None)
        if row is None:
            return None
        return float(np.exp(self.model.predict(matrix([row]))[0]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("build", "train"):
        q = sub.add_parser(name)
        q.add_argument("--target", choices=("span", "slot"), default="span")
    a = p.parse_args(argv)
    {"build": cmd_build, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
