"""Step 1: pick clips and write manifest.parquet (no audio read).
IndicVoices: our own speaker-disjoint split (the local train/valid share speakers); speakers of the raw uncut recordings are held out."""
import argparse
import glob
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import DATA, LANGS, RAW, SEED, words_of

rng = np.random.default_rng(SEED)


def scan(folder, cols):
    out = []
    for f in sorted(glob.glob(f"{DATA}/{folder}/**/*.parquet", recursive=True)):
        x = pq.read_table(f, columns=cols).to_pandas()
        x["file"], x["row"] = f, np.arange(len(x))
        out.append(x)
    return pd.concat(out, ignore_index=True)


def usable(d, lo=3.0, hi=20.0):
    d["duration"] = pd.to_numeric(d.duration, errors="coerce")
    d = d[d.duration.between(lo, hi)].copy()
    return d[d.text.map(lambda t: len(words_of(t)) >= 4)]


def take(d, n):
    return d if len(d) <= n else d.iloc[np.sort(rng.choice(len(d), n, replace=False))]


def part(speaker):
    h = int(hashlib.sha1(f"{SEED}:{speaker}".encode()).hexdigest(), 16) % 100
    return "train" if h < 65 else "dev" if h < 80 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    S = 0.02 if a.smoke else 1.0
    N = lambda n: max(int(n * S), 20)

    raw = []
    for f in sorted(glob.glob(f"{RAW}/v*/Hindi/**/*.json", recursive=True)):
        j = json.load(open(f, encoding="utf-8"))
        rep = j.get("verification_report") or {}
        if j.get("scenario") not in ("Read", "Extempore") or rep.get("reading_prompt") or rep.get("book_read"):
            continue
        seg = sorted(j.get("verbatim") or [], key=lambda s: s["start"])
        if len({s.get("speaker_id") for s in seg}) != 1:
            continue
        # join neighbouring segments (their gaps included) into windows of at most 20 s, closed once past 8 s
        win = []
        for i, s in enumerate(seg):
            if win and s["end"] - win[0]["start"] > 20:
                raw.append((f, win, j)); win = []
            win.append(s)
            if win[-1]["end"] - win[0]["start"] >= 8 or i == len(seg) - 1:
                raw.append((f, win, j)); win = []
    raw_speakers = {j["speaker_id"] for _, _, j in raw}
    rows = [dict(source="iv_raw", lang="hi", style=j["scenario"], speaker=j["speaker_id"], split="x_raw",
                 text=" ".join(s["text"] for s in w), file=f[:-5] + ".wav", row=-1, start=w[0]["start"], end=w[-1]["end"],
                 duration=w[-1]["end"] - w[0]["start"], task=j.get("task_name")) for f, w, j in raw]
    r = usable(pd.DataFrame(rows))
    parts = [r.groupby(["style", "speaker"], group_keys=False).head(8)]
    parts[0] = pd.concat([take(g, N(1500)) for _, g in parts[0].groupby("style")])

    for lang, (low, cap, _) in LANGS.items():
        d = scan(f"indicvoices/{low}", ["verbatim", "duration", "speaker_id", "scenario", "task_name"])
        d = d.rename(columns={"verbatim": "text", "speaker_id": "speaker", "scenario": "style", "task_name": "task"})
        d = usable(d)
        d = d[~d.speaker.isin(raw_speakers)]
        n = d.pivot_table(index="speaker", columns="style", values="duration", aggfunc="size", fill_value=0)
        both = n.index[(n.Read >= 3) & (n.Extempore >= 3)]
        m = d[d.speaker.isin(both) & d["style"].isin(["Read", "Extempore"])]
        m = m.iloc[rng.permutation(len(m))].groupby(["speaker", "style"], group_keys=False).head(6)
        if a.smoke:
            m = m[m.speaker.isin(sorted(both)[:60])]
        m = m.assign(source="iv", lang=lang, split=m.speaker.map(part))
        conv = d[(d["style"] == "Conversation") & (d.speaker.map(part) == "test")]
        conv = take(conv.iloc[rng.permutation(len(conv))].groupby("speaker", group_keys=False).head(3), N(1500))
        parts += [m, conv.assign(source="iv", lang=lang, split="x_conv")]

        x = usable(scan(f"rasa/{cap}", ["text", "style", "duration"]))
        x = x[x["style"].isin(["CONV", "WIKI", "BOOK", "NEWS"])]
        x = pd.concat([take(x[x["style"] == "CONV"], N(1200)), take(x[x["style"] != "CONV"], N(1200))])
        parts.append(x.assign(source="rasa", lang=lang, split="x_rasa", speaker="rasa"))

        x = scan(f"vaani/audio/{cap}", ["transcript", "duration", "speakerID", "isTranscriptionAvailable"])
        x = x[x.isTranscriptionAvailable.astype(str).str.lower().isin(["yes", "true", "1"])]
        x = usable(x.rename(columns={"transcript": "text", "speakerID": "speaker"}).drop(columns="isTranscriptionAvailable"))
        x = take(x.iloc[rng.permutation(len(x))].groupby("speaker", group_keys=False).head(3), N(1200))
        parts.append(x.assign(source="vaani", lang=lang, style="Spontaneous", split="x_vaani"))

        x = usable(scan(f"kathbath/{low}", ["text", "duration", "speaker_id"]).rename(columns={"speaker_id": "speaker"}))
        x = take(x.iloc[rng.permutation(len(x))].groupby("speaker", group_keys=False).head(15), N(1200))
        parts.append(x.assign(source="kathbath", lang=lang, style="Read", split="x_kathbath"))

    man = pd.concat(parts, ignore_index=True)
    man["speed"] = 1.0
    # control: the same read test clips sped up, and extempore test clips slowed down
    extra = []
    for lang in LANGS:
        for style, speeds in (("Read", (1.25, 1.5)), ("Extempore", (0.8,))):
            base = take(man[(man.source == "iv") & (man.split == "test") & (man.lang == lang) & (man["style"] == style)], N(600))
            extra += [base.assign(split="x_speed", speed=s) for s in speeds]
    man = pd.concat([man] + extra, ignore_index=True)
    man["uid"] = np.arange(len(man))
    man = man[["uid", "source", "lang", "style", "speaker", "split", "text", "file", "row", "start", "end", "duration", "task", "speed"]]
    man["speaker"] = man.speaker.astype(str)
    man.to_parquet(a.out)
    print(man.groupby(["source", "lang", "split", "style", "speed"]).size().to_string())
    print("clips", len(man), "hours", round(man.duration.sum() / 3600, 1), "raw speakers held out", len(raw_speakers))
    iv = man[(man.source == "iv") & man.split.isin(["train", "dev", "test"])]
    print("speakers per split", iv.groupby(["lang", "split"]).speaker.nunique().to_dict())
    s = {k: set(g.speaker) for k, g in iv.groupby("split")}
    assert not (s["train"] & s["test"] or s["train"] & s["dev"] or s["dev"] & s["test"] or set(iv.speaker) & raw_speakers), "speaker leak"


if __name__ == "__main__":
    main()
