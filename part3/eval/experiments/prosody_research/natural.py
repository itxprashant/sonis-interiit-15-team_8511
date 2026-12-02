"""Where native speakers pause: word boundaries of natural read speech with their silences (training data for a pause rule).

    python -m eval.experiments.prosody_research.natural extract --lang ta hi --limit 1200 --out {out}  # in an allocation
    python -m eval.experiments.prosody_research.natural table <out>/natural_ta.jsonl                  # CPU: one row per boundary

Source: IndicTTS (IIT Madras; CC-BY-4.0 on the mirror used): studio recordings of one female and one male native
speaker per language, read from punctuated text. Independent of every synthesized clip of this study and of every
evaluation voice. Monolingual: it can say how long a native speaker pauses at a comma or a sentence end and how often
with no mark at all; it cannot say anything about pauses at a change of language.

``extract`` aligns the words with the same admitted aligner as the synthesized clips (the language's own MMS adapter)
and finds silences from the energy of the recording. ``table`` turns that into boundary rows with the features a
rule or a small model may use: the mark at the boundary, words and syllables since the last mark and until the next,
position in the utterance, and the speaker. Distances are counted from marks
only (never from where the speaker actually paused), so a feature never contains the answer.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import socket
import time
import unicodedata
from pathlib import Path

import numpy as np
from frontend.handoff import backend as B
from frontend.handoff.sidecar import MAJOR, split_marks

from eval.experiments.prosody_research import acoustics as A

ADAPTER = {"ta": "tam", "hi": "hin", "en": "eng"}
GENDER = {0: "female", 1: "male"}


def words_and_marks(text: str):
    """(words, marks): the spoken words of a punctuated monolingual sentence and the mark class after each word
    ("none" | "minor" | "major"; the last word's mark closes the utterance)."""
    words, marks, pending = [], [], ""
    for tok in unicodedata.normalize("NFC", text).split():
        lead, core, trail = split_marks(tok)
        if not core:
            pending += tok                                             # a dash or an ellipsis on its own
            continue
        if words:
            between = marks[-1] + pending + lead
            marks[-1] = "major" if set(between) & MAJOR else "minor" if between else "none"
        words.append(core)
        marks.append(trail)
        pending = ""
    if words:
        last = marks[-1] + pending
        marks[-1] = "major" if set(last) & MAJOR else "minor" if last else "none"
    return words, marks


def rows_of(directory, limit, min_words=6, max_seconds=20.0):
    """Up to ``limit`` utterances per speaker, taken evenly through the files (every k-th eligible row)."""
    import pyarrow.parquet as pq
    import soundfile as sf
    files = sorted(Path(directory).glob("*.parquet"))
    per_file = max(1, int(np.ceil(limit / max(len(files), 1))))
    taken = {g: 0 for g in GENDER.values()}
    for f in files:
        pf = pq.ParquetFile(f)
        got = {g: 0 for g in GENDER.values()}
        for rg in range(pf.num_row_groups):
            meta = pf.read_row_group(rg, columns=["text", "gender"]).to_pydict()
            want = []
            for i, (text, gender) in enumerate(zip(meta["text"], meta["gender"])):
                g = GENDER[int(gender)]
                if got[g] >= per_file or taken[g] >= limit or len(words_and_marks(text)[0]) < min_words:
                    continue
                want.append(i)
                got[g] += 1
                taken[g] += 1
            if not want:
                continue
            audio = pf.read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
            for i in want:
                wave, rate = sf.read(io.BytesIO(audio[i]["bytes"]), dtype="float32", always_2d=True)
                wave = wave.mean(axis=1)
                if wave.size / rate > max_seconds:
                    continue
                yield {"id": f"{f.stem}:{rg}:{i}", "text": meta["text"][i], "speaker": GENDER[int(meta["gender"][i])]}, wave, rate
        if all(v >= limit for v in taken.values()):
            return


def extract(a):
    import torch  # noqa: F401 - module or torch import kept as it was (side effects)
    import torchaudio  # noqa: F401 - module or torch import kept as it was (side effects)
    from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC

    from eval.experiments.prosody_research.job import (
        Ledger,  # noqa: F401 - module or torch import kept as it was (side effects)
        align_clip,  # noqa: F401 - module or torch import kept as it was (side effects)
        log,  # noqa: F401 - module or torch import kept as it was (side effects)
        write_json,  # noqa: F401 - module or torch import kept as it was (side effects)
    )
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    if not a.out.resolve().is_relative_to(Path(manifest["remote_workspace"]).resolve()):
        raise SystemExit("outputs must stay inside the study's own workspace")
    a.out.mkdir(parents=True, exist_ok=True)
    path = manifest["models"]["aligner"]
    vocabs = json.loads((Path(path) / "vocab.json").read_text(encoding="utf-8"))
    extractor = AutoFeatureExtractor.from_pretrained(path)
    model = Wav2Vec2ForCTC.from_pretrained(path, target_lang=ADAPTER[a.lang[0]], ignore_mismatched_sizes=True).to("cuda").eval()
    for n, lang in enumerate(a.lang):
        if n:
            model.load_adapter(ADAPTER[lang])
        if model.lm_head.out_features != len(vocabs[ADAPTER[lang]]):
            raise ValueError(f"adapter {lang}: head size differs from its vocabulary")
        extract_language(a, lang, manifest, model, extractor, vocabs[ADAPTER[lang]])


def extract_language(a, lang, manifest, model, extractor, vocab):
    import torch
    import torchaudio

    from eval.experiments.prosody_research.job import (
        Ledger,
        align_clip,
        log,
        write_json,
    )
    a = argparse.Namespace(lang=lang, limit=a.limit, out=a.out)
    ledger, started, failed = Ledger(a.out / f"natural_{a.lang}.jsonl"), time.monotonic(), 0
    for row, wave, rate in rows_of(manifest["data"]["natural"][a.lang], a.limit):
        if row["id"] in ledger.rows:
            continue
        words, marks = words_and_marks(row["text"])
        x = torch.from_numpy(wave)
        if rate != 16000:
            x = torchaudio.functional.resample(x, rate, 16000)
        inputs = extractor(x.numpy(), sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            logp = torch.log_softmax(model(inputs.input_values.to("cuda")).logits[0].float(), dim=-1).cpu().numpy()
        try:
            aligned = align_clip(words, logp, vocab)
        except ValueError as error:
            failed += 1
            ledger.add(dict(row, error=str(error)))
            continue
        ledger.add(dict(row, words=words, marks=marks, syllables=[B.syllables(w) for w in words], seconds=wave.size / rate,
                        silences=[list(s) for s in A.silences(wave, rate)], speech_level_db=round(A.speech_level(A.frame_db(wave, rate)), 2),
                        **aligned))
        if len(ledger.rows) % 200 == 0:
            log(stage="natural", lang=a.lang, done=len(ledger.rows))
    write_json(a.out / f"natural_{a.lang}.report.json", {"lang": a.lang, "source": manifest["data"]["natural"][a.lang], "utterances": len(ledger.rows),
                                                             "failed": failed, "limit_per_speaker": a.limit, "adapter": ADAPTER[a.lang],
                                                             "seconds": round(time.monotonic() - started, 1)})
    log(stage="natural", lang=a.lang, utterances=len(ledger.rows), failed=failed)


def boundary_rows(utterances, window="edges", low_confidence=0.05):
    """One row per word boundary of the aligned utterances, with the features available before any audio exists."""
    out = []
    for u in utterances:
        if u.get("error") or any(t is None for t in u["times"]):
            continue
        gaps = A.boundary_gaps([tuple(t) for t in u["times"]], [tuple(s) for s in u["silences"]], window=window)
        n = len(u["words"])
        since = 0
        since_syl = 0
        next_mark = [0] * n                                        # words until the next mark (or the end), from each boundary
        run = 0
        for i in range(n - 1, -1, -1):
            run = 0 if u["marks"][i] != "none" or i == n - 1 else run
            next_mark[i] = run
            run += 1
        for i in range(n - 1):
            since += 1
            since_syl += u["syllables"][i]
            sure = u["confidence"][i] >= low_confidence and u["confidence"][i + 1] >= low_confidence
            out.append({"utterance": u["id"], "speaker": u["speaker"], "index": i, "mark": u["marks"][i], "gap": round(gaps[i], 4),
                            "pause": gaps[i] >= A.PAUSE_S - 1e-6, "words_since": since, "syllables_since": since_syl,
                            "words_until": next_mark[i + 1] + 1, "words_left": n - i - 1, "position": round((i + 1) / n, 3), "words_total": n,
                            "syllables_left": sum(u["syllables"][i + 1:]), "left_syllables": u["syllables"][i], "right_syllables": u["syllables"][i + 1],
                            "sure": sure})
            if u["marks"][i] != "none":                            # only what is known before any audio: the marks
                since = since_syl = 0
    return out


def articulation_rate(u, between_words=True) -> float:
    """Syllables per second of one utterance with its edge silence and its pauses (150 ms and more) taken out.
    ``between_words``: only pauses between the first and the last aligned word count as pauses, as for a generated
    clip (``measure.clip_rows``); otherwise every silence that is not at an edge does."""
    sil, total = [tuple(x) for x in u["silences"]], u["seconds"]
    lead = sil[0][1] if sil and sil[0][0] == 0.0 else 0.0
    trail = total - sil[-1][0] if sil and sil[-1][1] >= total - 1e-6 else 0.0
    inner = [(s, e) for s, e in sil if s > 0.0 and e < total - 1e-6]
    times = u.get("times")
    if between_words and times and all(t is not None for t in times):
        inner = [(s, e) for s, e in inner if s >= times[0][0] and e <= times[-1][1]]
    paused = sum(e - s for s, e in inner if e - s >= A.PAUSE_S - 1e-6)
    return sum(u["syllables"]) / max(total - lead - trail - paused, 1e-6)


def rate_percentiles(utterances) -> dict:
    """Native articulation rate, per speaker and together: the 10th to 90th percentile over utterances."""
    import numpy as np
    out = {}
    for name, between in (("as_for_generated_clips", True), ("every_pause_out", False)):
        groups = {"all": utterances}
        for u in utterances:
            groups.setdefault(u["speaker"], []).append(u)
        out[name] = {g: dict(n=len(us), **{f"p{q}": round(float(np.percentile([articulation_rate(u, between) for u in us], q)), 2)
                                           for q in (10, 25, 50, 75, 90)}) for g, us in sorted(groups.items())}
    return out


def table(a):
    utterances = [json.loads(l) for l in Path(a.path).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = boundary_rows(utterances)
    dest = Path(a.path).with_suffix(".boundaries.jsonl")
    dest.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    summary = {}
    for mark in ("none", "minor", "major"):
        g = sorted(r["gap"] for r in rows if r["mark"] == mark and r["sure"])
        if g:
            paused = [x for x in g if x >= A.PAUSE_S - 1e-6]
            summary[mark] = {"n": len(g), "pause_share": round(len(paused) / len(g), 4), "median_gap_ms": round(1000 * g[len(g) // 2]),
                                 "median_pause_ms": round(1000 * paused[len(paused) // 2]) if paused else None}
    print(json.dumps({"utterances": len(utterances), "boundaries": len(rows), "by_mark": summary, "rates": rate_percentiles(utterances), "wrote": str(dest)},
                     indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--lang", required=True, nargs="+", choices=sorted(ADAPTER))
    e.add_argument("--limit", type=int, default=1500, help="utterances per speaker")
    e.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("table")
    t.add_argument("path", type=Path)
    a = p.parse_args()
    (extract if a.mode == "extract" else table)(a)


if __name__ == "__main__":
    main()
