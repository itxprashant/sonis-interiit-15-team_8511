"""Track P manifests: which native utterances are aligned, who is held out, who is reserved (plan section 6, P3).

    python -m eval.experiments.prosody_goal.p_manifest build --data <workdir/data> --mucs <extracted slr104> --out <dir> [--scale 1.0]

CPU only (reads the text columns of the parquet files, never the audio); on the cluster it runs inside a debug-queue job
(``cluster_p_align.sh``, ``MODE=manifest``), not on a login node. Writes

    <out>/<set>/shard_NNNN.jsonl     one row per utterance: id, corpus, lang, speaker, split, text, duration, src
    <out>/reserved_speakers.json     the three reserved pools per language (bench / router / pack) and their rule
    <out>/summary.json               per set and split: utterances, hours, speakers; what was left out and why

Deterministic (seed 4 through ``shared.rng.rng_for``): the same data gives the same shards, splits and pools.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from frontend.handoff import backend as B

from eval.experiments.prosody_goal import p_text as T
from shared.rng import rng_for

MIN_SECONDS, MAX_SECONDS, MIN_WORDS = 2.0, 20.0, 5
SHARD_SECONDS = 3600.0
SPLIT_SHARES = (("train", 0.8), ("dev", 0.9), ("test", 1.0))
POOLS = (("router", 6), ("bench", 6), ("pack", 4))                 # filled in this order, disjoint, per language
READ_SECONDS, READ_SNR_DB, FALLBACK_SECONDS = 20.0, 30.0, 40.0

# Four studio speakers per language is all Rasa and IndicTTS have (one woman and one man each), and they are the only
# punctuated speech. So they are pinned, not hashed: both genders train, one studio speaker is held out for dev and one
# for test (the marked boundaries of P5 are scored on a speaker never trained on).
PINNED = {f"{c}:{l}:{g}": s for l in ("hi", "ta") for (c, g), s in {("rasa", "F"): "train", ("rasa", "M"): "test",
                                                                   ("indictts", "M"): "train", ("indictts", "F"): "dev"}.items()}

# hours: cap of the set (x --scale); speaker_seconds: cap per speaker; stride: take every n-th parquet file;
# by_split: hours per pinned split instead of one cap. Sizing: P_DESIGN.md "Caps and throughput".
SETS = {
    "vaani_hi": {"corpus": "vaani", "lang": "hi", "path": "vaani/audio/Hindi", "hours": 24, "speaker_seconds": 300},
    "vaani_ta": {"corpus": "vaani", "lang": "ta", "path": "vaani/audio/Tamil", "hours": 20, "speaker_seconds": 300},
    "indicvoices_hi": {"corpus": "indicvoices", "lang": "hi", "path": "indicvoices/hindi", "hours": 12, "speaker_seconds": 150, "stride": 4},
    "indicvoices_ta": {"corpus": "indicvoices", "lang": "ta", "path": "indicvoices/tamil", "hours": 12, "speaker_seconds": 150, "stride": 4},
    "indicvoices_r_hi": {"corpus": "indicvoices_r", "lang": "hi", "path": "indicvoices_r/Hindi", "hours": 6, "speaker_seconds": 120},
    "indicvoices_r_ta": {"corpus": "indicvoices_r", "lang": "ta", "path": "indicvoices_r/Tamil", "hours": 6, "speaker_seconds": 120},
    "mucs_hi": {"corpus": "mucs", "lang": "hi", "path": None, "hours": 14, "speaker_seconds": 240},
    "rasa_hi": {"corpus": "rasa", "lang": "hi", "path": "rasa/Hindi", "by_split": {"train": 20, "dev": 3, "test": 4}},
    "rasa_ta": {"corpus": "rasa", "lang": "ta", "path": "rasa/Tamil", "by_split": {"train": 20, "dev": 3, "test": 4}},
    "indictts_hi": {"corpus": "indictts", "lang": "hi", "path": "indictts_hindi/data", "by_split": {"train": 8, "dev": 3, "test": 4}},
    "indictts_ta": {"corpus": "indictts", "lang": "ta", "path": "indictts_tamil/data", "by_split": {"train": 8, "dev": 3, "test": 4}},
    # filter check only (README P3: rated TTS clips); never in the default build, name them with --sets. "speaker" = the TTS system.
    "speecharena_hi": {"corpus": "speecharena", "lang": "hi", "path": "speecharenabench/hi", "hours": 3, "speaker_seconds": 1200, "check_only": True},
    "speecharena_ta": {"corpus": "speecharena", "lang": "ta", "path": "speecharenabench/ta", "hours": 3, "speaker_seconds": 1200, "check_only": True},
}


def qualified(set_name: str, utt_id: str) -> str:
    """``<set>/<id>``: ids are unique across sets only with the set in front (Rasa file names repeat, parquet stems do not carry the set)."""
    return utt_id if utt_id.startswith(set_name + "/") else f"{set_name}/{utt_id}"


def rank(*parts) -> float:
    return rng_for("pgoal_p", *map(str, parts)).random()


def split_of(speaker: str) -> str:
    """train / dev / test of a speaker: pinned for the studio speakers, else 80 / 10 / 10 by the speaker's hash."""
    if speaker in PINNED:
        return PINNED[speaker]
    x = rank("split", speaker)
    return next(name for name, upper in SPLIT_SHARES if x < upper)


# ------------------------------------------------------------------------------------------------------------ readers
def parquet_rows(directory, columns, stride=1):
    """(file, row group, row, dict) for every row, reading only ``columns`` that exist."""
    import pyarrow.parquet as pq
    for f in sorted(Path(directory).glob("*.parquet"))[::stride]:
        pf = pq.ParquetFile(f)
        have = [c for c in columns if c in pf.schema_arrow.names]
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=have).to_pydict()
            for i in range(pf.metadata.row_group(rg).num_rows):
                yield str(f), rg, i, {c: table[c][i] for c in have}


def _float(x):
    try:
        return float(str(x).replace("tensor(", "").rstrip(")"))
    except (TypeError, ValueError):
        return None


def _gender(x) -> str:
    return {"0": "F", "1": "M", "f": "F", "m": "M"}.get(str(x).strip().lower()[:1], "?")


def read_vaani(root, spec):
    cols = ["speakerID", "gender", "state", "district", "pincode", "stay(years)", "transcript", "duration"]
    for f, rg, i, r in parquet_rows(Path(root) / spec["path"], cols, spec.get("stride", 1)):
        if not (r.get("transcript") or "").strip():
            continue
        sid = (r.get("speakerID") or "").strip()
        if sid in ("", "NA", "None"):                                   # no id: everyone sharing these facts is one "speaker"
            sid = "NA:" + "|".join(str(r.get(k) or "") for k in ("state", "district", "pincode", "gender", "stay(years)"))
        # a speaker id is not reliable here (one id, many people): the split is by district, `group` is its key
        yield {"id": f"{Path(f).stem}:{rg}:{i}", "speaker": f"vaani:{sid}", "group": f"vaani:{r.get('state') or ''}:{r.get('district') or ''}",
                   "text": r["transcript"], "duration": _float(r.get("duration")), "gender": _gender(r.get("gender")), "district": r.get("district"), "src": {"kind": "parquet", "file": f, "row_group": rg, "row": i, "column": "audio"}}


def read_indicvoices(root, spec):
    restored = spec["corpus"] == "indicvoices_r"
    cols = ["unsanitized_verbatim", "verbatim", "text", "duration", "speaker_id", "scenario", "gender", "snr", "cer"]
    for f, rg, i, r in parquet_rows(Path(root) / spec["path"], cols, spec.get("stride", 1)):
        text = r.get("unsanitized_verbatim") or r.get("verbatim") or r.get("text") or ""
        if not text.strip() or not r.get("speaker_id"):
            continue
        yield {"id": f"{Path(f).stem}:{rg}:{i}", "speaker": f"iv:{r['speaker_id']}", "text": text, "duration": _float(r.get("duration")),
                   "gender": _gender(r.get("gender")), "scenario": r.get("scenario"), "snr": _float(r.get("snr")), "cer_given": _float(r.get("cer")),
                   "src": {"kind": "parquet", "file": f, "row_group": rg, "row": i, "column": "audio" if restored else "audio_filepath"}}


def read_rasa(root, spec):
    for f, rg, i, r in parquet_rows(Path(root) / spec["path"], ["filename", "text", "gender", "style", "duration"]):
        g = _gender(r.get("gender"))
        yield {"id": str(r.get("filename") or f"{Path(f).stem}:{rg}:{i}"), "speaker": f"rasa:{spec['lang']}:{g}", "text": r.get("text") or "",
                   "duration": _float(r.get("duration")), "gender": g, "style": r.get("style"), "src": {"kind": "parquet", "file": f, "row_group": rg, "row": i, "column": "audio"}}


def read_indictts(root, spec):
    """No duration column: estimated from the syllable count (5 a second) for the caps only; the job measures the real one."""
    for f, rg, i, r in parquet_rows(Path(root) / spec["path"], ["text", "gender"]):
        g, text = _gender(r.get("gender")), r.get("text") or ""
        est = sum(B.syllables(w) for w in text.split()) / 5.0
        yield {"id": f"{Path(f).stem}:{rg}:{i}", "speaker": f"indictts:{spec['lang']}:{g}", "text": text, "duration": round(est, 2), "duration_estimated": True,
                   "gender": g, "src": {"kind": "parquet", "file": f, "row_group": rg, "row": i, "column": "audio"}}


def read_mucs(mucs_dir, part):
    """One part ("train" | "test") of the extracted MUCS 2021 Hindi-English set (Kaldi layout: text, segments, utt2spk)."""
    base = Path(mucs_dir) / part
    tr = base / "transcripts"
    if not (tr / "text").exists():
        return
    def table(name):
        return dict(l.split(maxsplit=1) for l in (tr / name).read_text(encoding="utf-8").splitlines() if len(l.split(maxsplit=1)) == 2)
    text, spk = table("text"), table("utt2spk")
    for line in (tr / "segments").read_text(encoding="utf-8").splitlines():
        got = line.split()
        if len(got) != 4 or got[0] not in text:
            continue
        utt, rec, start, end = got[0], got[1], float(got[2]), float(got[3])
        yield {"id": utt, "speaker": f"mucs:{spk.get(utt, rec).strip()}", "text": text[utt].strip(), "duration": round(end - start, 3), "part": part,
                   "speaker_unverifiable": True,                       # a MUCS "speaker" is a tutorial: disjointness of speakers cannot be checked
                   "src": {"kind": "wav", "file": str(base / f"{rec}.wav"), "start": start, "end": end}}


def read_speecharena(root, spec):
    """SpeechArenaBench (pairwise TTS preferences): one row per rated clip, side a and side b of every comparison. ``sentence`` is
    the transcript; ``rating`` = mean of the six detailed ratings of that side (None when the comparison has none: skipped).
    No duration column: estimated from the syllables for the caps. The "speaker" is the TTS system (``model_a`` / ``model_b``)."""
    cols = ["sentence", "model_a", "model_b", "fine_grained_eval"]
    for f, rg, i, r in parquet_rows(Path(root) / spec["path"], cols, spec.get("stride", 1)):
        text = (r.get("sentence") or "").strip()
        fine = r.get("fine_grained_eval") or {}
        for side in ("a", "b"):
            ratings = [v for v in (fine.get(f"detailed_ratings_{side}") or {}).values() if v is not None]
            if not text or not ratings or not r.get(f"model_{side}"):
                continue
            yield {"id": f"{Path(f).stem}:{rg}:{i}:{side}", "speaker": f"arena:{r[f'model_{side}']}", "text": text, "rating": round(sum(ratings) / len(ratings), 3),
                       "duration": round(sum(B.syllables(w) for w in text.split()) / 5.0, 2), "duration_estimated": True, "gender": "?",
                       "src": {"kind": "parquet", "file": f, "row_group": rg, "row": i, "column": f"audio_{side}"}}


READERS = {"speecharena": read_speecharena, "vaani": read_vaani, "indicvoices": read_indicvoices, "indicvoices_r": read_indicvoices, "rasa": read_rasa, "indictts": read_indictts}


# ---------------------------------------------------------------------------------------------------------- selection
def eligible(row, corpus, lang) -> str | None:
    """None when the utterance can be aligned, else why not."""
    d = row.get("duration")
    if d is None or not MIN_SECONDS <= d <= MAX_SECONDS:
        return "duration outside 2-20 s"
    p = T.parse(corpus, lang, row["text"])
    if len(p["words"]) < MIN_WORDS:
        return "fewer than 5 words"
    if any(k == "digits" for k in p["protected"]):
        return "digits with no written reading"
    if p["flags"]["unintelligible"]:
        return "words the annotator could not hear"
    return None


def reserve_pools(rows, lang) -> dict:
    """Three disjoint pools of IndicVoices-R speakers for one language: ``router`` (6), ``bench`` (6), ``pack`` (4).
    A candidate has at least 20 s of read speech (utterances of 3-15 s, SNR column >= 30 dB); if fewer than 16 have,
    speakers with 40 s of any such speech fill the rest (marked ``scenario: any``). Candidates are ordered by the hash
    of their id; a pool takes read-speech candidates first, half women and half men while both are left."""
    stats = {}
    for r in rows:
        ok = r.get("duration") and 3.0 <= r["duration"] <= 15.0 and (r.get("snr") is None or r["snr"] >= READ_SNR_DB)
        s = stats.setdefault(r["speaker"], {"speaker": r["speaker"], "corpus": "indicvoices_r", "gender": r.get("gender", "?"), "read_seconds": 0.0,
                                                "clean_seconds": 0.0, "utterances": 0})
        s["utterances"] += 1
        if ok:
            s["clean_seconds"] += r["duration"]
            s["read_seconds"] += r["duration"] if str(r.get("scenario", "")).lower() == "read" else 0.0
    order = sorted(stats.values(), key=lambda s: rank("reserved", lang, s["speaker"]))
    read = [dict(s, scenario="read") for s in order if s["read_seconds"] >= READ_SECONDS]
    names = {s["speaker"] for s in read}
    rest = [dict(s, scenario="any") for s in order if s["speaker"] not in names and s["clean_seconds"] >= FALLBACK_SECONDS]
    pools, used = {}, set()
    for pool, size in POOLS:
        picked = []
        for source, balanced in ((read, True), (read, False), (rest, True), (rest, False)):   # read speech before gender balance
            for s in source:
                if len(picked) >= size:
                    break
                if s["speaker"] in used or (balanced and sum(x["gender"] == s["gender"] for x in picked) >= size // 2):
                    continue
                picked.append(dict(s, read_seconds=round(s["read_seconds"], 1), clean_seconds=round(s["clean_seconds"], 1)))
                used.add(s["speaker"])
        pools[pool] = picked
    return pools


def select(rows, spec, scale=1.0):
    """The utterances of one set that are aligned: per speaker in hash order up to its seconds cap, speakers in hash
    order until the set's hours cap (or each pinned split's cap) is reached. The split of a row is its ``group`` key
    (Vaani: state and district) when it has one, else its speaker."""
    by_speaker = {}
    for r in rows:
        by_speaker.setdefault(r["speaker"], []).append(r)
    out, total, per_split = [], 0.0, {}
    for speaker in sorted(by_speaker, key=lambda s: rank("speaker", s)):
        cap, took = spec.get("speaker_seconds"), 0.0
        for r in sorted(by_speaker[speaker], key=lambda r: rank("utt", r["id"])):
            split = split_of(r.get("group", speaker))
            room = spec["by_split"].get(split, 0) * 3600 * scale - per_split.get(split, 0.0) if "by_split" in spec else spec["hours"] * 3600 * scale - total
            if r["duration"] > room or (cap is not None and took + r["duration"] > cap):
                continue
            out.append(dict(r, split=split))
            took += r["duration"]
            total += r["duration"]
            per_split[split] = per_split.get(split, 0.0) + r["duration"]
        if "by_split" not in spec and total >= spec["hours"] * 3600 * scale - MIN_SECONDS:
            break
    return out


def shards(rows):
    """Rows in reading order (file, row group, row), cut every ``SHARD_SECONDS`` of audio."""
    rows = sorted(rows, key=lambda r: (r["src"]["file"], r["src"].get("row_group", 0), r["src"].get("row", r["src"].get("start", 0))))
    out, cur, seconds = [], [], 0.0
    for r in rows:
        if cur and seconds + r["duration"] > SHARD_SECONDS:
            out.append(cur)
            cur, seconds = [], 0.0
        cur.append(r)
        seconds += r["duration"]
    return out + ([cur] if cur else [])


def tally(rows) -> dict:
    out = {}
    for split in ("train", "dev", "test"):
        mine = [r for r in rows if r["split"] == split]
        out[split] = {"utterances": len(mine), "hours": round(sum(r["duration"] for r in mine) / 3600, 2), "speakers": len({r["speaker"] for r in mine})}
    return out


def build(a):
    a.out.mkdir(parents=True, exist_ok=True)
    wanted = set(a.sets.split(",")) if a.sets else {n for n, spec in SETS.items() if not spec.get("check_only")}
    langs = sorted({SETS[n]["lang"] for n in wanted})
    pinned = dict(PINNED)
    for item in a.pin or []:                                              # e.g. --pin rasa:hi:M=router
        key, value = item.rsplit("=", 1)
        pinned[key] = value
    PINNED.clear()
    PINNED.update({k: v for k, v in pinned.items() if v in ("train", "dev", "test")})
    reserved = {"seed": 4, "rule": reserve_pools.__doc__.strip(), "mucs_rule": "every speaker of the MUCS 2021 test archive is in `bench` (hi); "
                    "a train-archive speaker with the same id is dropped from P",
                    "scope": "in no Track P split; the L3 fine-tune pool and the natural-frames fit must drop `all` by the same speaker keys", "pools": {l: {p: [] for p, _ in POOLS} for l in ("hi", "ta")}}
    for key, value in pinned.items():
        if value not in ("train", "dev", "test"):
            reserved["pools"][key.split(":")[1]][value].append({"speaker": key, "corpus": key.split(":")[0], "gender": key.split(":")[2], "scenario": "read",
                                                                    "pinned": True})
    cache = {}

    def load(name):
        if name not in cache:
            spec = SETS[name]
            if spec["corpus"] == "mucs":
                got = [dict(r, corpus="mucs", lang="hi") for part in ("train", "test") for r in read_mucs(a.mucs, part)] if a.mucs else []
            else:
                got = [dict(r, corpus=spec["corpus"], lang=spec["lang"]) for r in READERS[spec["corpus"]](a.data, spec)]
            cache[name] = [dict(r, id=qualified(name, r["id"])) for r in got]          # ids are set-qualified everywhere
        return cache[name]

    for lang in langs:                                                    # the pools come first, from IndicVoices-R whatever --sets says
        for pool, picked in reserve_pools(load(f"indicvoices_r_{lang}"), lang).items():
            reserved["pools"][lang][pool] += picked
        empty = [p for p, got in reserved["pools"][lang].items() if not got and p != "bench"]
        if empty or not reserved["pools"][lang]["bench"] and not (lang == "hi" and "mucs_hi" in wanted):
            raise SystemExit(f"reserved pools {empty or ['bench']} of {lang} are empty: IndicVoices-R has too few eligible speakers under {a.data}")
    if "mucs_hi" in wanted:
        test = sorted({r["speaker"] for r in load("mucs_hi") if r.get("part") == "test"})
        reserved["pools"]["hi"]["bench"] += [{"speaker": s, "corpus": "mucs", "scenario": "mucs test archive", "gender": "?"} for s in test]
    out_of_p = {s["speaker"] for pools in reserved["pools"].values() for group in pools.values() for s in group}
    reserved["all"] = sorted(out_of_p)
    summary = {"scale": a.scale, "sets": {}, "reserved": {l: {p: len(v) for p, v in pools.items()} for l, pools in reserved["pools"].items()}}
    for name in sorted(wanted):
        spec, rows, dropped = SETS[name], [], {}
        for r in load(name):
            why = "reserved speaker" if r["speaker"] in out_of_p else eligible(r, spec["corpus"], spec["lang"])
            if why:
                dropped[why] = dropped.get(why, 0) + 1
            else:
                rows.append(r)
        chosen = select(rows, spec, a.scale)
        folder = a.out / name
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("shard_*.jsonl"):
            old.unlink()
        parts = shards(chosen)
        for k, part in enumerate(parts):
            (folder / f"shard_{k:04d}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in part), encoding="utf-8")
        summary["sets"][name] = {"read": len(cache[name]), "eligible": len(rows), "eligible_hours": round(sum(r["duration"] for r in rows) / 3600, 1),
                                     "eligible_speakers": len({r["speaker"] for r in rows}), "dropped": dropped, "shards": len(parts),
                                     "hours": round(sum(r["duration"] for r in chosen) / 3600, 2), "splits": tally(chosen)}
        print(json.dumps({name: summary["sets"][name]}, ensure_ascii=False), flush=True)
    summary["total_hours"] = round(sum(s["hours"] for s in summary["sets"].values()), 1)
    for path, obj in ((a.out / "reserved_speakers.json", reserved), (a.out / "summary.json", summary)):
        path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"total_hours": summary["total_hours"], "reserved": summary["reserved"], "out": str(a.out)}), flush=True)

# ------------------------------------------------------------------------------------- reserved-speaker builders (E1 / packs)
# ``bench`` (E1 native stratum), ``pack`` (listening packs), ``router`` (voice prompts): manifests of ONLY those reserved speakers,
# in the normal row schema so ``p_align run`` takes them unchanged. ``build`` is not touched.
RESERVED_FILE = Path(__file__).with_name("reserved_speakers.json")
BENCH_SECONDS, BENCH_WORDS, BENCH_PER_SET = (4.0, 15.0), 8, 150
PACK_SPEAKERS, PACK_PER_SPEAKER = 4, 20
ROUTER_TOTAL, ROUTER_UTT = (15.0, 25.0), (3.0, 20.0)        # a prompt: 15-25 s in all (aim 20); one utterance is at most 20 s (p_align's cap)
ROUTER_AIM, ROUTER_GAP_S, ROUTER_SHORT_MIN = 20.0, 0.3, 10.0  # stop adding at 20 s; 0.3 s of silence between utterances (the study's prompts); shortest prompt kept


def usable(row, corpus, lang, seconds, min_words) -> str | None:
    """None when the utterance is in ``seconds`` (lo, hi), has ``min_words`` words and no digits or unheard words, else why not."""
    d = row.get("duration")
    if d is None or not seconds[0] <= d <= seconds[1]:
        return f"duration outside {seconds[0]:g}-{seconds[1]:g} s"
    p = T.parse(corpus, lang, row["text"])
    if len(p["words"]) < min_words:
        return f"fewer than {min_words} words"
    if any(k == "digits" for k in p["protected"]):
        return "digits with no written reading"
    if p["flags"]["unintelligible"]:
        return "words the annotator could not hear"
    return None


def spread(rows, n, label) -> list[dict]:
    """Up to ``n`` rows spread evenly over the speakers: round robin over speakers (hash order), each speaker's rows in hash order."""
    by_speaker = {}
    for r in sorted(rows, key=lambda r: rank(label, "utt", r["id"])):
        by_speaker.setdefault(r["speaker"], []).append(r)
    queues = [by_speaker[s] for s in sorted(by_speaker, key=lambda s: rank(label, "speaker", s))]
    out = []
    for k in range(max((len(q) for q in queues), default=0)):
        for q in queues:
            if k < len(q) and len(out) < n:
                out.append(q[k])
    return out


def reserved_pool(reserved, lang, pool, corpus) -> list[dict]:
    return [s for s in reserved["pools"][lang][pool] if s["corpus"] == corpus]


def router_prompt(rows, scenario) -> dict | None:
    """The voice prompt of one speaker (relaxed 27 Nov: the first rule wanted consecutive utterances of one row group and left 3 of 6
    speakers without a prompt). Clean read utterances of the speaker from any row group or file, taken in the hash order (``rank("router", id)``)
    and joined with 0.3 s of silence (the study's prompts are enrollment + 0.3 s + clips). An utterance is added when the prompt stays within
    25 s; adding stops at 20 s. Under 15 s with everything usable taken: the prompt is kept when it is at least 10 s (``short``: True), else None."""
    clean = [r for r in rows if r.get("duration") and ROUTER_UTT[0] <= r["duration"] <= ROUTER_UTT[1] and (r.get("snr") is None or r["snr"] >= READ_SNR_DB)
             and (scenario != "read" or str(r.get("scenario", "")).lower() == "read")
             and (not r.get("corpus") or eligible(r, r["corpus"], r["lang"]) is None)]          # p_align would drop the rest (digits, < 5 words)
    chosen, total = [], 0.0
    for r in sorted(clean, key=lambda r: rank("router", r["id"])):
        add = r["duration"] + (ROUTER_GAP_S if chosen else 0.0)
        if total + add > ROUTER_TOTAL[1]:
            continue
        chosen.append(r)
        total += add
        if total >= ROUTER_AIM:
            break
    if total < ROUTER_SHORT_MIN:
        return None
    return {"rows": chosen, "seconds": round(total, 2), "short": total < ROUTER_TOTAL[0]}


def reserved_manifest(a):
    """``bench`` / ``pack`` / ``router``: write ``<out>/<kind>_<set>/shard_0000.jsonl`` (ids ``<kind>_<set>/<id>``), ``summary.json`` and,
    for ``router``, ``router_prompts.json`` (per speaker: the record ids, transcripts, seconds)."""
    kind = a.mode
    reserved = json.loads(Path(a.reserved).read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    sources = [(f"indicvoices_r_{l}", "indicvoices_r", l) for l in ("hi", "ta")]
    if kind == "bench":
        sources.append(("mucs_hi", "mucs", "hi"))
    summary, prompts = {}, {}
    for name, corpus, lang in sources:
        pool = reserved_pool(reserved, lang, kind, corpus)
        if kind == "pack":
            pool = pool[:PACK_SPEAKERS]
        wanted = {s["speaker"]: s for s in pool}
        if corpus == "mucs":
            if not a.mucs:
                raise SystemExit("--mucs is needed for the MUCS test-archive bench speakers")
            got = list(read_mucs(a.mucs, "test"))
        else:
            got = list(READERS[corpus](a.data, SETS[name]))
        mine = [dict(r, corpus=corpus, lang=lang) for r in got if r["speaker"] in wanted]
        dropped, ok = {}, []
        for r in mine:
            if kind == "router":
                why = None
            else:
                why = usable(r, corpus, lang, BENCH_SECONDS, BENCH_WORDS)
            if why:
                dropped[why] = dropped.get(why, 0) + 1
            else:
                ok.append(r)
        if kind == "router":
            chosen = []
            for s in pool:
                rows = [r for r in mine if r["speaker"] == s["speaker"]]
                got_prompt = router_prompt(rows, s.get("scenario"))
                prompts.setdefault(lang, {})[s["speaker"]] = None if got_prompt is None else {
                    "gender": s.get("gender"), "seconds": got_prompt["seconds"], "short": got_prompt["short"], "ids": [f"{kind}_{name}/{r['id']}" for r in got_prompt["rows"]],
                    "transcripts": [r["text"] for r in got_prompt["rows"]]}
                chosen += [] if got_prompt is None else got_prompt["rows"]
        elif kind == "pack":
            chosen = [r for s in sorted(wanted, key=lambda s: rank("pack", "speaker", s)) for r in spread([x for x in ok if x["speaker"] == s], PACK_PER_SPEAKER, "pack")]
        else:
            chosen = spread(ok, BENCH_PER_SET, "bench")
        folder = a.out / f"{kind}_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("shard_*.jsonl"):
            old.unlink()
        rows = [dict(r, id=qualified(f"{kind}_{name}", r["id"]), split=kind) for r in chosen]
        rows.sort(key=lambda r: (r["src"]["file"], r["src"].get("row_group", 0), r["src"].get("row", r["src"].get("start", 0))))
        if rows:
            (folder / "shard_0000.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        summary[f"{kind}_{name}"] = {"pool_speakers": len(pool), "read": len(mine), "usable": len(ok), "dropped": dropped, "utterances": len(rows),
                                         "speakers": len({r["speaker"] for r in rows}), "seconds": round(sum(r["duration"] for r in rows), 1),
                                         "per_speaker": {s: sum(r["speaker"] == s for r in rows) for s in sorted({r["speaker"] for r in rows})}}
        print(json.dumps({f"{kind}_{name}": summary[f"{kind}_{name}"]}, ensure_ascii=False), flush=True)
    files = {"summary.json": summary}
    if kind == "router":
        files["router_prompts.json"] = prompts
    for fname, obj in files.items():
        (a.out / fname).write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", type=Path, required=True, help="the shared data folder (vaani/, indicvoices/, rasa/, ...)")
    b.add_argument("--mucs", type=Path, help="folder holding the extracted MUCS archives (train/, test/)")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--scale", type=float, default=1.0, help="multiplies every hours cap")
    b.add_argument("--sets", help="comma-separated set names (default: all)")
    b.add_argument("--pin", action="append", help="<speaker key>=<train|dev|test|bench|router|pack> for a studio speaker, e.g. rasa:hi:M=router")
    for kind, text in (("bench", "E1 native clean clips: bench-pool speakers only"), ("pack", "listening packs: 4 pack speakers per language"),
                       ("router", "voice prompts: ~20 s of consecutive clean read speech per router speaker")):
        r = sub.add_parser(kind, help=text)
        r.add_argument("--data", type=Path, required=True)
        r.add_argument("--mucs", type=Path, help="extracted MUCS archives (bench: the test archive speakers, hi)")
        r.add_argument("--out", type=Path, required=True)
        r.add_argument("--reserved", type=Path, default=RESERVED_FILE, help="reserved_speakers.json (default: the committed one)")
    a = p.parse_args()
    build(a) if a.mode == "build" else reserved_manifest(a)


if __name__ == "__main__":
    main()
