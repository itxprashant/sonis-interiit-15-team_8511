"""Prepare unique, disjoint targets and neutral registers for the larger F0 run."""

import argparse
import hashlib
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from semantic_pitch import EMOTIONS, ROOT, SEED, SOURCE, read, write


TRAIN_SIZE = 10_000


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(ch for ch in text if not unicodedata.category(ch).startswith("P")).split())


def hash_order(value):
    return hashlib.sha256(f"{SEED}/{value}".encode()).hexdigest()


def attach_references(rows, n=2):
    groups = defaultdict(list)
    for row in rows:
        groups[row["spk"]].append(row)
    out = []
    for group in groups.values():
        refs = sorted((r for r in group if r["emotion"] == "neutral"),
                      key=lambda r: hash_order(r["id"]))[:n]
        if not refs:
            continue
        reserved = {ref["id"] for ref in refs}
        out.extend(dict(row, ref_ids=sorted(reserved), ref_rows=refs) for row in group if row["id"] not in reserved)
    return out


def english_acted():
    from data import TEXT

    all_rows = {}
    for folder in ("crema", "crema_af"):
        for r in read(ROOT / f"t1_bench/runs/emo_cr/{folder}/manifest.json"):
            if r["ver"] == "orig" and r["emo"] in EMOTIONS and r["sent"] in TEXT and Path(r["path"]).is_file():
                all_rows[r["id"]] = dict(id=r["id"], spk=r["spk"], lang="en", corpus="crema",
                                         emotion=r["emo"], text=TEXT[r["sent"]], path=r["path"])
    speakers = sorted({r["spk"] for r in all_rows.values()}, key=hash_order)
    prior_lock = {r["spk"] for r in read(SOURCE / "lock.json")}
    extra_lock = [s for s in speakers if s not in prior_lock][:4]
    test_speakers = set(extra_lock) | prior_lock
    dev_speakers = set([s for s in speakers if s not in test_speakers][:8])
    held_text = {normalize(t) for t in read(SOURCE / "planner_split.json")["held_text"]}
    train, dev, test = [], [], []
    for row in attach_references(all_rows.values()):
        if row["spk"] in test_speakers:
            test.append(row)
        elif row["spk"] in dev_speakers:
            dev.append(row)
        elif normalize(row["text"]) not in held_text:
            train.append(row)
    return train, dev, test, held_text


def parquet_rows(files, corpus, lang):
    import pyarrow.parquet as pq

    for file in files:
        src = pq.ParquetFile(file)
        fields = set(src.schema_arrow.names)
        text = "text_normalized" if "text_normalized" in fields else "text"
        speaker = "speaker_id"
        audio = next((name for name in ("audio", "audio_filepath") if name in fields), None)
        if audio is None or not {text, speaker} <= fields:
            raise ValueError(f"Unexpected schema for {file}: {sorted(fields)}")
        ident = "id_" if "id_" in fields else None
        cols = [text, speaker] + ([ident] if ident else []) + (["duration"] if "duration" in fields else [])
        for i, r in enumerate(src.read(columns=cols).to_pylist()):
            string = (r[text] or "").strip()
            if r[speaker] is None or not 4 <= len(string.split()) <= 19 or len(string) > 150:
                continue
            if r.get("duration") is not None and not 2 <= float(r["duration"]) <= 8:
                continue
            key = str(r[ident]) if ident else f"{file.stem}/{i}"
            yield dict(id=f"{corpus}/{key}", spk=f"{corpus}/{r[speaker]}", lang=lang, corpus=corpus,
                       emotion="neutral", text=string, file=str(file), index=i, column=audio)


def choose_unique(rows, count, excluded=None, max_per_voice=55):
    seen_text, out, voices = set(excluded or ()), [], Counter()
    for row in sorted(rows, key=lambda row: hash_order(row["id"])):
        key = normalize(row["text"])
        if not key or key in seen_text or voices[row["spk"]] >= max_per_voice:
            continue
        seen_text.add(key)
        voices[row["spk"]] += 1
        out.append(row)
        if len(out) == count:
            return out
    raise ValueError(f"Need {count} unique text targets; found only {len(out)}")


def english_read(train_acted, dev_acted, test_acted, held, extra_reserve=(), train_count=None):
    """train_count: number of read-speech training clips (default fills the 10,000-clip English set)."""
    base = ROOT / "data/libritts_r/data"
    reserve = {normalize(r["text"]) for r in train_acted + dev_acted + test_acted} | held | set(extra_reserve)
    dev = choose_unique(attach_references(list(parquet_rows(sorted((base / "dev.clean").glob("*.parquet")),
                                                              "libri", "en"))), 192, reserve, 12)
    reserve.update(normalize(r["text"]) for r in dev)
    test = choose_unique(attach_references(list(parquet_rows(sorted((base / "test.clean").glob("*.parquet")),
                                                               "libri", "en"))), 360, reserve, 14)
    reserve.update(normalize(r["text"]) for r in test)
    files = sorted((base / "train.clean.100").glob("*.parquet"))
    train = choose_unique(attach_references(list(parquet_rows(files, "libri", "en"))),
                          train_count if train_count is not None else TRAIN_SIZE - len(train_acted), reserve)
    if {r["spk"] for r in train} & {r["spk"] for r in dev + test}:
        raise ValueError("LibriTTS speaker split overlap")
    return train, dev, test


def hindi_expressive():
    import pyarrow.parquet as pq

    paths = sorted((ROOT / "data/rasa/Hindi").glob("*.parquet"))
    text = {}
    for path in paths:
        for row in pq.read_table(path, columns=["filename", "text", "duration"]).to_pylist():
            if row["text"] and row["duration"] and 2.5 <= float(row["duration"]) <= 8:
                text[Path(row["filename"]).stem] = row["text"].strip()
    seen, pool = set(), []
    for r in read(ROOT / "t1_bench/runs/emo_cr/rasa/manifest.json"):
        name = Path(r["path"]).stem
        if (r["lang"] == "hi" and r["ver"] == "orig" and r["emo"] in EMOTIONS
                and name in text and r["path"] not in seen and Path(r["path"]).is_file()):
            seen.add(r["path"])
            pool.append(dict(id=r["id"], spk=r["spk"], lang="hi", corpus="rasa",
                             text=text[name], emotion=r["emo"], path=r["path"]))
    cells = defaultdict(lambda: ([], []))
    for r in attach_references(pool):
        bucket = int(hash_order(normalize(r["text"]))[:8], 16) % 5
        cells[r["spk"], r["emotion"]][bucket == 0].append(r)
    n_train = min(100, *(len(a) for a, _ in cells.values()))
    n_test = min(36, *(len(b) for _, b in cells.values()))
    if not (len(cells) == 6 and n_train >= 65 and n_test >= 18):
        raise ValueError(f"Insufficient Hindi corpus coverage: {n_train} train, {n_test} test per cell")
    train, test = [], []
    for left, right in cells.values():
        train += sorted(left, key=lambda r: hash_order(r["id"]))[:n_train]
        test += sorted(right, key=lambda r: hash_order(r["id"]))[:n_test]
    if {normalize(r["text"]) for r in train} & {normalize(r["text"]) for r in test}:
        raise ValueError("Hindi transcript split overlap")
    return train, test


def materialize(work, splits, pitch_manifest="pitch_inputs.json"):
    import io

    import pyarrow.parquet as pq
    import soundfile as sf

    records = {}
    for rows in splits.values():
        for row in rows:
            records[row["id"]] = row
            records.update({r["id"]: r for r in row["ref_rows"]})
    parquet = defaultdict(list)
    for row in records.values():
        if "path" not in row:
            out = work / "audio" / (hash_order(row["id"]) + ".flac")
            row["path"] = str(out)
            if not out.exists():
                parquet[row["file"], row["column"]].append(row)
    (work / "audio").mkdir(exist_ok=True)
    for k, ((file, column), rows) in enumerate(sorted(parquet.items()), start=1):
        pf = pq.ParquetFile(file)
        rows.sort(key=lambda row: row["index"])
        i, start = 0, 0
        for rg in range(pf.num_row_groups):
            end = start + pf.metadata.row_group(rg).num_rows
            if i < len(rows) and rows[i]["index"] < end:
                audio = pf.read_row_group(rg, columns=[column]).column(0)
                while i < len(rows) and rows[i]["index"] < end:
                    r = rows[i]
                    cell = audio[r["index"] - start].as_py()
                    blob = cell["bytes"] if isinstance(cell, dict) else cell
                    if blob is None:
                        raise ValueError(f"Missing parquet audio for {r['id']}")
                    wave, rate = sf.read(io.BytesIO(blob), dtype="float32")
                    dst = Path(r["path"])
                    temp = dst.with_suffix(".tmp.flac")
                    sf.write(temp, wave, rate)
                    temp.replace(dst)
                    i += 1
            start = end
        if i != len(rows):
            raise ValueError(f"Incomplete audio shard {file}")
        if k % 4 == 0 or k == len(parquet):
            print(f"Materialized {k}/{len(parquet)} parquet shards", flush=True)
    for name, rows in splits.items():
        write(work / f"{name}.json", [dict({k: r[k] for k in ("id", "text", "spk", "lang", "corpus", "path", "emotion")},
                                          refs=[records[i]["path"] for i in r["ref_ids"]]) for r in rows])
    files = sorted({r["path"] for r in records.values()})
    write(work / pitch_manifest, files)


def prep(work):
    work.mkdir(parents=True, exist_ok=True)
    acted, dev, test, held = english_acted()
    lit_train, lit_dev, lit_test = english_read(acted, dev, test, held)
    hindi_train, hindi_test = hindi_expressive()
    hindi_read_pool = list(parquet_rows(sorted((ROOT / "data/kathbath/hindi").glob("*.parquet"))[:5],
                                      "kathbath", "hi"))
    hindi_read = choose_unique(attach_references(hindi_read_pool), 240,
                               {normalize(r["text"]) for r in hindi_train + hindi_test}, 12)
    parts = {"en_train": acted + lit_train, "en_dev": dev + lit_dev, "en_acted": test,
             "en_unseen_text": [r for r in test if normalize(r["text"]) in held],
             "en_read": lit_test, "hi_train": hindi_train, "hi_acted": hindi_test, "hi_read": hindi_read}
    if len({r["id"] for r in parts["en_train"]}) != TRAIN_SIZE:
        raise ValueError("Expected 10,000 distinct English training clip IDs")
    print({name: dict(Counter(r["corpus"] for r in rows)) for name, rows in parts.items()}, flush=True)
    materialize(work, parts)


def reserve(work):
    base = ROOT / "data/libritts_r/data/train.clean.100"
    used = {normalize(r["text"]) for name in ("en_train", "en_dev", "en_acted", "en_read")
            for r in read(work / f"{name}.json")}
    rows = choose_unique(attach_references(list(parquet_rows(sorted(base.glob("*.parquet")), "libri", "en"))),
                         320, used)
    materialize(work, {"en_reserve": rows}, pitch_manifest="pitch_reserve_inputs.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--reserve", action="store_true")
    config = p.parse_args()
    (reserve if config.reserve else prep)(config.work)
