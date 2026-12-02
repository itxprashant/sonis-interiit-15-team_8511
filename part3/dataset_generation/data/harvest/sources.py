"""Turn downloaded dumps into candidate dicts. Official test splits are never read."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from dataset_generation.data.harvest.const import (
    LICENCE,
    NAAMAPADAM_PARSE_N,
    PARSED,
    RAW,
)
from dataset_generation.data.harvest.download import extract_tar_matching
from dataset_generation.data.harvest.text import (
    collapse_ws,
    has_nsw_signal,
    latin_register,
    nfc,
    script_of,
    word_count_ok,
)
from shared.rng import rng_for, seeded_take

_TEXT_KEYS = (
    "text",
    "raw_text",
    "normalized_text",
    "utt",
    "utterance",
    "sentence",
    "Sentences",
    "content",
    "message",
    "request",
    "comment",
    "transcript",
    "input",
    "query",
    "native_script_codemixed",
    "romanized_casual",
)


def _cand(
    source: str,
    loc_id: str,
    text: str,
    matrix: str,
    sub: str,
    extra: dict | None = None,
    *,
    require_nsw: bool = True,
) -> dict | None:
    t = collapse_ws(nfc(text or ""))
    if not t or not word_count_ok(t):
        return None
    if require_nsw and not has_nsw_signal(t):
        return None
    row = {
        "id": f"{source}/{loc_id}",
        "text": t,
        "source": source,
        "licence": LICENCE.get(source, "check"),
        "matrix_lang": matrix,
        "sub": sub,
        "has_inject": False,
    }
    if extra:
        row.update(extra)
    return row


def _pick_text(obj: dict) -> str:
    for k in _TEXT_KEYS:
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return v
    tokens = obj.get("tokens") or obj.get("words") or obj.get("ner_tokens")
    if isinstance(tokens, list) and tokens:
        return " ".join(str(x) for x in tokens)
    return ""


def _hiner_labels() -> list[str]:
    fp = RAW / "hiner" / "labels_list.txt"
    if not fp.is_file():
        return []
    return [ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _iter_json(path: Path):
    raw = path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return
    if raw.lstrip().startswith("["):
        data = json.loads(raw)
        for i, obj in enumerate(data):
            yield i, obj
        return
    for i, line in enumerate(raw.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            yield i, json.loads(line)
        except json.JSONDecodeError:
            continue


def _iter_csv(path: Path):
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        sample = f.read(8192)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(f, dialect=dialect)
        for i, row in enumerate(reader):
            yield i, {k: (v if v is not None else "") for k, v in row.items()}


def parse_cucom() -> list[dict]:
    files = sorted((RAW / "cucom").rglob("*.jsonl"))
    out: list[dict] = []
    for fp in files:
        if "ecommerce" in str(fp).lower():
            continue
        for i, obj in _iter_json(fp):
            if not isinstance(obj, dict):
                continue
            cid = str(obj.get("id") or f"row{i:07d}")
            turns = obj.get("turns") or obj.get("messages") or []
            if not isinstance(turns, list):
                continue
            a_i = 0
            for turn in turns:
                if not isinstance(turn, dict):
                    continue
                if str(turn.get("role") or "").lower() not in {"assistant", "agent", "bot"}:
                    continue
                text = turn.get("content") or turn.get("text") or ""
                sc = script_of(text)
                if sc == "deva":
                    sub, matrix = "deva", "hi"
                elif sc == "mixed-deva-latin":
                    sub, matrix = "hinglish", "hi"
                elif sc == "latin":
                    reg = latin_register(text)
                    sub = {"en": "en", "hinglish": "hinglish", "roman": "roman"}[reg]
                    matrix = "en" if reg == "en" else "hi"
                else:
                    sub, matrix = "hinglish", "hi"
                row = _cand("cucom", f"{cid}/a{a_i:02d}", text, matrix, sub)
                a_i += 1
                if row:
                    out.append(row)
    return out


def parse_massive() -> list[dict]:
    tar = RAW / "massive" / "amazon-massive-dataset-1.1.tar.gz"
    dest = RAW / "massive" / "jsonl"
    if tar.is_file() and not any(dest.glob("*.jsonl")):
        extract_tar_matching(
            tar,
            dest,
            lambda n: n.endswith(("en-US.jsonl", "hi-IN.jsonl", "ta-IN.jsonl")),
        )
    matrix = {"en-US": "en", "hi-IN": "hi", "ta-IN": "ta"}
    out: list[dict] = []
    for fp in sorted(dest.glob("*.jsonl")):
        loc = fp.stem
        if loc not in matrix:
            continue
        for i, obj in _iter_json(fp):
            if not isinstance(obj, dict):
                continue
            part = str(obj.get("partition") or obj.get("split") or "").lower()
            if part and part != "train":
                continue
            text = obj.get("utt") or obj.get("annot_utt") or ""
            uid = str(obj.get("id") or f"{i:07d}")
            row = _cand("massive", f"{loc}/{uid}", text, matrix[loc], loc, require_nsw=False)
            if row:
                out.append(row)
    return out


def parse_setu() -> list[dict]:
    fp = RAW / "setu" / "setu_6000.jsonl"
    if not fp.is_file():
        return []
    out: list[dict] = []
    for i, obj in _iter_json(fp):
        if not isinstance(obj, dict):
            continue
        uid = str(obj.get("id") or i)
        # File is unsplit; ids 000001–004800 are the published train 4800.
        try:
            n = int(str(uid).rsplit("-", 1)[-1])
        except ValueError:
            n = i + 1
        if n > 4800:
            continue
        text = _pick_text(obj)
        row = _cand("setu", f"train/{uid}", text, "hi", "train")
        if row:
            out.append(row)
    return out


def parse_civicdex() -> list[dict]:
    out: list[dict] = []
    for fp in sorted((RAW / "civicdex").glob("*.csv")):
        for i, obj in _iter_csv(fp):
            split = str(obj.get("split") or "train").lower()
            if split in {"val", "valid", "validation", "dev", "test"}:
                continue
            lang = str(obj.get("language_type") or obj.get("language") or obj.get("lang") or "").lower()
            if lang == "english":
                continue
            text = obj.get("raw_text") or _pick_text(obj)
            # Tamil-script English loans (கனெக்ஷன், அப்ளை) look broken; use the cleaned line.
            if lang == "tamil":
                text = obj.get("normalized_text") or text
            if "tanglish" in lang:
                matrix, sub = "ta", "tanglish"
            elif "code" in lang:
                matrix, sub = "ta", "code_mixed"
            elif "tamil" in lang:
                matrix, sub = "ta", "tamil"
            else:
                matrix, sub = "ta", fp.stem
            row = _cand("civicdex", f"{fp.stem}/{i:05d}", text, matrix, sub, require_nsw=False)
            if row:
                out.append(row)
    return out


def parse_comi() -> list[dict]:
    fp = RAW / "comi_lingua" / "NER_train.csv"
    if not fp.is_file():
        return []
    out: list[dict] = []
    for i, obj in _iter_csv(fp):
        text = obj.get("Sentences") or _pick_text(obj)
        tags = " ".join(
            str(obj.get(k) or "")
            for k in obj
            if k and ("tag" in k.lower() or "annotat" in k.lower())
        )
        extra = {"name_source": bool(re.search(r"DATE|PER|ORG|PERSON", tags, re.IGNORECASE))}
        row = _cand("comi_lingua", f"ner/{i:07d}", text, "hi", "ner", extra)
        if row:
            out.append(row)
    return out


def parse_dravidian() -> list[dict]:
    out: list[dict] = []
    root = RAW / "dravidian_codemix"
    files = sorted(root.rglob("*"))
    for fp in files:
        if not fp.is_file():
            continue
        name = fp.name.lower()
        if "tamil" not in name or "train" not in name:
            continue
        if not name.endswith((".csv", ".tsv", ".txt")):
            continue
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        for i, line in enumerate(lines):
            parts = line.split("\t") if "\t" in line else line.rsplit(",", 1)
            if len(parts) < 2:
                text, label = line, ""
            else:
                text, label = parts[0], parts[-1]
            lab = label.strip().lower().replace(" ", "_")
            if lab in {"offensive", "off", "hate", "abusive", "not-tamil", "not_tamil"}:
                continue
            row = _cand("dravidian_codemix", f"{fp.stem}/{i:06d}", text, "ta", "ta-en")
            if row:
                out.append(row)
    return out


def parse_l3cube() -> list[dict]:
    fp = RAW / "l3cube" / "train.txt"
    if not fp.is_file():
        return []
    sents: list[str] = []
    buf: list[str] = []
    for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            if buf:
                sents.append(" ".join(buf))
                buf = []
            continue
        tok = line.split()[0]
        tok = tok.split("\\")[0].split("/")[0].split("\t")[0]
        if tok:
            buf.append(tok)
    if buf:
        sents.append(" ".join(buf))
    if len(sents) < 10:
        # maybe one sentence per line
        sents = [ln.strip() for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    out: list[dict] = []
    for i, text in enumerate(sents):
        row = _cand("l3cube", f"train/{i:06d}", text, "hi", "train", require_nsw=False)
        if row:
            out.append(row)
    return out


def parse_hiner() -> list[dict]:
    fp = RAW / "hiner" / "train.json"
    if not fp.is_file():
        return []
    out: list[dict] = []
    for i, obj in _iter_json(fp):
        if not isinstance(obj, dict):
            continue
        tags = obj.get("ner_tags") or obj.get("tags") or obj.get("ner") or []
        labels = _hiner_labels()
        names = []
        if isinstance(tags, list) and labels:
            for t in tags:
                if isinstance(t, int) and 0 <= t < len(labels):
                    names.append(labels[t])
                else:
                    names.append(str(t))
        else:
            names = [str(t) for t in tags] if isinstance(tags, list) else [str(tags)]
        tag_s = " ".join(names)
        text = _pick_text(obj)
        if not re.search(r"NUMEX|TIMEX|NUM|TIME|DATE", tag_s, re.IGNORECASE) and not re.search(r"\d", text):
            continue
        uid = str(obj.get("id") or i)
        row = _cand("hiner", f"train/{uid}", text, "hi", "train", {"name_source": True}, require_nsw=False)
        if row:
            out.append(row)
    return out


def _parse_conll(path: Path, source: str, matrix: str, sub: str) -> list[dict]:
    out: list[dict] = []
    tokens: list[str] = []
    tags: list[str] = []
    sid = 0

    def flush():
        nonlocal sid, tokens, tags
        if not tokens:
            return
        tag_s = " ".join(tags)
        extra = {"name_source": bool(re.search(r"PER|ORG|PERSON", tag_s, re.IGNORECASE))}
        if source == "naamapadam" and not extra["name_source"]:
            tokens, tags = [], []
            sid += 1
            return
        row = _cand(source, f"{sub}/{sid:07d}", " ".join(tokens), matrix, sub, extra)
        if row:
            out.append(row)
        tokens, tags = [], []
        sid += 1

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            flush()
            continue
        parts = line.split()
        tokens.append(parts[0])
        tags.append(parts[-1] if len(parts) > 1 else "O")
    flush()
    return out


def parse_naamapadam() -> list[dict]:
    out: list[dict] = []
    for lang in ("hi", "ta"):
        root = RAW / "naamapadam" / lang
        if not root.exists():
            continue
        files = sorted(
            p
            for p in root.rglob("*")
            if p.is_file() and "train" in p.name.lower()
        )
        if not files:
            files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in {".conll", ".txt", ""})
        for fp in files:
            if fp.suffix.lower() in {".zip"}:
                continue
            if fp.suffix.lower() == ".json":
                for i, obj in _iter_json(fp):
                    if not isinstance(obj, dict):
                        continue
                    tags = obj.get("ner") or obj.get("ner_tags") or []
                    tag_s = " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags)
                    if not re.search(r"PER|ORG|PERSON", tag_s, re.IGNORECASE):
                        continue
                    text = " ".join(obj.get("words") or obj.get("tokens") or []) or _pick_text(obj)
                    row = _cand(
                        "naamapadam",
                        f"{lang}/{i:07d}",
                        text,
                        lang,
                        lang,
                        {"name_source": True},
                        require_nsw=False,
                    )
                    if row:
                        out.append(row)
                continue
            out.extend(_parse_conll(fp, "naamapadam", lang, lang))
    capped: list[dict] = []
    for lang in ("hi", "ta"):
        part = [r for r in out if r.get("sub") == lang]
        capped.extend(seeded_take(part, NAAMAPADAM_PARSE_N, rng_for("naamapadam", "parse", lang)))
    return capped


def parse_bhltr() -> list[dict]:
    out: list[dict] = []
    for name, sub in (
        ("eng--bho.training.bho", "parallel-train"),
        ("monolingual-v0.2.bho", "mono"),
    ):
        fp = RAW / "bhltr" / name
        if not fp.is_file():
            continue
        for i, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines()):
            row = _cand("bhltr", f"{sub}/{i:06d}", line, "bho", sub, require_nsw=False)
            if row:
                out.append(row)
    return out


def parse_ud_bho() -> list[dict]:
    fp = RAW / "ud_bho" / "bho_bhtb-ud-test.conllu"
    if not fp.is_file():
        return []
    out: list[dict] = []
    sid = 0
    for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# text"):
            text = line.split("=", 1)[-1].strip()
            row = _cand("ud_bho", f"{sid:04d}", text, "bho", "treebank", require_nsw=False)
            sid += 1
            if row:
                out.append(row)
    return out


def parse_ta_mix() -> list[dict]:
    fp = PARSED / "ta_mix.jsonl"
    if not fp.is_file() or fp.stat().st_size == 0:
        return []
    out: list[dict] = []
    for i, obj in _iter_json(fp):
        if not isinstance(obj, dict):
            continue
        text = obj.get("text") or ""
        row = _cand("ta_mix", str(obj.get("id") or i).removeprefix("ta_mix/"), text, "ta", "nllb-island")
        if row:
            out.append(row)
    return out


def parse_tanglish() -> list[dict]:
    fp = RAW / "tanglish" / "tanglish_corpus.jsonl"
    if not fp.is_file():
        return []
    out: list[dict] = []
    for i, obj in _iter_json(fp):
        text = obj if isinstance(obj, str) else _pick_text(obj if isinstance(obj, dict) else {})
        row = _cand("tanglish", f"{i:06d}", text, "ta", "latin")
        if row:
            out.append(row)
    return out


def parse_codemixed_bho() -> list[dict]:
    rec = RAW / "codemixed_bho" / "record.json"
    if rec.is_file():
        try:
            meta = json.loads(rec.read_text(encoding="utf-8"))
            files = meta.get("files") or []
            from dataset_generation.data.harvest.download import get

            for f in files:
                url = (f.get("links") or {}).get("self") or f.get("links", {}).get("content")
                key = f.get("key") or "data.bin"
                if not url:
                    continue
                get(url, RAW / "codemixed_bho" / key)
        except Exception as e:  # noqa: BLE001 - a failed download is reported; the files already there are still read
            print(f"codemixed_bho: download failed, reading the files already in {RAW / 'codemixed_bho'}: {e!r}", flush=True)
    out: list[dict] = []
    for fp in sorted((RAW / "codemixed_bho").rglob("*")):
        if not fp.is_file() or fp.name == "record.json":
            continue
        if fp.suffix.lower() in {".csv", ".tsv"}:
            it = _iter_csv(fp)
            for i, obj in it:
                row = _cand("codemixed_bho", f"{fp.stem}/{i:06d}", _pick_text(obj), "bho", "mix")
                if row:
                    out.append(row)
        elif fp.suffix.lower() in {".jsonl", ".json"}:
            for i, obj in _iter_json(fp):
                text = obj if isinstance(obj, str) else _pick_text(obj if isinstance(obj, dict) else {})
                row = _cand("codemixed_bho", f"{i:06d}", text, "bho", "mix")
                if row:
                    out.append(row)
        elif fp.suffix.lower() in {".txt"}:
            for i, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines()):
                row = _cand("codemixed_bho", f"{i:06d}", line, "bho", "mix")
                if row:
                    out.append(row)
    return out


def parse_mucs() -> list[dict]:
    tar = RAW / "mucs" / "Hindi-English_train.tar.gz"
    dest = RAW / "mucs" / "text"
    if tar.is_file() and tar.stat().st_size > 7_000_000_000 and not any(dest.glob("*")):
        try:
            extract_tar_matching(tar, dest, lambda n: Path(n).name == "text")
        except (OSError, EOFError) as exc:
            print(f"mucs tar not ready: {exc}")
            return []
    out: list[dict] = []
    for fp in sorted(dest.glob("*")):
        for i, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines()):
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            utt = parts[0] if parts else f"{i:06d}"
            text = parts[1] if len(parts) > 1 else ""
            row = _cand("mucs", utt, text, "hi", "train")
            if row:
                out.append(row)
    return out


def parse_indiccmix() -> list[dict]:
    root = RAW / "indiccmix"
    out: list[dict] = []
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp.name.lower().startswith("readme"):
            continue
        if fp.suffix.lower() not in {".json", ".jsonl", ".parquet", ".csv"}:
            continue
        sub = "hi-native"
        name = str(fp).lower()
        matrix = "ta" if "/ta" in name or "_ta" in name or name.endswith("ta") else "hi"
        if "roman" in name:
            sub = f"{matrix}-roman"
        else:
            sub = f"{matrix}-native"
        if fp.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError:
                continue
            table = pq.read_table(fp)
            cols = table.to_pydict()
            n = len(next(iter(cols.values()))) if cols else 0
            for i in range(n):
                obj = {k: cols[k][i] for k in cols}
                field = "romanized_casual" if "roman" in sub else "native_script_codemixed"
                text = obj.get(field) or _pick_text(obj)
                row = _cand("indiccmix", f"{sub}/{i:07d}", str(text or ""), matrix, sub)
                if row:
                    out.append(row)
            continue
        if fp.suffix.lower() == ".csv":
            it = _iter_csv(fp)
        else:
            it = _iter_json(fp)
        for i, obj in it:
            if not isinstance(obj, dict):
                continue
            field = "romanized_casual" if "roman" in sub else "native_script_codemixed"
            text = obj.get(field) or _pick_text(obj)
            row = _cand("indiccmix", f"{sub}/{i:07d}", str(text or ""), matrix, sub)
            if row:
                out.append(row)
    return out


PARSERS = {
    "cucom": parse_cucom,
    "massive": parse_massive,
    "setu": parse_setu,
    "civicdex": parse_civicdex,
    "comi_lingua": parse_comi,
    "dravidian_codemix": parse_dravidian,
    "l3cube": parse_l3cube,
    "hiner": parse_hiner,
    "naamapadam": parse_naamapadam,
    "bhltr": parse_bhltr,
    "ud_bho": parse_ud_bho,
    "tanglish": parse_tanglish,
    "codemixed_bho": parse_codemixed_bho,
    "mucs": parse_mucs,
    "indiccmix": parse_indiccmix,
    "ta_mix": parse_ta_mix,
}


def parse_all() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for name, fn in PARSERS.items():
        try:
            rows = fn()
        except Exception as exc:  # noqa: BLE001 - a failing item is recorded, the run goes on
            print(f"parsed {name}: FAIL {exc}")
            rows = []
        print(f"parsed {name}: {len(rows)}")
        out[name] = rows
    return out
