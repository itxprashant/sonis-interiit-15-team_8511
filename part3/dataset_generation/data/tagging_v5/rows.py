"""Build the row files that Gemma labels with prompt v5a (`gemma_labels/tag.py --prompt tagging_v5/prompt.py`).

  python -m dataset_generation.data.tagging_v5.rows val   --out rows_val.jsonl                 # eval validation (prompt acceptance only)
  python -m dataset_generation.data.tagging_v5.rows synth --raw synth_raw.jsonl --out rows_synth.jsonl
  python -m dataset_generation.data.tagging_v5.rows v1sub --v1 gemma_v1.jsonl.gz --out rows_v1sub.jsonl [--n 60000]

Row: {id, source, pair, split, text}. Synthetic rows: split train / dev by brief (a brief's K siblings stay together, dev = 4 %).
v1sub: gemma_v1 train + dev rows, claude_synth dropped. Rows with a fact cue (digit, @, currency, %, a dotted short form, or a
non-PLAIN / NAME / LETTERS v3e tag): 2/3 rows with a fact tag, 1/5 rows with only a cue (digits in words, capitals),
2/15 rows of names or plain words as negatives. RNG "tagging_v5_rows".
The validation rows are labelled only to measure the prompt against the eval gold; they are never trained on.
"""
import argparse
import gzip
import hashlib
import json
import re

from shared.paths import EVAL_DATA
from shared.rng import rng_for

CUE = re.compile(r"[0-9०-९௦-௯@₹#%½¼¾/]|^[A-Za-z]{1,5}\.\w*$")
RARE = {"MONEY", "MEASURE", "DATETIME", "RANGE", "CARDINAL", "ORDINAL", "FRACTION", "PHONE", "EMAIL", "ID", "ABBREVIATION"}


def write(rows, out):
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    print(f"{len(rows)} rows -> {out}")


def val_rows():
    with open(EVAL_DATA / "clean" / "splits.json") as _fh3:
        split = json.load(_fh3)
    ids = {i for i, s in split.items() if s == "validation"} if isinstance(split, dict) and "validation" not in split else set(split["validation"])
    out = []
    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh2:
        for line in _fh2:
            r = json.loads(line)
            if r["id"] in ids: out.append({"id": r["id"], "source": "eval_validation", "pair": r["pair"], "split": "validation", "text": " ".join(r["tokens"]) if "tokens" in r else r["text"]})
    return out


def synth_rows(raw):
    out, seen = [], set()
    with open(raw, encoding="utf-8") as _fh1:
        for line in _fh1:
            r = json.loads(line)
            if r.get("status") != "ok" or not r.get("text"): continue
            t = " ".join(r["text"].split())
            if len(t.split()) < 4 or t in seen: continue
            seen.add(t)
            dev = int(hashlib.md5(r["brief_id"].encode()).hexdigest()[:8], 16) % 25 == 0
            out.append({"id": r["id"], "source": "gemma_v5_synth", "pair": r["pair"], "split": "dev" if dev else "train", "text": t})
    return out


def v1sub_rows(path, n):
    rng = rng_for("tagging_v5_rows", "v1sub")
    rare, cue, neg = [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            if r["source"].startswith("claude_synth") or r["split"] not in ("train", "dev"): continue
            row = {"id": r["id"], "source": r["source"], "pair": r["pair"], "split": r["split"], "text": " ".join(r["tokens"])}
            if any(t in RARE for t in r["tags"]): rare.append(row)
            elif any(CUE.search(t) for t in r["tokens"]) or any(t == "LETTERS" for t in r["tags"]): cue.append(row)
            else: neg.append(row)
    for x in (rare, cue, neg): rng.shuffle(x)
    n_neg = min(n * 2 // 15, len(neg)); n_cue = min(n // 5, len(cue)); n_rare = min(len(rare), n - n_neg - n_cue)
    print(f"pool: rare {len(rare)}, cue {len(cue)}, neg {len(neg)}; take {n_rare} / {n_cue} / {n_neg}")
    return rare[:n_rare] + cue[:n_cue] + neg[:n_neg]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["val", "synth", "v1sub"]); ap.add_argument("--out", required=True)
    ap.add_argument("--raw"); ap.add_argument("--v1"); ap.add_argument("--n", type=int, default=60000)
    a = ap.parse_args()
    rows = val_rows() if a.set == "val" else synth_rows(a.raw) if a.set == "synth" else v1sub_rows(a.v1, a.n)
    write(rows, a.out)


if __name__ == "__main__":
    main()
