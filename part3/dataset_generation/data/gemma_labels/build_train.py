"""Merge Gemma tag shards into one training file with a per-word confidence mask.

  python dataset_generation/data/gemma_labels/build_train.py --tags 'dataset_generation/data/gemma_labels/out/tag/tags_full_s*.jsonl' --out dataset_generation/data/gemma_labels/out/train

Writes <out>/<name>.jsonl.gz (default name gemma_v1; {id, source, pair, split, tokens, tags, langs, mask}) and <out>/stats.md.
mask[i] = 1 when Gemma's tag AND lang for word i both have p >= THRESH (train on it), else 0 (no loss).
Only train rows are masked or dropped; dev / test rows keep Gemma's labels as they are (the scoring key).
"""
import argparse
import collections
import glob
import gzip
import json
import os

THRESH = 0.99          # calibration: below this Gemma's word labels are noticeably less reliable
MAX_MASKED = 0.5       # drop a train row when more than this share of its words is masked
MAX_TOKENS = 60        # train_heads.py ignores longer rows; drop them here so the stats are honest
WRONG_LANG = {"hi-en": "ta", "ta-en": "hi"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="dataset_generation/data/gemma_labels/out/tag/tags_full_s*.jsonl,dataset_generation/data/gemma_labels/out/tag/tags_extra.jsonl")
    ap.add_argument("--out", default="dataset_generation/data/gemma_labels/out/train")
    ap.add_argument("--name", default="gemma_v1", help="file name of the set: a run with another prompt gets another name")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    files = sorted(f for pat in a.tags.split(",") for f in glob.glob(pat))
    seen, rows, drop = set(), [], collections.Counter()
    words = collections.Counter(); types = collections.Counter(); by = collections.defaultdict(collections.Counter)
    for f in files:
        with open(f, encoding="utf-8") as _fh:
            for line in _fh:
                try: r = json.loads(line)
                except json.JSONDecodeError: drop["bad json"] += 1; continue
                if r["id"] in seen: drop["duplicate id"] += 1; continue
                seen.add(r["id"])
                if r["status"] != "ok": drop["not ok"] += 1; continue
                n = len(r["tokens"])
                if n > MAX_TOKENS: drop["over 60 tokens"] += 1; continue
                bad = WRONG_LANG[r["pair"]]
                mask = []
                for t, l, pt, pl in zip(r["tags"], r["langs"], r["p_tag"], r["p_lang"]):
                    ok = pt is not None and pl is not None and pt >= THRESH and pl >= THRESH and l != bad
                    mask.append(int(ok))
                if r["split"] == "train":
                    words["all"] += n; words["masked"] += n - sum(mask); words["wrong lang"] += sum(l == bad for l in r["langs"])
                    if n - sum(mask) > MAX_MASKED * n: drop["train: over half masked"] += 1; continue
                elif any(l == bad for l in r["langs"]):
                    drop[f"{r['split']}: impossible lang"] += 1; continue     # cannot be scored fairly
                prev = None
                for t, l in zip(r["tags"], r["langs"]):
                    if t != "PLAIN" and (t, l) != prev: types[(r["pair"], t)] += 1
                    prev = (t, l) if t != "PLAIN" else None
                by[r["source"]][r["split"]] += 1; by[r["source"]]["masked_rows"] += (r["split"] == "train" and 0 in mask)
                rows.append({"id": r["id"], "source": r["source"], "pair": r["pair"], "split": r["split"], "tokens": r["tokens"],
                                 "tags": r["tags"], "langs": r["langs"], "mask": mask})
    with gzip.open(f"{a.out}/{a.name}.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sp = collections.Counter(r["split"] for r in rows)
    L = [f"# training set (files: {', '.join(os.path.basename(x) for x in files)})", "",
         f"rows kept {len(rows)}: " + ", ".join(f"{k} {v}" for k, v in sorted(sp.items())),
         (f"train words {words['all']}, masked {words['masked']} ({100 * words['masked'] / max(words['all'], 1):.2f}%), "
         f"impossible-lang words {words['wrong lang']}"), "dropped: " + ", ".join(f"{k} {v}" for k, v in sorted(drop.items())), "",
         "| source | train | dev | test_in | test_b | test_c | train rows with a masked word |", "|---|---|---|---|---|---|---|"]
    for s, c in sorted(by.items()):
        L.append(f"| {s} | {c['train']} | {c['dev']} | {c['test_in']} | {c['test_b']} | {c['test_c']} | {c['masked_rows']} |")
    L += ["", "| fact spans (all splits) | hi-en | ta-en |", "|---|---|---|"]
    for t in sorted({t for _, t in types}, key=lambda t: -(types[("hi-en", t)] + types[("ta-en", t)])):
        L.append(f"| {t} | {types[('hi-en', t)]} | {types[('ta-en', t)]} |")
    open(f"{a.out}/stats.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))  # noqa: SIM115 - the handle is kept open or the call shares its statement


if __name__ == "__main__":
    main()
