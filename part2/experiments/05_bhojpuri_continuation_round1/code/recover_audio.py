"""Recover the audio of a Part 1 manifest from the pinned Vaani parquet, by audio SHA-256.

The manifest's `audio_sha256` is sha256 of the raw audio bytes stored in the Vaani parquet (`audio.bytes`), verified
2026-11-11 on train-00000 of Bhojpuri (9/9 transcribed rows matched). So the recovered file is those exact bytes,
written unchanged to <out_root>/<audio_path> -- its hash stays equal to the manifest's.

Per parquet file it writes <out_root>/meta/<file>.csv (one row per matching Vaani row: pair_id, speaker, gender,
duration, ...) and a .done marker, so a killed job resumes where it stopped.  `merge` joins those into
<out_root>/manifest_with_speakers.csv and reports any manifest row that was not found.

  python recover_audio.py scan  --manifest M --vaani DIR --out OUT [--part k --parts N] [--workers 4]
  python recover_audio.py merge --manifest M --out OUT
"""
import argparse, csv, hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

META_COLS = ["pair_id", "audio_path", "speaker_id", "gender", "duration", "state", "district", "pincode",
             "utterance_seq", "vaani_file", "vaani_row", "vaani_audio_name"]


def load_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scan_file(args):
    pqf, want, out = args
    out = Path(out)
    done = out / "meta" / (Path(pqf).name + ".done")
    if done.exists():
        return Path(pqf).name, -1
    pf = pq.ParquetFile(pqf)
    rows_out, row_base, n_hit = [], 0, 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["transcript"])
        tr = t.column("transcript").to_pylist()
        idx = [i for i, s in enumerate(tr) if s and s.strip()]
        if idx:
            full = pf.read_row_group(rg).take(idx).to_pylist()
            for i, r in zip(idx, full):
                b = r["audio"]["bytes"]
                h = hashlib.sha256(b).hexdigest()
                m = want.get(h)
                if m is None:
                    continue
                pair_id, apath = m
                dst = out / apath
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_suffix(".wav.tmp")
                    tmp.write_bytes(b)
                    os.replace(tmp, dst)
                n_hit += 1
                rows_out.append({
                    "pair_id": pair_id, "audio_path": apath, "speaker_id": r.get("speakerID"),
                    "gender": r.get("gender"), "duration": r.get("duration"), "state": r.get("state"),
                    "district": r.get("district"), "pincode": r.get("pincode"),
                    "utterance_seq": r.get("UtteranceSequenceID"), "vaani_file": Path(pqf).name,
                    "vaani_row": row_base + i, "vaani_audio_name": r["audio"].get("path"),
                })
        row_base += pf.metadata.row_group(rg).num_rows
    meta = out / "meta" / (Path(pqf).name + ".csv")
    with open(meta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=META_COLS); w.writeheader(); w.writerows(rows_out)
    done.touch()
    return Path(pqf).name, n_hit


def cmd_scan(a):
    man = load_manifest(a.manifest)
    want = {r["audio_sha256"]: (r["pair_id"], r["audio_path"]) for r in man}
    files = sorted(str(p) for p in Path(a.vaani).glob("*.parquet"))
    files = files[a.part::a.parts]
    out = Path(a.out); (out / "meta").mkdir(parents=True, exist_ok=True)
    print(f"manifest rows {len(man)}, unique hashes {len(want)}; parquet files in this part {len(files)}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for name, n in ex.map(scan_file, [(f, want, str(out)) for f in files]):
            print(f"{name}: {'skipped (done)' if n < 0 else f'{n} matched'}", flush=True)
    print("scan part done", flush=True)


def cmd_merge(a):
    man = load_manifest(a.manifest)
    out = Path(a.out)
    found = {}
    dup = 0
    for p in sorted((out / "meta").glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["pair_id"] in found:
                    dup += 1
                    continue
                found[r["pair_id"]] = r
    n_done = len(list((out / "meta").glob("*.done")))
    rows, missing = [], []
    for r in man:
        m = found.get(r["pair_id"])
        if m is None:
            missing.append(r["pair_id"]); continue
        if not (out / r["audio_path"]).exists():
            missing.append(r["pair_id"]); continue
        rows.append({**r, **{k: m[k] for k in META_COLS if k not in ("pair_id", "audio_path")}})
    dst = out / "manifest_with_speakers.csv"
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()) + [c for c in META_COLS if c not in ("pair_id", "audio_path")])
        w.writeheader(); w.writerows(rows)
    hours = sum(float(r["duration"] or 0) for r in rows) / 3600
    spk = len({r["speaker_id"] for r in rows})
    print(f"parquet files scanned: {n_done}; manifest rows {len(man)}; recovered {len(rows)} ({hours:.2f} h, "
          f"{spk} speakers); missing {len(missing)}; duplicate audio in Vaani (same bytes, extra rows) {dup}")
    if missing:
        (out / "missing_pair_ids.txt").write_text("\n".join(missing) + "\n")
        print(f"missing ids -> {out / 'missing_pair_ids.txt'}")
    print(f"-> {dst}")
    return 0 if not missing else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("scan"); s.add_argument("--manifest", required=True); s.add_argument("--vaani", required=True)
    s.add_argument("--out", required=True); s.add_argument("--part", type=int, default=0)
    s.add_argument("--parts", type=int, default=1); s.add_argument("--workers", type=int, default=4)
    m = sp.add_parser("merge"); m.add_argument("--manifest", required=True); m.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit(cmd_scan(a) if a.cmd == "scan" else cmd_merge(a))
