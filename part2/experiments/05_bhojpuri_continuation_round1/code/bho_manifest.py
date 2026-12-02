"""Bhojpuri manifests in round 1's census schema, from the recovered baseline manifest (CPU, ~1 min).

Input : data/wav/bhojpuri_baseline_manifest/manifest_with_speakers.csv (job_recover_audio.sh): every row of
        manifests/baseline_pipeline_manifest.csv with its Vaani speakerID / gender / duration and its position in the
        pinned Vaani parquet (vaani_file, vaani_row).
Output (TRAIN = cache/train_bho):
  census/bho.parquet      all 14,249 clips (build_prompts export reads audio through it)
  manifests/omni.parquet  OmniVoice targets: 2-15 s, <= 150 clips per speaker, dev speakers removed (round-1 rules)
  manifests/vc_bho.parquet Seed-VC clips: 1.5-15 s, <= 100 clips per speaker, dev speakers removed
  manifests/dev.parquet   50 dev speakers (>= 4 clips each), <= 6 clips each, held out of everything (round-1 rule)
  manifests/select.txt    counts / hours / speakers per file
Audio is located as round 1 does: (parquet relative to data/, row group, index in row group, audio column); the
row group of a Vaani row is computed from the parquet metadata, and the bytes' SHA-256 is re-checked against the
manifest (--verify N random rows, default 200; --verify 0 = every row). Any mismatch stops the script.
No SNR / C50 quality filter (round 1 had one from its census); Bhojpuri gets only the duration and per-speaker caps.

Speaker: Vaani's speakerID is EMPTY for 8,791 of the 14,249 rows (62 %, 13.1 h); taken as is, they all became one
"speaker" (first run, 2026-11-11, kept in cache/train_bho/superseded_v0_nan_speaker). So the speaker is derived from
the Vaani file name for every row: IISc_VaaniProject_<S|M|K>_<State>_<District>_<speaker token>_... ->
"<State>_<District>_<token>". Where Vaani does give a speakerID, the derived key must map one-to-one onto it
(e.g. UTGH_91119 <-> UttarPradesh_Ghazipur_91119, BIMU_Dhar37279 <-> Bihar_Muzaffarpur_Dhar37279); otherwise the
script stops.

  python train/data/bho_manifest.py [--verify 200] [--dev_speakers 50] [--seed 0]
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from common import DATA  # noqa: E402
from train.paths import TRAIN  # noqa: E402

SRC = DATA / "wav" / "bhojpuri_baseline_manifest" / "manifest_with_speakers.csv"
VAANI = Path("vaani") / "audio" / "Bhojpuri"           # relative to data/
CAP_OMNI, CAP_VC, DEV_PER_SPK = 150, 100, 6          # round-1 values (select_clips.py)


def rowgroup_index(files):
    """file name -> cumulative row starts of its row groups."""
    out = {}
    for f in files:
        md = pq.ParquetFile(DATA / VAANI / f).metadata
        out[f] = np.cumsum([0] + [md.row_group(i).num_rows for i in range(md.num_row_groups)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=200, help="re-hash this many random rows' bytes (0 = all)")
    ap.add_argument("--dev_speakers", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    m = pd.read_csv(SRC, dtype={"pincode": str, "speaker_id": str})
    tok = m.vaani_audio_name.str.split("_")
    assert (tok.str[0] == "IISc").all() and (tok.str[1] == "VaaniProject").all(), "unexpected Vaani file names"
    m["spk_derived"] = tok.str[3] + "_" + tok.str[4] + "_" + tok.str[5]
    has = m.speaker_id.notna() & (m.speaker_id.str.strip() != "")
    pairs = m[has][["spk_derived", "speaker_id"]].drop_duplicates()
    n_d, n_s = pairs.spk_derived.nunique(), pairs.speaker_id.nunique()
    print(f"speaker check: {has.sum()} rows with a Vaani speakerID, {(~has).sum()} without; on the former "
          f"{len(pairs)} (derived, speakerID) pairs, {n_d} derived keys, {n_s} speakerIDs", flush=True)
    if not (len(pairs) == n_d == n_s):
        print(pairs[pairs.spk_derived.duplicated(keep=False) | pairs.speaker_id.duplicated(keep=False)].head(20))
        sys.exit("FAIL: file-name speaker key is not one-to-one with Vaani's speakerID")
    mixed = m.groupby("spk_derived").gender.nunique()
    print(f"derived speakers: {m.spk_derived.nunique()} ({(mixed > 1).sum()} with more than one gender label)",
          flush=True)
    starts = rowgroup_index(sorted(m.vaani_file.unique()))
    rg, idx = [], []
    for f, row in zip(m.vaani_file, m.vaani_row):
        s = starts[f]
        g = int(np.searchsorted(s, row, side="right") - 1)
        rg.append(g)
        idx.append(int(row - s[g]))
    df = pd.DataFrame({
        "clip_id": [f"vaani|bho|{Path(f).stem}|{g}|{i}" for f, g, i in zip(m.vaani_file, rg, idx)],
        "dataset": "vaani", "lang": "bho",
        "parquet": [str(VAANI / f) for f in m.vaani_file], "rg": rg, "idx": idx, "audio_col": "audio",
        "speaker": "vaani_bho:" + m.spk_derived, "vaani_speaker_id": m.speaker_id, "gender": m.gender.str.lower(),
        "duration": m.duration.astype(float), "text": m.transcript, "transcribed": True,
        "snr": np.nan, "c50": np.nan, "quality": np.nan,
        "pair_id": m.pair_id, "audio_sha256": m.audio_sha256,
    })

    # verify: bytes at (parquet, rg, idx) hash to the manifest's audio_sha256
    chk = df if a.verify == 0 else df.sample(n=min(a.verify, len(df)), random_state=a.seed)
    bad = 0
    for (p, g), grp in chk.groupby(["parquet", "rg"]):
        col = pq.ParquetFile(DATA / p).read_row_group(int(g), columns=["audio"]).column(0)
        for r in grp.itertuples():
            if hashlib.sha256(col[int(r.idx)].as_py()["bytes"]).hexdigest() != r.audio_sha256:
                bad += 1
    print(f"verify: {len(chk)} rows re-hashed, {bad} mismatches", flush=True)
    if bad:
        sys.exit("FAIL: (parquet, rg, idx) does not point at the manifest's audio")

    counts = df.speaker.value_counts()
    cands = sorted(counts[counts >= 4].index)
    rng.shuffle(cands)
    dev_spk = set(cands[: a.dev_speakers])
    dev = df[df.speaker.isin(dev_spk)].groupby("speaker").head(DEV_PER_SPK)
    rest = df[~df.speaker.isin(dev_spk)]

    def cap(d, n):
        return d.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).groupby("speaker").head(n)

    omni = cap(rest[rest.duration.between(2, 15)], CAP_OMNI)
    vc = cap(rest[rest.duration.between(1.5, 15)], CAP_VC)

    (TRAIN / "census").mkdir(parents=True, exist_ok=True)
    (TRAIN / "manifests").mkdir(parents=True, exist_ok=True)
    df.to_parquet(TRAIN / "census" / "bho.parquet", index=False)
    lines = []
    for name, d in [("omni", omni), ("vc_bho", vc), ("dev", dev)]:
        d = d.sort_values("clip_id").reset_index(drop=True)
        d.to_parquet(TRAIN / "manifests" / f"{name}.parquet", index=False)
        lines.append(f"{name}: {len(d)} clips, {d.duration.sum() / 3600:.2f} h, {d.speaker.nunique()} speakers, "
                     f"gender {d.gender.value_counts().to_dict()}")
    lines.insert(0, f"source {SRC}: {len(df)} clips, {df.duration.sum() / 3600:.2f} h, {df.speaker.nunique()} speakers")
    msg = "\n".join(lines)
    print(msg)
    (TRAIN / "manifests" / "select.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()
