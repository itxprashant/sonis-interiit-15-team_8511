"""Long and conversational OmniVoice targets of the final system (round 3; CPU, ~15-30 min).

  python -m src.training.data.long_targets      -> <work>/training/final/long/manifests/{omni_long, style}.parquet

The short targets are all 2-15 s. This builds:
  style.parquet  one row per existing target: style label for the conversational re-weighting
                 (IndicVoices: its own `scenario` Extempore / Conversation / Read; Kathbath, IndicTTS-English = read;
                 Vaani = spontaneous; Svarah, Rasa, IndicVoices-R as named)
  omni_long.parquet  LONG targets, each a list of source parts (parquet, row group, row, audio column) that
                 src.training.tokens.tokens_long decodes, joins with 0.35 s of silence and tokenises:
    nat_long  single IndicVoices hi/ta clips of 15-30 s from the census (dropped by the 15 s cap), scenario
              Extempore or Conversation, transcribed, quality not bad; <= 30 per speaker
    cat_long  runs of consecutive clips of ONE speaker (adjacent rows of the same source file, same IndicVoices task)
              joined to 18-40 s: IndicVoices hi/ta Extempore/Conversation targets, Svarah (en), Vaani Bhojpuri
              targets (the Part 1 manifest only); <= 20 per speaker; each clip used in at most one run
  Only speakers that have prompts (arm nn / both) so every long target gets the same prompt layouts. Dev speakers and
  the held-out evaluation speakers (P2_HELDOUT_DIR/speakers.txt) are excluded.
"""
import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import heldout_speaker, load_heldout
from src.training.data.targets import targets

DATA = S.DATA_DIR
OUT = S.system_root('final') / 'long'
GAP = S.LONG_GAP
NAT_MIN, NAT_MAX = S.NAT_LONG
CAT_MIN, CAT_MAX = S.CAT_LONG
CAP_NAT, CAP_CAT = S.CAP_NAT_LONG, S.CAP_CAT_LONG
BAD_QUALITY = S.BAD_QUALITY
SEED = S.LONG_SEED


def iv_scenarios(df):
    """IndicVoices / IndicVoices-R rows -> scenario, task_name from the raw parquet (metadata columns only)."""
    out = {}
    for (f, rg), g in df.groupby(["parquet", "rg"]):
        try:
            pf = pq.ParquetFile(DATA / f)
            cols = [c for c in ("scenario", "task_name") if c in pf.schema_arrow.names]
            if not cols:
                continue
            t = pf.read_row_group(int(rg), columns=cols).to_pandas()
        except Exception as e:
            print(f"metadata read failed {f} rg {rg}: {e}", flush=True)
            continue
        for cid, i in zip(g.clip_id, g.idx):
            i = int(i)
            if i < len(t):
                out[cid] = (str(t.at[i, "scenario"]) if "scenario" in t else "",
                            str(t.at[i, "task_name"]) if "task_name" in t else "")
    return out


def main():
    seed_everything(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    root = S.system_root("final")
    t = targets("final")
    prompts = pd.read_parquet(root / "prompts" / "prompts.parquet")
    have_prompts = set(prompts[prompts.arm.isin(["nn", "both"])].speaker)
    dev = set()
    for p in [S.SHARED / "manifests" / "dev.parquet", root / "manifests" / "dev.parquet",
              root / "manifests" / "dev_all.parquet"]:
        if p.exists():
            dev |= set(pd.read_parquet(p, columns=["speaker"]).speaker.astype(str))
    _, ev = load_heldout()
    print(f"targets {len(t)}; speakers with prompts {len(have_prompts)}; dev speakers {len(dev)}; eval ids {len(ev)}",
          flush=True)

    # ---- style labels of the existing targets
    iv = t[t.dataset.isin(["indicvoices", "indicvoices_r"])]
    sc = iv_scenarios(iv)
    style = []
    for r in t.itertuples():
        if r.dataset in ("indicvoices", "indicvoices_r"):
            s, task = sc.get(r.clip_id, ("", ""))
            lab = f"{r.dataset}:{s or 'unknown'}"
        else:
            task = ""
            lab = {"kathbath": "kathbath:Read", "indictts_english": "indictts_english:Read",
                   "vaani": "vaani:Spontaneous"}.get(r.dataset, f"{r.dataset}:-")
        style.append({"clip_id": r.clip_id, "style": lab, "task_name": task})
    style = pd.DataFrame(style)
    style.to_parquet(OUT / "manifests" / "style.parquet", index=False)
    tt = t.merge(style, on="clip_id")
    rep = ["style labels of the existing targets (hours):",
           tt.groupby(["lang", "style"]).duration.sum().div(3600).round(1).to_string(), ""]

    # ---- nat_long: 15-30 s IndicVoices clips from the census
    cen = pd.read_parquet(S.SHARED / "census" / "indicvoices.parquet")
    cen = cen[(cen.duration > NAT_MIN) & (cen.duration <= NAT_MAX) & cen.lang.isin(["hi", "ta"])
              & cen.transcribed.astype(bool) & cen.text.notna()]
    cen = cen[~cen.quality.astype(str).str.lower().isin(BAD_QUALITY)]
    cen = cen[cen.speaker.isin(have_prompts) & ~cen.speaker.astype(str).isin(dev)]
    cen = cen[~heldout_speaker(cen.speaker, ev)]
    csc = iv_scenarios(cen)
    cen = cen.assign(scenario=cen.clip_id.map(lambda c: csc.get(c, ("", ""))[0]),
                     task_name=cen.clip_id.map(lambda c: csc.get(c, ("", ""))[1]))
    cen = cen[cen.scenario.isin(["Extempore", "Conversation"])]
    cen = cen.sample(frac=1.0, random_state=SEED).groupby("speaker").head(CAP_NAT)
    nat = [{"clip_id": f"long|nat|{r.clip_id}", "lang": r.lang, "dataset": r.dataset, "kind": "nat_long",
            "speaker": r.speaker, "gender": r.gender, "duration": float(r.duration), "text": str(r.text),
            "text_alt": "", "style": f"indicvoices:{r.scenario}", "part_ids": json.dumps([r.clip_id]),
            "parts": json.dumps([[r.parquet, int(r.rg), int(r.idx), r.audio_col]])} for r in cen.itertuples()]

    # ---- cat_long: consecutive same-speaker runs
    cand = tt[tt.speaker.isin(have_prompts) & ~tt.speaker.astype(str).isin(dev)]
    cand = cand[~heldout_speaker(cand.speaker, ev)]
    ok = (((cand.dataset == "indicvoices") & cand["style"].isin(["indicvoices:Extempore", "indicvoices:Conversation"]))
          | (cand.dataset == "svarah") | ((cand.dataset == "vaani") & (cand.lang == "bho")))
    cand = cand[ok]
    cat = []
    for spk, g in cand.groupby("speaker"):
        g = g.sort_values(["parquet", "rg", "idx"])
        runs, cur, dur, prev = [], [], 0.0, None
        want = rng.uniform(CAT_MIN, CAT_MAX - 5)
        for r in g.itertuples():
            adjacent = (prev is not None and r.parquet == prev.parquet and r.task_name == prev.task_name
                        and ((int(r.rg) == int(prev.rg) and 0 < int(r.idx) - int(prev.idx) <= 3)
                             or int(r.rg) == int(prev.rg) + 1))
            if cur and (not adjacent or dur + GAP + r.duration > CAT_MAX):
                if dur >= CAT_MIN and len(cur) >= 2:
                    runs.append((cur, dur))
                cur, dur = [], 0.0
                want = rng.uniform(CAT_MIN, CAT_MAX - 5)
            cur.append(r)
            dur += r.duration + (GAP if len(cur) > 1 else 0.0)
            prev = r
            if dur >= want:
                if len(cur) >= 2:
                    runs.append((cur, dur))
                cur, dur, prev = [], 0.0, None
                want = rng.uniform(CAT_MIN, CAT_MAX - 5)
        if cur and dur >= CAT_MIN and len(cur) >= 2:
            runs.append((cur, dur))
        for cur, dur in runs[:CAP_CAT]:
            r0 = cur[0]
            alts = [x.text_alt for x in cur]
            cat.append({"clip_id": f"long|cat|{r0.clip_id}|n{len(cur)}", "lang": r0.lang, "dataset": r0.dataset,
                        "kind": "cat_long", "speaker": spk, "gender": r0.gender, "duration": float(dur),
                        "text": " ".join(str(x.text).strip() for x in cur),
                        "text_alt": " ".join(a.strip() for a in alts) if all(alts) else "",
                        "style": r0.style, "part_ids": json.dumps([x.clip_id for x in cur]),
                        "parts": json.dumps([[x.parquet, int(x.rg), int(x.idx), x.audio_col] for x in cur])})
    long = pd.DataFrame(nat + cat)
    long.to_parquet(OUT / "manifests" / "omni_long.parquet", index=False)
    rep += ["LONG targets (count / hours / mean s):",
            long.groupby(["lang", "kind", "dataset"]).duration.agg(["count", "sum", "mean"]).assign(
                sum=lambda x: (x["sum"] / 3600).round(1), mean=lambda x: x["mean"].round(1)).to_string(),
            f"\nspeakers: {long.speaker.nunique()}; total hours {long.duration.sum() / 3600:.1f}"]
    (OUT / "manifests" / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
