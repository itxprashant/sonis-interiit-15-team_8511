"""Paired analysis of the denoised-enrollment benchmark: arm clean (DeepFilterNet3-denoised enrollment, whole pipeline after
it) against arm noisy (original enrollment), same item / sentence / seed in both arms.

    PYTHONUTF8=1 python analyze.py [results_dir]     -> results/report.md, results/per_item.csv

Primary metric: speaker similarity of the output to the the team's REAL enrollment (the ORIGINAL audio), WavLM-SV (the PS metric)
and ECAPA (the project's working metric). Confidence intervals: bootstrap over ENROLLEES (the 36 enrollees, not the 1,200
items, are the independent units: items of one enrollee share its voice, donor and prompt), 5,000 resamples, seed 0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
rng = np.random.default_rng(0)

d = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("shard_*.csv"))], ignore_index=True)
w = d.pivot_table(index=["key", "evalset", "speaker", "gender", "src", "tgt"], columns="arm",
                  values=["wavlm_orig", "ecapa_orig", "wavlm_clean", "ecapa_clean", "cer", "dur", "donor_score"], aggfunc="first")
don = d.pivot_table(index="key", columns="arm", values="donor", aggfunc="first")
w.columns = [f"{m}_{a}" for m, a in w.columns]
w = w.reset_index().merge(don.rename(columns={"clean": "donor_clean", "noisy": "donor_noisy"}), on="key")
w = w.dropna(subset=["wavlm_orig_clean", "wavlm_orig_noisy"]).copy()
w["same_donor"] = w.donor_clean == w.donor_noisy
for m in ("wavlm_orig", "ecapa_orig", "wavlm_clean", "ecapa_clean", "cer", "dur"):
    w[f"d_{m}"] = w[f"{m}_clean"] - w[f"{m}_noisy"]
stats = pd.read_csv(RES / "enroll_noise_stats.csv")
stats["speaker"] = stats.file.str.replace(".wav", "", regex=False)
stats["snr_gain"] = stats.snr_db_after - stats.snr_db_before
w = w.merge(stats[["speaker", "snr_db_before", "snr_gain"]], on="speaker", how="left")
w.to_csv(RES / "per_item.csv", index=False)


def boot(df, col, n=5000):
    """mean difference and 95% CI, resampling enrollees (cluster bootstrap); also the share of enrollees with diff > 0"""
    per = df.groupby("speaker")[col].mean()
    idx = rng.integers(0, len(per), (n, len(per)))
    m = per.values[idx].mean(1)
    # item-weighted mean of the resampled enrollees
    sizes = df.groupby("speaker").size().reindex(per.index).values
    mw = (per.values[idx] * sizes[idx]).sum(1) / sizes[idx].sum(1)
    return df[col].mean(), np.percentile(mw, 2.5), np.percentile(mw, 97.5), (per > 0).mean(), len(per)


def row(name, df, col):
    mean, lo, hi, share, k = boot(df, col)
    sig = ("sig." if lo > 0 or hi < 0 else "n.s.") if k >= 8 else "(<8 enrollees)"
    return f"| {name} | {len(df)} | {k} | {mean:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {sig} | {share:.0%} |"


H = "| subset | items | enrollees | clean - noisy | 95% CI (by enrollee) | | enrollees with diff > 0 |\n|---|---|---|---|---|---|---|"
md = [f"# Denoised-enrollment benchmark (whole pipeline, final system)", "",
      f"Items scored in both arms: {len(w)} of 1,200 ({w.speaker.nunique()} enrollees); results from {RES}",
      "Arm clean = enrollment denoised with DeepFilterNet 3 (full suppression) BEFORE the whole pipeline (donor retrieval, "
      "Seed-VC, final OmniVoice + bridge); arm noisy = original enrollment. Same sentence and seed in both arms.", ""]
means = {m: (w[f"{m}_noisy"].mean(), w[f"{m}_clean"].mean()) for m in ("wavlm_orig", "ecapa_orig", "wavlm_clean", "ecapa_clean", "cer")}
md += ["## Absolute means", "", "| metric | noisy arm | clean arm |", "|---|---|---|"]
labels = {"wavlm_orig": "WavLM-SV to the ORIGINAL enrollment (PS metric)", "ecapa_orig": "ECAPA to the ORIGINAL enrollment",
          "wavlm_clean": "WavLM-SV to the denoised enrollment", "ecapa_clean": "ECAPA to the denoised enrollment",
          "cer": "CER (Whisper-large-v3, PS normalisation)"}
for m, (a, b) in means.items():
    md.append(f"| {labels[m]} | {a:.4f} | {b:.4f} |")
md += ["", "## Paired differences, clean - noisy (positive = denoising helped; for CER negative = helped)", ""]
for col, title in (("d_wavlm_orig", "WavLM-SV to the original enrollment"), ("d_ecapa_orig", "ECAPA to the original enrollment"),
                   ("d_cer", "CER")):
    md += [f"### {title}", "", H, row("all items", w, col)]
    for t in ("hi", "ta", "en", "bho"):
        md.append(row(f"target {t}", w[w.tgt == t], col))
    for s in ("hi", "ta", "en"):
        md.append(row(f"enrollment language {s}", w[w.src == s], col))
    for g in ("female", "male"):
        md.append(row(g, w[w.gender == g], col))
    md.append(row("same donor in both arms", w[w.same_donor], col) if w.same_donor.any() else "| same donor | 0 | | | | | |")
    md.append(row("different donor", w[~w.same_donor], col) if (~w.same_donor).any() else "| different donor | 0 | | | | | |")
    noisy_half = w.speaker.map(w.groupby("speaker").snr_db_before.first()) <= w.snr_db_before.median()
    md.append(row("noisiest half of enrollees", w[noisy_half], col))
    md.append(row("cleanest half of enrollees", w[~noisy_half], col))
    md.append("")
pe = w.groupby("speaker").agg(n=("key", "size"), snr_before=("snr_db_before", "first"), snr_gain=("snr_gain", "first"),
                              d_wavlm=("d_wavlm_orig", "mean"), d_ecapa=("d_ecapa_orig", "mean"), d_cer=("d_cer", "mean"),
                              same_donor=("same_donor", "mean")).sort_values("snr_before")
md += ["## Does the benefit follow how noisy / how much the denoiser changed the enrollment?", "",
       f"Spearman over {len(pe)} enrollees: enrollment speech-to-noise before vs d_WavLM {pe.snr_before.corr(pe.d_wavlm, method='spearman'):+.2f}, "
       f"vs d_ECAPA {pe.snr_before.corr(pe.d_ecapa, method='spearman'):+.2f}; "
       f"SNR gain vs d_WavLM {pe.snr_gain.corr(pe.d_wavlm, method='spearman'):+.2f}, vs d_ECAPA {pe.snr_gain.corr(pe.d_ecapa, method='spearman'):+.2f}",
       "", "Per enrollee (sorted noisiest first):", "", pe.round(4).to_string(), ""]
md += ["## Generation time", "", f"Output length: noisy {w.dur_noisy.mean():.2f} s, clean {w.dur_clean.mean():.2f} s (mean)"]
(RES / "report.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
