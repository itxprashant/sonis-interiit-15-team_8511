"""Build results/per_clip.csv from the panel score files (dx_neutral_panel.py with DX_EMO=1) and the emotion2vec+ scores
(e2v_score.py): one row per (system, pair); paths and transcripts are left out.
  python build_per_clip.py OUT.csv E2V.json generator=c3:<scores.json> generator=a_gop:<scores.json> ...
The 'generator' says which OmniVoice generator the emotion delta was merged onto (the panel's loader decides it)."""
import csv, json, sys

E2V_LABELS = None
out_rows = []
e2v = json.load(open(sys.argv[2], encoding="utf-8"))
labels = e2v["labels"]
for spec in sys.argv[3:]:
    gen, path = spec.split(":", 1)
    for r in json.load(open(path, encoding="utf-8")):
        system = r["mode"]
        if system == "plain_omnivoice":
            if gen != "c3":                                    # the plain renders are shared; keep one copy
                continue
            sys_gen, e2v_name = "zero_shot", "plain"
        else:
            sys_gen, e2v_name = gen, ("bench_" if gen == "c3" else "agop_") + system
        probs = e2v["systems"].get(e2v_name, {}).get(r["key"])
        row = dict(system=system, generator=sys_gen, key=r["key"], lang=r["lang"], speaker=r["spk"], emotion=r["emotion"],
                   wavlm_sv=round(r["sim"], 6), ecapa=round(r["ecapa"], 6), cer=round(r["gap_cer"], 6), cer_project=round(r["cer"], 6),
                   speech_seconds=r["speech_seconds"], audio_sha256=r["sha256"])
        for k in ("happy", "sad", "angry", "fear"):
            row[f"judge_{k}"] = round(r["heads"][k], 6)
        for k, v in zip(labels, probs or [None] * len(labels)):
            if k in ("angry", "happy", "neutral", "sad"):
                row[f"e2v_{k}"] = v
        row["e2v_top"] = labels[max(range(len(labels)), key=lambda i: probs[i])] if probs else ""
        out_rows.append(row)
with open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)
print(len(out_rows), "rows")
