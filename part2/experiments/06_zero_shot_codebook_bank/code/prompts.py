"""pvc_mix prompts for the v4 eval set with codebook donors (same layout as part2_cascade's: enrollment + 0.3 s +
the donor's <= 10 s native part converted into the enrolled voice by base Seed-VC).

  build  GUARD   CPU  Seed-VC job lists for three variants, from cache/bank/picks_<GUARD>.json:
                        cb_rand  a random same-gender bank donor (control)
                        cb_nn    the nearest donor
                        cb_top5  the 5 nearest, all converted; rerank keeps one
  (python $P2C/pipeline/seedvc.py jobs outputs/v4/pvc_cb_<variant>/vc_jobs.json   — svc env, GPU)
  rerank         GPU  each candidate's converted native part vs the enrollment, with the ranking embedding of
                      results/eer/choice.json (same centring as the query); cb_top5 keeps the closest
  mix            CPU  write the prompt wavs -> outputs/v4/pvc_cb_<variant>/pvc_prompts.json (one entry per
                      enrollment x target language, as part2_cascade's)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from paths import BANK, PVC, RES  # noqa: E402
from common import GAP, SR, load24, safe, write_concat  # noqa: E402
from codebook import clip_path, lang_means, unit  # noqa: E402

VARIANTS = ["cb_rand", "cb_nn", "cb_top5"]


def vdir(name):
    return PVC / f"pvc_{name}"


def set_name(var, guard):
    """Prompt-set name: cb_nn etc. for the EER guard (the first run), cb_nn_<guard> for any other guard."""
    return var if guard == "eer" else f"{var}_{guard}"


def stage_build(guard, *variants):
    picks = json.loads((BANK / f"picks_{guard}.json").read_text())
    bank = pd.read_parquet(BANK / "bank.parquet").set_index(["lang", "speaker"])
    for var in variants or VARIANTS:
        d = vdir(set_name(var, guard))
        (d / "clips").mkdir(parents=True, exist_ok=True)
        jobs, plan = [], {}
        for key, p in picks.items():
            donors = {"cb_rand": [p["rand"]], "cb_nn": [p["nn"]], "cb_top5": p["top"]}[var]
            cands = []
            for dn in donors:
                b = bank.loc[(p["tgt"], dn["speaker"])]
                outs = []
                for k, cid in enumerate(b.clips):
                    out = d / "clips" / f"{key}__{safe(dn['speaker'])}__{k}.wav"
                    jobs.append({"src": str(clip_path(cid)), "ref": p["enroll"], "out": str(out)})
                    outs.append(str(out))
                cands.append({"donor": dn, "converted": outs, "native_path": b.raw, "texts": list(b.texts),
                              "mixnat": str(d / "mixnat" / f"{key}__{safe(dn['speaker'])}.wav")})
            plan[key] = {"stem": key, "enroll": p["enroll"], "enroll_text": p["enroll_text"], "src": p["lang"],
                         "tgt": p["tgt"], "guard": guard, "candidates": cands, "mix": str(d / f"{key}_mix.wav")}
        (d / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
        (d / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
        print(f"{set_name(var, guard)}: {len(plan)} prompts, {len(jobs)} conversions -> {d}")


def stage_rerank(*names):
    from codebook import Embedder
    choice = json.loads((RES / "eer" / "choice.json").read_text())
    model, center = choice["model"], choice["center"]
    mu = lang_means(model)
    emb = Embedder()

    def vec(path, lang):
        v = emb(path)[model]
        return unit(v - mu[lang]) if center else v

    lines = [f"rerank with {model}, centred {center}: cosine of the converted native part to the enrollment"]
    for var in names or VARIANTS:
        d = vdir(var)
        plan = json.loads((d / "plan.json").read_text())
        (d / "mixnat").mkdir(parents=True, exist_ok=True)
        for key, p in plan.items():
            e = vec(p["enroll"], p["src"])
            for c in p["candidates"]:
                write_concat(c["converted"], c["mixnat"])
                c["conv_score"] = float(vec(c["mixnat"], p["tgt"]) @ e)
            best = max(range(len(p["candidates"])), key=lambda i: p["candidates"][i]["conv_score"])
            p["chosen"] = best
            if var.startswith("cb_top5"):
                lines.append(f"{key}: ranks {[c['donor']['rank'] for c in p['candidates']]} -> conv "
                             f"{[round(c['conv_score'], 3) for c in p['candidates']]}; kept rank "
                             f"{p['candidates'][best]['donor']['rank']}")
        (d / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
        sc = [p["candidates"][p["chosen"]]["conv_score"] for p in plan.values()]
        lines.append(f"== {var}: kept donor's converted-part score mean {np.mean(sc):.3f}")
    tag = "" if not names or names == tuple(VARIANTS) else "_" + "-".join(names)
    (RES / "eer" / f"rerank{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def stage_mix(*names):
    for var in names or VARIANTS:
        d = vdir(var)
        plan = json.loads((d / "plan.json").read_text())
        prompts = {}
        for key, p in plan.items():
            c = p["candidates"][p.get("chosen", 0)]
            parts = []
            for x in c["converted"]:
                parts += [load24(x), GAP]
            sf.write(p["mix"], np.concatenate([load24(p["enroll"]), GAP] + parts[:-1]), SR, subtype="PCM_16")
            prompts[key] = {"stem": key, "enroll": p["enroll"], "mix": p["mix"],
                            "mix_text": p["enroll_text"] + " " + " ".join(t.strip() for t in c["texts"]),
                            "native_path": c["native_path"], "donor": c["donor"]["speaker"],
                            "donor_rank": c["donor"]["rank"], "donor_score": c["donor"]["score"],
                            "conv_score": c.get("conv_score"), "guard": p["guard"]}
        (d / "pvc_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
        print(f"{var}: {len(prompts)} pvc_mix prompts written")


if __name__ == "__main__":
    stage, *rest = sys.argv[1:]
    {"build": stage_build, "rerank": stage_rerank, "mix": stage_mix}[stage](*rest)
