"""Bhojpuri benchmark for the new continuations (1 Dec 2026): 40 native speakers with a distinct same-speaker enrollment (GPT's frozen cases,
b1_bho_frozen_20261130: none of these speakers or texts is in any training row). python dx_bho_bench_eval.py <work> <rank> <world>
env DX_SYSTEMS = plus-separated list, 'initial' = final Joint (the baseline), 'name=<run dir>' = continuation of that run dir (folder teacher/delta.pt).
Per case and system: tag only with language id 'hi' and 'bho', predicted plan with 'bho'; for neutral, happy, angry, sad.
Measures: speaker similarity (WavLM-SV and ECAPA) to the enrollment, Whisper (Hindi) character error against the text, emotion judge heads."""
import gc
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("<ROOT>/t1_bench/runs")
BH = R / "b1_bho_frozen_20261130"
J = R / "b1_joint_20261130_afshz68l"
EMO = ("neutral", "happy", "angry", "sad")
DELIVERY = (("hi", "tag"), ("bho", "tag"), ("bho", "predicted"))
if os.environ.get("DX_DELIVERY") == "bho_tag":                  # tables only need the language id 'bho', tag only
    DELIVERY = (("bho", "tag"),)
P2_TRAIN = "<ROOT>/part2_codebook_train"


def load_system(name, spec):
    import torch
    from b1_joint_model import JointB1
    if spec == "initial":
        return JointB1.load_export(J / "stage2/model.pt").eval()
    if spec.startswith("interp:"):
        # weight interpolation between plain OmniVoice (alpha = 0) and a trained generator (alpha = 1): 'interp:0.5' = the final Joint,
        # 'interp:0.5:<run dir>' = that continuation (merged); tags, plan heads and planner stay those of the trained model
        parts = spec.split(":", 2)
        alpha = float(parts[1])
        from adapter import model as released
        model = load_system(name, parts[2]) if len(parts) > 2 else JointB1.load_export(J / "stage2/model.pt").eval()
        base = released().eval()
        plain = dict(base.named_parameters())
        with torch.no_grad():
            for n, p in model.net.named_parameters():
                if n.startswith("audio_tokenizer") or n not in plain or plain[n].shape != p.shape:
                    continue
                p.mul_(alpha).add_(plain[n].to(device=p.device, dtype=p.dtype), alpha=1. - alpha)
        del base, plain
        return model.requires_grad_(False).eval()
    if spec.startswith("ec3:"):
        # 'ec3:<E run folder>[:<scale>]' = an E run (LoRA + conditioner + planner trained on frozen c3, soft prompts installed), the LoRA at <scale> (1 = as trained)
        from dx_e_load import load_e
        parts = spec.split(":")
        return load_e(parts[1], float(parts[2]) if len(parts) > 2 else 1.0)
    if spec.startswith(("c3blend:", "c3blendnp:")):
        # 'c3blend:<alpha>:<base spec>' = alpha * (base Joint-format model) + (1 - alpha) * c3, where c3 is the final pipeline's OmniVoice generator (OmniVoice + the team's LoRA
        # adapter at blend-back 0.75; part2_codebook_train read only, checkpoint copied to p2_final_emotion_20261201) and c3's per-language soft prompts are installed
        # (strength 0.75 on the deep layers, as in his loader).  'c3blendnp:' = the same weights without the soft prompts.  alpha 0 = c3's generator under B1's conditioner.
        import sys
        kind, a, base = spec.split(":", 2)
        alpha = float(a)
        from p2bench import patch_torchaudio_io
        patch_torchaudio_io()
        sys.path.insert(0, P2_TRAIN)
        from control3c import Control
        from train.pilots.guide import load_model_beta
        ckpt = R / "p2_final_emotion_20261201/c3_strong_long/checkpoint-50000"
        original_attach = Control.attach
        if kind == "c3blend":
            from train.omnivoice.prompts import LanguagePrompts, install

            def attach(self, net):                           # soft prompts first, so the conditioner's input hooks wrap them (not the other way round)
                prompts = LanguagePrompts.load(ckpt / "prompts", net)
                with torch.no_grad():
                    prompts.P[:, 1:] *= 0.75
                install(net, prompts)
                return original_attach(self, net)
            Control.attach = attach
        try:
            model = load_system(name, base)
        finally:
            Control.attach = original_attach
        c3 = load_model_beta(str(ckpt), 0.75).eval()
        c3p = dict(c3.named_parameters())
        with torch.no_grad():
            for n, p in model.net.named_parameters():
                if n.startswith("audio_tokenizer") or n not in c3p or c3p[n].shape != p.shape:
                    continue
                p.mul_(alpha).add_(c3p[n].to(device=p.device, dtype=p.dtype), alpha=1. - alpha)
        del c3, c3p
        return model.requires_grad_(False).eval()
    from dx_bho_train import initialize, load_delta
    model = initialize(J / "stage2/model.pt")
    saved = torch.load(Path(spec) / "teacher/delta.pt", map_location="cpu", weights_only=False)
    load_delta(model, saved["delta"])
    model.net.llm = model.net.llm.merge_and_unload(safe_merge=True)
    return model.requires_grad_(False).eval()


def main(work, rank, world):
    import soundfile as sf
    import torch
    from b1_delivery_eval import score as judge_audio
    from b1_final_listening import Worker
    from gap_cer_hi import cer as gap_cer
    from p2bench import MODELS, load16
    from speechbrain.inference.speaker import EncoderClassifier

    systems = [s.split("=", 1) if "=" in s else (s, s) for s in os.environ["DX_SYSTEMS"].split("+")]
    cases = json.loads((BH / "cases.json").read_text(encoding="utf-8"))
    cases = [c for n, c in enumerate(cases) if n % world == rank]
    folder = work / "eval"
    gen = folder / "audio_bho"
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    clips = []                                                # (item, system name, path)
    for name, spec in systems:
        guide = None
        if "@g" in spec:                                      # '<run dir>@g1.0' = that system with emotion guidance 1.0 added
            spec, guide = spec.split("@g")
            guide = float(guide)
        model = load_system(name, spec)
        if guide:
            import dx_emoguide
            dx_emoguide.attach(model, guide)
        for c in cases:
            ref = str(BH / c["ref"])
            gen_ref = f"{os.environ['DX_REF_DIR']}/{c['id']}_neutral.flac" if os.environ.get("DX_REF_DIR") else ref      # c3 on the input side
            stats = model._enrollment_stats(gen_ref).clone()
            stats[0] = (stats[0] - 7) / 8
            stats[1:] = (stats[1:] - model.enrollment_norm[0]) / model.enrollment_norm[1]
            text = model._text_features(c["text"]).unsqueeze(0).cuda()
            for emotion in EMO:
                x = dict(text=text, regs=stats.unsqueeze(0).cuda(), labels=torch.tensor([EMO.index(emotion)], device="cuda"))
                for lang, mode in DELIVERY:
                    sysname = f"{name}__{lang}_{mode}"
                    key = f"{c['id']}_{emotion}"
                    dest = gen / sysname / f"{key}.flac"
                    if not dest.is_file():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        row = dict(text=c["text"], emotion=emotion, lang=lang, ref=gen_ref, ref_text=c["text"] if gen_ref != ref else c["ref_text"], seed=c["seed"])
                        y = np.asarray(model.generate(row, x, mode=mode), dtype=np.float32).reshape(-1)
                        tmp = dest.with_suffix(".part.flac")
                        sf.write(tmp, y, 24000, subtype="PCM_16")
                        tmp.replace(dest)
                    item = dict(key=key, id=key, spk=c["spk"], lang="hi", text=c["text"], ref=ref, ref_text=c["ref_text"], seed=c["seed"], emotion=emotion,
                                enrollment="native", actor=str(BH / c["actor"]))
                    clips.append((item, sysname, dest))
        print(f"rank {rank}: rendered {name}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for c in cases:                                            # the real conversational recording of the same line, as a reference value
        item = dict(key=c["id"], id=c["id"], spk=c["spk"], lang="hi", text=c["text"], ref=str(BH / c["ref"]), ref_text=c["ref_text"], seed=c["seed"],
                    emotion="neutral", enrollment="native", actor=None)
        clips.append((item, "real_recording", BH / c["actor"]))
        plain = BH / "audio" / "plain" / f"{c['id']}.flac"            # plain OmniVoice (no emotion model), language id 'hi', from GPT's frozen render
        if plain.is_file():
            clips.append((dict(item, key=f"{c['id']}_neutral", id=f"{c['id']}_neutral"), "plain_omnivoice", plain))

    meta = json.loads((folder / "judge.json").read_text(encoding="utf-8"))
    meta["held_out"] = sorted(set(meta["held_out"]) | {c["spk"] for c in cases})
    (folder / "judge.json").write_text(json.dumps(meta), encoding="utf-8")
    groups = defaultdict(list)
    for item, system, path in clips:
        groups["hi"].append((item, system, path))
    scorer = Worker.__new__(Worker)
    scorer.scorer = scorer.decoder = None
    scored = scorer.score(folder, groups, dict(adapter_sha256=None, conditioner_sha256=None, predictor_sha256=None))
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    requests = [dict(**{k: s[k] for k in ("key", "spk", "sha256")}, arm=s["mode"], file=s["path"], diagnosis=False) for s in scored]
    tag = os.environ.get("DX_TAG", "")
    cache = f"bhobench_judge_{tag}{rank}_{world}.json"
    judge_audio(folder, requests, cache_name=cache)
    measured = json.loads((folder / cache).read_text(encoding="utf-8"))
    src = str(MODELS / "spkrec-ecapa-voxceleb")
    ec = EncoderClassifier.from_hparams(source=src, savedir=tempfile.mkdtemp(), overrides={"pretrained_path": src}, run_opts={"device": "cuda"})
    memo = {}

    def emb(path):
        if path not in memo:
            with torch.no_grad():
                memo[path] = torch.nn.functional.normalize(ec.encode_batch(torch.from_numpy(load16(path)).float()[None].cuda()).reshape(-1), dim=0).cpu()
        return memo[path]

    for s in scored:
        s.update(heads=measured[s["sha256"]]["heads"], gap_cer=gap_cer(s["text"], s["hypothesis"]),
                 ecapa=float(emb(s["path"]) @ emb(s["ref"])))
    (folder / f"bhobench_scores_{tag}{rank}_{world}.json").write_text(json.dumps(scored, ensure_ascii=False), encoding="utf-8")
    print(f"rank {rank}: scored {len(scored)} clips", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
