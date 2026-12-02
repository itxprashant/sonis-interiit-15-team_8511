"""Condition OmniVoice target codec frames on speaker-relative pitch, and optionally loudness and spectral tilt.

Two conditioners are trained with the same data, seed, batches and number of updates:
  P  pitch only (the earlier recipe: label tag plus a pitch projection)
  J  pitch, plus a second projection that takes loudness SHAPE (dB per codec frame, utterance mean removed:
     OmniVoice fixes overall level itself, see plan_frames.py) and spectral tilt (dB, constant)
Each feature group is dropped at random during training, so a trained J can be asked for pitch alone, loudness and
tilt alone, both, or neither. Generation covers every arm in ARMS on the evaluation items from make_plans.py.
"""

import argparse
import json
import math
import random
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

from adapter import model
from plan_frames import Plan, build_plan, clip_loudness, frame_prosody, reference_stats
from tracks import SR, load_pitch, median, to_frames, waveform

EMOTIONS = ("neutral", "happy", "angry")

# arm -> (conditioner, pitch plan, loudness-and-tilt plan); a plan is None, "avg", "plan" or "oracle"
ARMS = {
    "P_label": ("P", None, None), "P_avg": ("P", "avg", None), "P_plan": ("P", "plan", None),
    "P_oracle": ("P", "oracle", None),
    "J_label": ("J", None, None), "J_avg": ("J", "avg", "avg"), "J_plan": ("J", "plan", "plan"),
    "J_oracle": ("J", "oracle", "oracle"), "J_plan_pitch": ("J", "plan", None),
    "J_plan_lt": ("J", None, "plan"), "J_avg_lt": ("J", None, "avg"), "J_oracle_lt": ("J", None, "oracle"),
}


def projection(inputs, width):
    net = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, width))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Control(nn.Module):
    def __init__(self, width, joint):
        super().__init__()
        self.label = nn.Parameter(torch.zeros(3, width))
        self.pitch = projection(4, width)
        self.loud = projection(3, width) if joint else None
        self.provider = None
        self.curve = None
        self.emotion = 0

    def attach(self, net):
        original_embed = net._prepare_embed_inputs
        original_prep = net._prepare_inference_inputs
        marker = net.text_tokenizer.convert_tokens_to_ids("<|lang_end|>")

        def prepare(_, text, num_target_tokens, *args, **kwargs):
            self.curve = self.provider(num_target_tokens) if self.provider is not None else None
            return original_prep(text, num_target_tokens, *args, **kwargs)

        def embed(_, input_ids, audio_mask):
            result = original_embed(input_ids, audio_mask)
            tag = (input_ids[:, 0] == marker) & ~audio_mask
            if self.emotion:
                result = result + tag.unsqueeze(-1) * self.label[self.emotion].to(result.dtype)
            plan = self.curve
            if not plan:
                return result
            conditional = tag.any(1).nonzero(as_tuple=True)[0]
            if len(conditional) != 1:
                raise RuntimeError(f"Expected one conditional utterance, found {len(conditional)}")
            idx = int(conditional[0])
            count = len(plan.pitch) if plan.pitch is not None else len(plan.loud)
            positions = audio_mask[idx].nonzero(as_tuple=True)[0][-count:]
            if len(positions) != count:
                raise RuntimeError("Conditioning frames do not fit the target audio slots")
            residual = 0
            if plan.pitch is not None:
                c = torch.as_tensor(plan.pitch, device=result.device, dtype=torch.float32)
                f, v = c.unbind(1)
                velocity = torch.cat((f[:1] * 0, (f[1:] - f[:-1]) * v[1:] * v[:-1]))
                residual = residual + self.pitch(torch.stack((f / 8, v, velocity / 4, torch.ones_like(v)), 1))
            if plan.loud is not None:
                if self.loud is None:
                    raise RuntimeError("This conditioner has no loudness projection")
                l = torch.as_tensor(plan.loud, device=result.device, dtype=torch.float32)
                t = torch.full_like(l, float(plan.tilt))
                residual = residual + self.loud(torch.stack((l / 6, t / 6, torch.ones_like(l)), 1))
            output = result.clone()
            output[idx, positions] = output[idx, positions] + residual.to(result.dtype)
            return output

        net._prepare_inference_inputs = types.MethodType(prepare, net)
        net._prepare_embed_inputs = types.MethodType(embed, net)


def train(work, steps, name):
    from peft import LoraConfig, get_peft_model

    joint = name == "J"
    net = model(training=True)
    net.requires_grad_(False)
    torch.manual_seed(20261125)
    net.llm = get_peft_model(net.llm, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0, target_modules=["q_proj", "v_proj", "o_proj"], bias="none"))
    net.train()
    controls = Control(net.config.llm_config.hidden_size, joint).to(net.device)
    controls.attach(net)
    trainable = [p for p in net.parameters() if p.requires_grad] + list(controls.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=.01)
    rows = json.loads((work / "train.json").read_text())
    dataset = {e: [r for r in rows if r["emotion"] == e] for e in EMOTIONS[1:]}
    dataset["neutral"] = rows
    prompts, targets, clips = {}, {}, {}
    pitch_dt = net.audio_tokenizer.config.hop_length * 1000 / SR
    rng = random.Random(20261125)         # identical draws for P and J
    mix = random.Random(20261127)         # only J reads this, so it cannot change the batches

    def clip(path):
        if path not in clips:
            frames = frame_prosody(waveform(path))
            clips[path] = frames, reference_stats(frames)
        return clips[path]

    print(f"training {name}: {len(rows)} pairs over {len({r['spk'] for r in rows})} voices, {steps} updates", flush=True)
    for step in range(1, steps + 1):
        emotion = EMOTIONS[(step - 1) % 3]
        row = rng.choice(dataset[emotion])
        raw = row["neutral"] if emotion == "neutral" else row["emotional"]
        with torch.no_grad():
            if row["ref"] not in prompts:
                p = net.create_voice_clone_prompt(ref_audio=row["ref"], ref_text=row["ref_text"])
                prompts[row["ref"]] = p.ref_audio_tokens.cpu(), p.ref_text
            ref, ref_text = prompts[row["ref"]]
            if raw not in targets:
                y = torch.from_numpy(waveform(raw))
                p = net.create_voice_clone_prompt(ref_audio=(y, SR), ref_text=row["text"], preprocess_prompt=False)
                targets[raw] = p.ref_audio_tokens.cpu()
            tokens = targets[raw].to(net.device)
        count = tokens.shape[1]
        centre = median(load_pitch(work, row["ref"]))
        keep_pitch = step == 1 or rng.random() >= .20
        keep_loud = joint and (step == 1 or mix.random() >= .30)
        plan = Plan()
        if keep_pitch:
            plan.pitch = to_frames(load_pitch(work, raw), count, centre, pitch_dt)
        if keep_loud:
            plan.loud, plan.tilt = clip_loudness(clip(raw)[0], clip(row["ref"])[1], count, pitch_dt)
        controls.provider = (lambda n, plan=plan: plan) if plan else None
        controls.emotion = EMOTIONS.index(emotion) if rng.random() >= .15 else 0
        batch = net._prepare_inference_inputs(row["text"], count, ref_text, ref.to(net.device), row["lang"])
        ids = batch["input_ids"]
        target = ids[:, :, -count:]
        hidden = torch.rand(count, device=net.device) < rng.uniform(.4, 1)
        hidden[0] = True
        target[:, :, ~hidden] = tokens[:, ~hidden]
        labels = torch.full_like(ids, -100)
        labels[:, :, -count:][:, :, hidden] = tokens[:, hidden]
        batch["attention_mask"] = torch.ones((1, 1, ids.size(-1), ids.size(-1)),
                                             dtype=torch.bool, device=net.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(**batch, labels=labels).loss
        if not math.isfinite(loss.item()):
            raise ArithmeticError(f"Nonfinite loss at step {step}")
        loss.backward()
        if step == 1:
            for label, head in (("pitch", controls.pitch), ("loudness", controls.loud)):
                if head is None:
                    continue
                norm = head[-1].weight.grad.norm()
                if not norm.isfinite() or norm.item() == 0:
                    raise RuntimeError(f"No {label} projection gradient on the first update")
                print(f"{label} projection initial gradient: {norm.item():.6f}", flush=True)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 40 == 0 or step == steps:
            print(f"{name} adapter {step}/{steps}: {loss.item():.4f}", flush=True)
    save = work / f"adapter_{name}"
    net.llm.save_pretrained(save)
    torch.save(controls.state_dict(), save / "condition.pt")


def generate(work, only=None, denoise=True, suffix=""):
    """only: optional set of arm names; other arms are skipped (the language panel needs plain, J_avg and J_plan).
    denoise: whether OmniVoice prepends its <|denoise|> token to the prompt (True is the library default and what every earlier run used);
    suffix is added to the output folder name so a no-denoise run does not overwrite or reuse the default clips."""
    from peft import PeftModel

    items = json.loads((work / "eval.json").read_text())
    plans = json.loads((work / "plans.json").read_text())
    written = []
    refs = {}

    def enrollment(path):
        if path not in refs:
            refs[path] = median(load_pitch(work, path)), reference_stats(frame_prosody(waveform(path)))
        return refs[path]

    for variant in ("plain", "P", "J"):
        arms = {"plain": ("plain", None, None)} if variant == "plain" else {a: s for a, s in ARMS.items() if s[0] == variant}
        if only is not None:
            arms = {a: s for a, s in arms.items() if a in only}
            if not arms:
                continue
        todo = [(arm, it) for arm in arms for it in items if not (work / "gen" / (arm + suffix) / f"{it['id']}.wav").is_file()]
        if not todo:
            written += [work / "gen" / (arm + suffix) / f"{it['id']}.wav" for arm in arms for it in items]
            continue
        net = model().eval()
        controls = None
        if variant != "plain":
            save = work / f"adapter_{variant}"
            net.llm = PeftModel.from_pretrained(net.llm, save)
            controls = Control(net.config.llm_config.hidden_size, variant == "J").to(net.device).eval()
            controls.load_state_dict(torch.load(save / "condition.pt", map_location=net.device, weights_only=True))
            controls.attach(net)
        for arm, (_, pitch_source, loud_source) in arms.items():
            dest = work / "gen" / (arm + suffix)
            dest.mkdir(parents=True, exist_ok=True)
            for it in items:
                path = dest / f"{it['id']}.wav"
                written.append(path)
                if path.is_file():
                    continue
                if controls is not None:
                    centre, ref = enrollment(it["ref"])
                    controls.emotion = EMOTIONS.index(it["emotion"])
                    if pitch_source or loud_source:
                        controls.provider = (lambda n, e=plans[it["id"]], c=centre, r=ref:
                                             build_plan(e, pitch_source, loud_source, n, c, r))
                    else:
                        controls.provider = None
                torch.manual_seed(it["seed"])
                with torch.inference_mode():
                    sound = net.generate(text=it["text"], language=it["lang"],
                                         ref_audio=it["ref"], ref_text=it["ref_text"], denoise=denoise)[0]
                y = np.asarray(sound, dtype=np.float32).reshape(-1)
                if y.size < SR // 5 or not np.isfinite(y).all():
                    raise ValueError(f"Invalid output {arm}/{it['id']}")
                if controls is not None and controls.provider is not None:
                    if not controls.curve:
                        raise ValueError(f"Conditioning was not applied to {arm}/{it['id']}")
                    asked = {k: v for k, v in (("pitch", controls.curve.pitch), ("loud", controls.curve.loud),
                                               ("tilt", controls.curve.tilt)) if v is not None}
                    np.savez(dest / f"{it['id']}.requested.npz", **asked)
                sf.write(path, y, SR)
            print(f"generated {arm}: {len(items)} clips", flush=True)
        del net, controls
        torch.cuda.empty_cache()
    (work / "generated.json").write_text(json.dumps(sorted(map(str, written))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "gen"))
    p.add_argument("work", type=Path)
    p.add_argument("--model", choices=("P", "J"), default="J")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--arms", help="gen only: comma-separated arm names to generate (default: all)")
    p.add_argument("--no-denoise", action="store_true", help="gen only: do not prepend OmniVoice's <|denoise|> token (default: prepended, as in every earlier run)")
    p.add_argument("--suffix", default="", help="gen only: appended to the output folder names under gen/")
    a = p.parse_args()
    if a.mode == "train":
        train(a.work, a.steps, a.model)
    else:
        generate(a.work, set(a.arms.split(",")) if a.arms else None, denoise=not a.no_denoise, suffix=a.suffix)
