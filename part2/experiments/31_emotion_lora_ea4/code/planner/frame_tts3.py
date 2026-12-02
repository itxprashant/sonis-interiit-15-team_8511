"""Version-3 emotion conditioner for OmniVoice: ESD + CREMA-D, four emotions, a tag that is actually used (28 November 2026).

Version 2 (frame_tts2.py) trained on 361 CREMA-D pairs for 600 updates. Its emotion tag ended up tiny (vector norm 0.21 against 1.6
for the pitch input and about 4.3 for the embeddings), and a wrong tag, no tag and the right tag gave the same audio. Changes:
  data      ~7,000 emotional/neutral pairs from ESD plus CREMA-D (make_train3.py), four emotions including sad, sampled 40% CREMA-D
            and 60% ESD; the pitch/loudness/tilt features and the targets are unchanged
  tag       one learned vector per emotion, initialised at norm TAG_NORM (comparable to the pitch input) instead of zero, no weight
            decay, ten times the learning rate; tag kept in 90% of emotional updates
  dropout   pitch kept in only 50% and loudness+tilt in 50% of emotional updates (independently), so a quarter of the updates give
            the tag alone and the tag has to carry the emotion; at generation the tag alone is then a usable control
Only the joint conditioner is trained (pitch + loudness shape + tilt, each group optional), one run.
gen renders arms on the 48 CREMA-D evaluation items (the same items, enrollments and seeds as the earlier run) and a tag-only
listening set for happy, angry and sad on one item per voice.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

from adapter import model
from frame_tts2 import Control as BaseControl
from plan_frames import Plan, build_plan, clip_loudness, frame_prosody, reference_stats
from tracks import SR, load_pitch, median, to_frames, waveform

EMOTIONS = ("neutral", "happy", "angry", "sad")
TAG_NORM = 2.0
# arm -> (pitch plan, loudness-and-tilt plan, tag): plans None/"avg"/"plan"/"oracle"; tag "right", "wrong" (happy<->angry) or "none"
ARMS = {
    "N_label": (None, None, "right"), "N_avg": ("avg", "avg", "right"), "N_plan": ("plan", "plan", "right"),
    "N_oracle": ("oracle", "oracle", "right"), "N_label_wrong": (None, None, "wrong"),
    "N_oracle_wrong": ("oracle", "oracle", "wrong"), "N_oracle_notag": ("oracle", "oracle", "none"),
}
LISTEN = {"happy_tag": 1, "angry_tag": 2, "sad_tag": 3}


class Control(BaseControl):
    """frame_tts2.Control with four tag vectors that start large. Index 0 (neutral) means no tag and is never used."""

    def __init__(self, width, joint=True):
        super().__init__(width, joint)
        torch.manual_seed(20261128)
        tags = torch.randn(len(EMOTIONS), width)
        tags = tags / tags.norm(dim=1, keepdim=True) * TAG_NORM
        tags[0] = 0
        self.label = nn.Parameter(tags)


def train(work, steps):
    from peft import LoraConfig, get_peft_model

    net = model(training=True)
    net.requires_grad_(False)
    torch.manual_seed(20261128)
    net.llm = get_peft_model(net.llm, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0, target_modules=["q_proj", "v_proj", "o_proj"], bias="none"))
    net.train()
    controls = Control(net.config.llm_config.hidden_size).to(net.device)
    controls.attach(net)
    lora = [p for p in net.parameters() if p.requires_grad]
    heads = [p for n, p in controls.named_parameters() if n != "label"]
    optimizer = torch.optim.AdamW([dict(params=lora + heads, lr=3e-4, weight_decay=.01),
                                   dict(params=[controls.label], lr=3e-3, weight_decay=0.0)])
    rows = json.loads((work / "train3.json").read_text())
    pools = {c: {e: [r for r in rows if r["corpus"] == c and r["emotion"] == e] for e in EMOTIONS[1:]} for c in ("crema", "esd")}
    neutral_pool = {c: [r for r in rows if r["corpus"] == c] for c in ("crema", "esd")}
    for c in pools:
        if not neutral_pool[c] or any(not v for v in pools[c].values()):
            raise ValueError(f"Missing pairs for {c}: { {e: len(v) for e, v in pools[c].items()} }")
    prompts, targets, clips = {}, {}, {}
    pitch_dt = net.audio_tokenizer.config.hop_length * 1000 / SR
    rng, mix = random.Random(20261128), random.Random(20261129)

    def clip(path):
        if path not in clips:
            frames = frame_prosody(waveform(path))
            clips[path] = frames, reference_stats(frames)
        return clips[path]

    print(f"training J3: {len(rows)} pairs over {len({r['spk'] for r in rows})} voices, {steps} updates, tag norm {TAG_NORM}", flush=True)
    for step in range(1, steps + 1):
        emotion = EMOTIONS[(step - 1) % len(EMOTIONS)]
        corpus = "crema" if rng.random() < .4 else "esd"
        row = rng.choice(neutral_pool[corpus] if emotion == "neutral" else pools[corpus][emotion])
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
        try:
            centre = median(load_pitch(work, row["ref"]))
        except ValueError:            # an enrollment with fewer than eight voiced frames: draw another pair
            continue
        keep_pitch = step == 1 or rng.random() >= (.2 if emotion == "neutral" else .5)
        keep_loud = step == 1 or mix.random() >= (.3 if emotion == "neutral" else .5)
        plan = Plan()
        if keep_pitch:
            plan.pitch = to_frames(load_pitch(work, raw), count, centre, pitch_dt)
        if keep_loud:
            plan.loud, plan.tilt = clip_loudness(clip(raw)[0], clip(row["ref"])[1], count, pitch_dt)
        controls.provider = (lambda n, plan=plan: plan) if plan else None
        controls.emotion = EMOTIONS.index(emotion) if (emotion == "neutral" or rng.random() >= .10) else 0
        batch = net._prepare_inference_inputs(row["text"], count, ref_text, ref.to(net.device), row["lang"])
        ids = batch["input_ids"]
        target = ids[:, :, -count:]
        hidden = torch.rand(count, device=net.device) < rng.uniform(.4, 1)
        hidden[0] = True
        target[:, :, ~hidden] = tokens[:, ~hidden]
        labels = torch.full_like(ids, -100)
        labels[:, :, -count:][:, :, hidden] = tokens[:, hidden]
        batch["attention_mask"] = torch.ones((1, 1, ids.size(-1), ids.size(-1)), dtype=torch.bool, device=net.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(**batch, labels=labels).loss
        if not math.isfinite(loss.item()):
            raise ArithmeticError(f"Nonfinite loss at step {step}")
        loss.backward()
        if step == 1:
            for label, head in (("pitch", controls.pitch), ("loudness", controls.loud)):
                norm = head[-1].weight.grad.norm()
                if not norm.isfinite() or norm.item() == 0:
                    raise RuntimeError(f"No {label} projection gradient on the first update")
        torch.nn.utils.clip_grad_norm_(lora + heads + [controls.label], 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 200 == 0 or step == steps:
            tags = [round(float(v), 2) for v in controls.label.detach().norm(dim=1)]
            print(f"J3 adapter {step}/{steps}: loss {loss.item():.4f}, tag norms {tags}", flush=True)
        if step % 1000 == 0 and step < steps:     # a crash later in a long run keeps the last thousand
            part = work / "adapter_J3_partial"
            net.llm.save_pretrained(part)
            torch.save(controls.state_dict(), part / "condition.pt")
    save = work / "adapter_J3"
    net.llm.save_pretrained(save)
    torch.save(controls.state_dict(), save / "condition.pt")


def generate(work):
    from peft import PeftModel

    items = json.loads((work / "eval.json").read_text())
    plans = json.loads((work / "plans.json").read_text())
    written, refs = [], {}

    def enrollment(path):
        if path not in refs:
            refs[path] = median(load_pitch(work, path)), reference_stats(frame_prosody(waveform(path)))
        return refs[path]

    net = model().eval()
    save = work / "adapter_J3"
    net.llm = PeftModel.from_pretrained(net.llm, save)
    controls = Control(net.config.llm_config.hidden_size).to(net.device).eval()
    controls.load_state_dict(torch.load(save / "condition.pt", map_location=net.device, weights_only=True))
    controls.attach(net)

    def render(it, dest):
        torch.manual_seed(it["seed"])
        with torch.inference_mode():
            sound = net.generate(text=it["text"], language=it["lang"], ref_audio=it["ref"], ref_text=it["ref_text"])[0]
        y = np.asarray(sound, dtype=np.float32).reshape(-1)
        if y.size < SR // 5 or not np.isfinite(y).all():
            raise ValueError(f"Invalid output {dest}")
        sf.write(dest, y, SR)
        written.append(dest)

    for arm, (pitch_source, loud_source, tag) in ARMS.items():
        dest = work / "gen" / arm
        dest.mkdir(parents=True, exist_ok=True)
        for it in items:
            path = dest / f"{it['id']}.wav"
            if path.is_file():
                written.append(path)
                continue
            right = EMOTIONS.index(it["emotion"])
            controls.emotion = {"right": right, "none": 0, "wrong": {1: 2, 2: 1}[right]}[tag]
            centre, ref = enrollment(it["ref"])
            if pitch_source or loud_source:
                controls.provider = (lambda n, e=plans[it["id"]], c=centre, r=ref: build_plan(e, pitch_source, loud_source, n, c, r))
            else:
                controls.provider = None
            render(it, path)
            if controls.provider is not None and not controls.curve:
                raise ValueError(f"Conditioning was not applied to {arm}/{it['id']}")
        print(f"generated {arm}: {len(items)} clips", flush=True)
    first = {}
    for it in items:
        first.setdefault(it["spk"], it)
    for name, tag in LISTEN.items():
        dest = work / "listen" / name
        dest.mkdir(parents=True, exist_ok=True)
        controls.emotion, controls.provider = tag, None
        for it in first.values():
            render(it, dest / f"{it['id']}.wav")
        print(f"listening set {name}: {len(first)} clips", flush=True)
    (work / "generated.json").write_text(json.dumps(sorted(map(str, written))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "gen"))
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=4000)
    a = p.parse_args()
    train(a.work, a.steps) if a.mode == "train" else generate(a.work)
