"""Small direct OmniVoice emotion adapter trained on real matched utterances."""

import argparse
import json
import math
import random
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


ROOT = Path("<ROOT>")
MOD = ROOT / "models/omnivoice"
EMOTIONS = ("neutral", "happy", "angry")


def model(training=False):
    from omnivoice import OmniVoice
    dtype = torch.bfloat16 if training else torch.float16
    return OmniVoice.from_pretrained(str(MOD), device_map="cuda:0", dtype=dtype)


def condition(net, table, state):
    original = net._prepare_embed_inputs
    marker = net.text_tokenizer.convert_tokens_to_ids("<|lang_end|>")

    def embed(self, input_ids, audio_mask):
        got = original(input_ids, audio_mask)
        which, scale = state
        if not scale:
            return got
        selected = (input_ids[:, 0] == marker) & ~audio_mask
        delta = (table[which] * scale).to(got.dtype)
        return got + selected.unsqueeze(-1) * delta

    net._prepare_embed_inputs = types.MethodType(embed, net)


def device_prompt(net, path, text):
    return net.create_voice_clone_prompt(ref_audio=path, ref_text=text)


def train(work, steps):
    from peft import LoraConfig, get_peft_model

    net = model(training=True)
    net.requires_grad_(False)
    torch.manual_seed(20261124)
    net.llm = get_peft_model(net.llm, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "o_proj"], bias="none"))
    net.train()
    table = torch.nn.Parameter(torch.zeros(3, net.config.llm_config.hidden_size, device=net.device))
    state = [0, 0.0]
    condition(net, table, state)
    params = [p for p in net.parameters() if p.requires_grad] + [table]
    opt = torch.optim.AdamW(params, lr=3e-4)
    rows = json.loads((work / "train.json").read_text())
    by_emotion = {e: [r for r in rows if r["emotion"] == e] for e in EMOTIONS[1:]}
    if not all(by_emotion.values()):
        raise ValueError("Both labeled training classes are required")
    rng = random.Random(20261124)
    cache = {}

    def prompt(path, text):
        if path not in cache:
            with torch.no_grad():
                p = device_prompt(net, path, text)
                cache[path] = (p.ref_audio_tokens.cpu(), p.ref_text)
        codes, transcript = cache[path]
        return codes.to(net.device), transcript

    for step in range(1, steps + 1):
        emotion = EMOTIONS[step % 3]
        row = rng.choice(rows if emotion == "neutral" else by_emotion[emotion])
        reference, ref_text = prompt(row["ref"], row["ref_text"])
        target, _ = prompt(row["neutral" if emotion == "neutral" else "emotional"], row["text"])
        if target.ndim != 2 or not target.shape[1]:
            raise ValueError(f"Unexpected target token shape: {target.shape}")
        batch = net._prepare_inference_inputs(row["text"], target.shape[1], ref_text, reference, row["lang"])
        ids = batch["input_ids"]
        target_slots = ids[:, :, -target.shape[1]:]
        ratio = rng.uniform(0.4, 1.0)
        mask = torch.rand(target.shape[1], device=net.device) < ratio
        mask[0] = True
        target_slots[:, :, ~mask] = target[:, ~mask]
        label = torch.full_like(ids, -100)
        label[:, :, -target.shape[1]:][:, :, mask] = target[:, mask]
        batch["attention_mask"] = torch.ones((1, 1, ids.shape[-1], ids.shape[-1]),
                                             dtype=torch.bool, device=net.device)
        state[:] = [EMOTIONS.index(emotion), float(emotion != "neutral")]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(**batch, labels=label).loss
        if not math.isfinite(loss.item()):
            raise ArithmeticError(f"Nonfinite loss at {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step <= 2 or step % 20 == 0:
            print(f"step={step} {emotion} loss={loss.item():.4f}", flush=True)
    save = work / "adapter"
    net.llm.save_pretrained(save)
    torch.save(table.detach().cpu(), save / "emotion_table.pt")


def generate(work, split, tag, scale):
    net = model().eval()
    if tag != "plain":
        from peft import PeftModel
        save = work / "adapter"
        net.llm = PeftModel.from_pretrained(net.llm, save)
        table = torch.load(save / "emotion_table.pt", weights_only=True).to(net.device)
        state = [0, 0.0]
        condition(net, table, state)
    rows = json.loads((work / f"{split}.json").read_text())
    dest = work / split / tag
    dest.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            path = dest / f"{row['id']}.wav"
            if path.is_file():
                continue
            torch.manual_seed(row["seed"])
            if tag != "plain":
                state[:] = [EMOTIONS.index(row["emotion"]), scale]
            wav = net.generate(text=row["text"], language=row["lang"], ref_audio=row["ref"], ref_text=row["ref_text"])[0]
            wav = np.asarray(wav, dtype=np.float32).reshape(-1)
            if wav.size < 4800 or not np.isfinite(wav).all():
                raise ValueError(f"Invalid generation {row['id']}")
            sf.write(path, wav, 24000)
    print(f"complete {split}/{tag}: {len(rows)} clips")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "gen"))
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--split", choices=("dev", "lock"), default="dev")
    p.add_argument("--tag", default="plain")
    p.add_argument("--scale", type=float, default=1.0)
    a = p.parse_args()
    if a.mode == "train":
        train(a.work, a.steps)
    else:
        generate(a.work, a.split, a.tag, a.scale)
