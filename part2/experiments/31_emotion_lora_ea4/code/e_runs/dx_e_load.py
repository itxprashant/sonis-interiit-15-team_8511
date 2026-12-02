"""Model loading for the E runs (1 Dec 2026, agent 1): the Joint's conditioner and planner on top of c3's generator.
load_c3_joint(cls, checkpoint): `cls`.load_export(final Joint) with the generator weights replaced by c3 (OmniVoice + the team's LoRA, blend-back 0.75, merged) and c3's per-language soft
prompts installed BEFORE the conditioner's input hooks (so the hooks wrap the prompts).  c3 and the checkpoint are only read.
load_e(run_dir, scale): that model plus an E run's LoRA delta (scaled by `scale`, 1 = as trained) merged, with the run's conditioner and planner weights."""
import os
import sys
from pathlib import Path

import torch

R = Path("<ROOT>/t1_bench/runs")
C3 = R / "p2_final_emotion_20261201/c3_strong_long/checkpoint-50000"
P2_TRAIN = "<ROOT>/part2_codebook_train"
LORA = dict(r=16, lora_alpha=32, lora_dropout=0., target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none")


def base_dir(base=None):
    """The generator checkpoint folder (adapter/ + prompts/) the E run sits on: `base`, else env E_BASE, else c3."""
    return Path(base) if base else Path(os.environ.get("E_BASE") or C3)


def load_c3_joint(cls, checkpoint, prompts=True, base=None):
    BASE = base_dir(base)
    from p2bench import patch_torchaudio_io
    patch_torchaudio_io()
    if P2_TRAIN not in sys.path:
        sys.path.insert(0, P2_TRAIN)
    from control3c import Control
    from train.omnivoice.prompts import LanguagePrompts, install
    from train.pilots.guide import load_model_beta

    original = Control.attach

    def attach(self, net):
        if prompts:
            p = LanguagePrompts.load(BASE / "prompts", net)
            with torch.no_grad():
                p.P[:, 1:] *= 0.75
            p.requires_grad_(False)
            install(net, p)
        return original(self, net)

    Control.attach = attach
    try:
        model = cls.load_export(checkpoint)
    finally:
        Control.attach = original
    # transformers maps device_map="cuda" to cuda:$LOCAL_RANK (integrations/accelerate.py), but each training rank sees only its own GPU (as cuda:0)
    rank = os.environ.get("LOCAL_RANK")
    os.environ["LOCAL_RANK"] = "0"
    try:
        c3 = load_model_beta(str(BASE), 0.75).eval()
    finally:
        if rank is None:
            os.environ.pop("LOCAL_RANK", None)
        else:
            os.environ["LOCAL_RANK"] = rank
    cp = dict(c3.named_parameters())
    with torch.no_grad():
        for n, p in model.net.named_parameters():
            if n.startswith("audio_tokenizer") or n not in cp or cp[n].shape != p.shape:
                continue
            p.copy_(cp[n].to(device=p.device, dtype=p.dtype))
    del c3, cp
    torch.cuda.empty_cache()
    return model


def load_e(run, scale=1.0):
    from b1_joint_model import JointB1
    from peft import LoraConfig, get_peft_model
    J = R / "b1_joint_20261130_afshz68l"
    path = Path(run) if Path(run).is_file() else Path(run) / "delta.pt"                # a run folder (final delta.pt) or a file such as delta_ep1.pt
    blob = torch.load(path, map_location="cpu", weights_only=False)
    base = blob.get("signature", {}).get("e", {}).get("base") or None                   # runs after 2 Dec record the generator checkpoint they sit on; older ones are on c3
    model = load_c3_joint(JointB1, J / "stage2/model.pt", base=base)
    model.net.llm = get_peft_model(model.net.llm, LoraConfig(**LORA))
    saved = blob["delta"]
    scale = scale * float(blob.get("signature", {}).get("e", {}).get("lora_scale", 1.0))        # E3 was trained with the LoRA at 25%
    named = {n: p for n, p in model.named_parameters() if n in saved}
    if set(named) != set(saved):
        raise ValueError("E run delta does not match the model: " + str(sorted(set(saved) - set(named))[:3]))
    with torch.no_grad():
        for n, p in named.items():
            p.copy_(saved[n].to(p.dtype))
        if scale != 1.0:
            for _, m in model.net.llm.named_modules():
                if hasattr(m, "scaling") and isinstance(m.scaling, dict):
                    for k in m.scaling:
                        m.scaling[k] *= scale
    model.net.llm = model.net.llm.merge_and_unload(safe_merge=True)
    return model.requires_grad_(False).eval()
