"""Step 5: OmniVoice synthesis with our LoRA adapter and language prompt vectors.

load_model: OmniVoice (fp16, no ASR) + the adapter with every LoRA scaling multiplied by ADAPTER_BETA (blend-back
0.75) and merged; the deep language prompts' additive terms (layers >= 1) are multiplied by the same beta, their
layer-0 embeddings kept. generate_long: the text split into chunks (chunking.split_text); chunk i generated with
torch.manual_seed(seed + i), plain OmniVoice generation with the joined prompt (num_step 32, denoise=True, speed 1
by default); chunks joined with exact-zero pauses. A requested speed s != 1 (pace control, an optional direction) is
passed to OmniVoice and scales the chunk length estimate by 1/s (chunks of at most MAX_W * s weight units), so a chunk
stays at most MAX_SEC seconds long; speed 1 leaves every call unchanged.
"""
from pathlib import Path

import numpy as np

from include import config as C
from src.inference.chunking import bridge, chunk_seeds, split_text


def load_model(weights_dir, beta=C.ADAPTER_BETA, device='cuda'):
    import torch
    from omnivoice import OmniVoice
    model = OmniVoice.from_pretrained(str(C.MODEL['omnivoice']), device_map=device, dtype=torch.float16,
                                      load_asr=False)
    if not weights_dir or beta == 0:
        return model.eval()
    weights_dir = Path(weights_dir)
    from peft import PeftModel
    pm = PeftModel.from_pretrained(model.llm, str(weights_dir / 'adapter'))
    for _, m in pm.named_modules():
        if hasattr(m, 'scaling') and isinstance(m.scaling, dict):
            for k in m.scaling:
                m.scaling[k] *= beta
    model.llm = pm.merge_and_unload()
    if (weights_dir / 'prompts').exists():
        from include.omnivoice_prompts import LanguagePrompts, install
        p = LanguagePrompts.load(weights_dir / 'prompts', model)
        with torch.no_grad():
            p.P[:, 1:] *= beta
        install(model, p)
    return model.eval()


def generate_long(model, text, lang, voice_prompt, seed, speed=C.SPEED):
    """-> (bridged waveform at 24 kHz with exact-zero pauses, [(chunk text, pause)])."""
    import torch
    parts = split_text(text, C.MAX_W * speed)
    out = []
    for (t, _), s in zip(parts, chunk_seeds(seed, len(parts))):
        torch.manual_seed(s)
        with torch.inference_mode():
            w = model.generate(text=t, language=lang, voice_clone_prompt=voice_prompt, denoise=C.DENOISE_FLAG,
                               num_step=C.NUM_STEP, speed=speed)[0]
        out.append(np.asarray(w, dtype=np.float32).squeeze())
    return bridge(out, [p for _, p in parts]), parts
