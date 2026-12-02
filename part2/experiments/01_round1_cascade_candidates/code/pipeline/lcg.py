"""Language-contrastive guidance (LCG, arXiv 2609.01016) for OmniVoice 0.2.1.

OmniVoice's classifier-free guidance combines a conditional pass c (full prompt, target language tag)
and an unconditional pass u (target tokens only):  log p = c + γ(c − u).
LCG adds a contrast pass o: the same conditional input with the language tag swapped, and pushes
the output away from it:

    log p = c + γ(c − u) + λ(c − o)        (all terms are log-softmaxed logits; γ = guidance_scale)

Here o carries the enrollment's language tag (or "None"), applied over the whole utterance (the paper
localizes it to code-switched spans; our utterances are monolingual). λ = 0 runs OmniVoice's own code.

Usage:
    import lcg
    lcg.install(model)                       # once, after OmniVoice.from_pretrained
    with lcg.guidance(model, lam=4.0, contrast="en"):
        audio = model.generate(text=..., language="hi", voice_clone_prompt=...)
"""
import math
import types
from contextlib import contextmanager
from importlib.metadata import version

import torch

from omnivoice.models.omnivoice import OmniVoice, _get_time_steps, _gumbel_sample

OMNIVOICE_VERSION = "0.2.1"
_original = OmniVoice._generate_iterative


def install(model):
    """Route this model's decoding through the LCG loop (a no-op while no guidance() block is active)."""
    if version("omnivoice") != OMNIVOICE_VERSION:
        raise RuntimeError(f"lcg.py mirrors omnivoice {OMNIVOICE_VERSION}._generate_iterative; "
                           f"found {version('omnivoice')}, re-check the copy")
    model._lcg = None
    model._generate_iterative = types.MethodType(_generate_iterative_lcg, model)
    return model


@contextmanager
def guidance(model, lam, contrast):
    """lam: LCG strength λ. contrast: language id for the contrast pass, or None for the "None" tag."""
    if not isinstance(getattr(model, "_generate_iterative", None), types.MethodType) or \
            model._generate_iterative.__func__ is not _generate_iterative_lcg:
        raise RuntimeError("call lcg.install(model) first")
    model._lcg = (float(lam), contrast)
    try:
        yield model
    finally:
        model._lcg = None


def _generate_iterative_lcg(self, task, gen_config):
    """OmniVoice._generate_iterative (0.2.1) with a third block of B rows for the contrast pass."""
    if not self._lcg or self._lcg[0] == 0:
        return _original(self, task, gen_config)
    lam, contrast = self._lcg

    B = task.batch_size
    C = self.config.num_audio_codebook
    mask_id = self.config.audio_mask_id
    t_lens = task.target_lens

    def prep(i, lang):
        return self._prepare_inference_inputs(task.texts[i], t_lens[i], task.ref_texts[i], task.ref_audio_tokens[i],
                                              lang, task.instructs[i], gen_config.denoise)

    cond = [prep(i, task.langs[i]) for i in range(B)]
    other = [prep(i, contrast) for i in range(B)]
    c_lens = [x["input_ids"].size(2) for x in cond]
    o_lens = [x["input_ids"].size(2) for x in other]
    L = max(c_lens + o_lens)

    # Rows: conditional i, unconditional B + i, contrast 2B + i.
    batch_input_ids = torch.full((3 * B, C, L), mask_id, dtype=torch.long, device=self.device)
    batch_audio_mask = torch.zeros((3 * B, L), dtype=torch.bool, device=self.device)
    batch_attention_mask = torch.zeros((3 * B, 1, L, L), dtype=torch.bool, device=self.device)

    def fill(row, inp, n):
        batch_input_ids[row, :, :n] = inp["input_ids"][0, :, -n:]
        batch_audio_mask[row, :n] = inp["audio_mask"][0, -n:]
        batch_attention_mask[row, :, :n, :n] = True
        if n < L:
            pad = torch.arange(n, L, device=self.device)
            batch_attention_mask[row, :, pad, pad] = True

    for i in range(B):
        fill(i, cond[i], c_lens[i])
        fill(B + i, cond[i], t_lens[i])
        fill(2 * B + i, other[i], o_lens[i])

    tokens = torch.full((B, C, max(t_lens)), mask_id, dtype=torch.long, device=self.device)

    timesteps = _get_time_steps(t_start=0.0, t_end=1.0, num_step=gen_config.num_step,
                                t_shift=gen_config.t_shift).tolist()
    schedules = []
    for t_len in t_lens:
        total_mask = t_len * C
        rem = total_mask
        sched = []
        for step in range(gen_config.num_step):
            num = rem if step == gen_config.num_step - 1 else min(
                math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem)
            sched.append(int(num))
            rem -= int(num)
        schedules.append(sched)

    layer_ids = torch.arange(C, device=self.device).view(1, -1, 1)
    gamma = gen_config.guidance_scale

    for step in range(gen_config.num_step):
        batch_logits = self(input_ids=batch_input_ids, audio_mask=batch_audio_mask,
                            attention_mask=batch_attention_mask).logits.to(torch.float32)

        for i in range(B):
            k = schedules[i][step]
            if k <= 0:
                continue
            c_len, o_len, t_len = c_lens[i], o_lens[i], t_lens[i]

            c_lp = torch.log_softmax(batch_logits[i:i + 1, :, c_len - t_len:c_len, :], dim=-1)
            u_logits = batch_logits[B + i:B + i + 1, :, :t_len, :]
            o_lp = torch.log_softmax(batch_logits[2 * B + i:2 * B + i + 1, :, o_len - t_len:o_len, :], dim=-1)
            # OmniVoice scores (1 + γ)·lsm(c') − γ·lsm(u) and re-normalizes; lsm(c') = c' up to a per-position
            # constant, so c' = c + λ/(1 + γ)·(c − o) yields c + γ(c − u) + λ(c − o) after its final log_softmax.
            c_mix = c_lp + (lam / (1.0 + gamma)) * (c_lp - o_lp)
            pred_tokens, scores = self._predict_tokens_with_scoring(c_mix, u_logits, gen_config)

            scores = scores - (layer_ids * gen_config.layer_penalty_factor)
            if gen_config.position_temperature > 0.0:
                scores = _gumbel_sample(scores, gen_config.position_temperature)

            sample_tokens = tokens[i:i + 1, :, :t_len]
            scores.masked_fill_(sample_tokens != mask_id, -float("inf"))
            _, topk_idx = torch.topk(scores.flatten(), k)
            flat_tokens = sample_tokens.flatten()
            flat_tokens[topk_idx] = pred_tokens.flatten()[topk_idx]
            sample_tokens.copy_(flat_tokens.view_as(sample_tokens))

            tokens[i:i + 1, :, :t_len] = sample_tokens
            batch_input_ids[i:i + 1, :, c_len - t_len:c_len] = sample_tokens
            batch_input_ids[B + i:B + i + 1, :, :t_len] = sample_tokens
            batch_input_ids[2 * B + i:2 * B + i + 1, :, o_len - t_len:o_len] = sample_tokens

    return [tokens[i, :, :t_lens[i]] for i in range(B)]
