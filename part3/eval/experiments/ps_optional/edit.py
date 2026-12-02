"""Fix one word (§4.1): regenerate the frames of one word inside a finished OmniVoice grid with the corrected text, then
splice only the regenerated region back into the original waveform.

The grid is ``C x T`` audio tokens (8 codebooks, 25 frames a second). A word's frames ``[s, e]`` (from forced alignment)
are emptied in every codebook together with ``margin`` frames on each side, so the model can rewrite the joins; the
hole gets ``new_len + 2 margin`` frames (``new_len``: the new word's length). The package's own sampler then fills the
empty cells with everything else held (R03's ``infill.fill``), under the corrected text of the whole reply. Optionally a
third row of the batch carries the *wrong* text: ``log p = c + g (c - u) + h (c - n)`` pushes the hole away from the
form being replaced (a text-side analogue of span-localised negative guidance; SIEDD uses random phonemes there).

Splicing keeps every sample outside the hole bit for bit: the source waveform up to the first empty frame, the new
waveform inside, the source again after the hole, with short crossfades that sit on held frames (where both decodes
come from the same tokens). The layout arithmetic is numpy and tested on a laptop (``test_edit.py``).
"""
from __future__ import annotations

import numpy as np

from eval.experiments.prosody_research import infill as G


def hole_bounds(T: int, s: int, e: int, margin: int, new_len: int) -> dict:
    """Where a hole goes. ``[s, e]``: the word's frames (inclusive) in a source of ``T`` frames. -> a: first empty frame,
    b_src: first source frame after the hole, n: empty frames, b_new: first frame after the hole in the new grid,
    shift: how much later everything after the hole is in the new grid (frames)."""
    if not (0 <= s <= e < T):
        raise ValueError(f"word frames [{s}, {e}] outside a grid of {T}")
    a = max(0, s - margin)
    b_src = min(T, e + 1 + margin)
    n = max(1, int(new_len)) + (s - a) + (b_src - e - 1)
    return {"a": a, "b_src": b_src, "n": n, "b_new": a + n, "shift": a + n - b_src, "total": T + a + n - b_src}


def hole_grid(source, bounds: dict, mask_id: int):
    """The source grid (C, T) with ``[a, b_src)`` replaced by ``n`` empty frames."""
    import torch
    C = source.size(0)
    empty = torch.full((C, bounds["n"]), mask_id, dtype=source.dtype)
    return torch.cat([source[:, :bounds["a"]], empty, source[:, bounds["b_src"]:]], dim=1)


def splice(src: np.ndarray, new: np.ndarray, bounds: dict, hop: int, xf: int) -> dict:
    """Source samples before frame ``a`` and from frame ``b_src`` on; new samples between; crossfades of ``xf`` samples
    that end at the first empty frame and start at the first held frame after the hole. -> dict(wave, cut1, cut2 (output
    samples where the new region starts and ends), kept_before, kept_after (output samples identical to the source:
    ``[0, kept_before)`` and ``[kept_after, end)``))."""
    src = np.asarray(src, dtype=np.float32).reshape(-1)
    new = np.asarray(new, dtype=np.float32).reshape(-1)
    c1, c2n, c2s = bounds["a"] * hop, bounds["b_new"] * hop, bounds["b_src"] * hop
    if new.size < c2n or src.size < c2s:
        raise ValueError("a decode is shorter than its grid")
    x1 = int(min(xf, c1))
    x2 = int(min(xf, new.size - c2n, src.size - c2s))
    ramp1 = np.linspace(0.0, 1.0, x1, endpoint=False, dtype=np.float32) if x1 else np.zeros(0, np.float32)
    ramp2 = np.linspace(0.0, 1.0, x2, endpoint=False, dtype=np.float32) if x2 else np.zeros(0, np.float32)
    parts = [src[:c1 - x1],
             src[c1 - x1:c1] * (1 - ramp1) + new[c1 - x1:c1] * ramp1,
             new[c1:c2n],
             new[c2n:c2n + x2] * (1 - ramp2) + src[c2s:c2s + x2] * ramp2,
             src[c2s + x2:]]
    wave = np.concatenate(parts).astype(np.float32)
    return {"wave": wave, "cut1": c1, "cut2": c2n, "kept_before": c1 - x1, "kept_after": c2n + x2, "src_after": c2s + x2}


def fill_neg(model, task, neg_task, cfg, grid, h: float):
    """``infill.fill`` with a third row: the conditional row under ``neg_task``'s text (same prompt), and
    ``log p = c + g (c - u) + h (c - n)`` at class temperature 0. With ``h == 0`` or no ``neg_task`` it is R03's fill."""
    if neg_task is None or not h:
        return G.fill(model, task, cfg, grid)
    import torch
    import torch.nn.functional as F
    from omnivoice.models.omnivoice import _get_time_steps, _gumbel_sample
    if cfg.class_temperature > 0.0:
        raise ValueError("written for class temperature 0")
    C, mask_id, device = model.config.num_audio_codebook, model.config.audio_mask_id, model.device
    grid = grid.to(device=device, dtype=torch.long)
    T = int(grid.size(-1))
    tokens = grid.clone().unsqueeze(0)

    def cond(t):
        return model._prepare_inference_inputs(t.texts[0], T, t.ref_texts[0], t.ref_audio_tokens[0], t.langs[0], t.instructs[0],
                                               cfg.denoise)
    c_in, n_in = cond(task), cond(neg_task)
    rows = [(c_in["input_ids"], c_in["audio_mask"]), (c_in["input_ids"][..., -T:], c_in["audio_mask"][..., -T:]),
            (n_in["input_ids"], n_in["audio_mask"])]
    lens = [int(ids.size(-1)) for ids, _ in rows]
    width, at = max(lens), [n - T for n in lens]
    ids_b = torch.full((3, C, width), mask_id, dtype=torch.long, device=device)
    audio_b = torch.zeros((3, width), dtype=torch.bool, device=device)
    attn_b = torch.zeros((3, 1, width, width), dtype=torch.bool, device=device)
    for i, ((ids, audio), n) in enumerate(zip(rows, lens)):
        ids_b[i, :, :n] = ids
        audio_b[i, :n] = audio
        attn_b[i, :, :n, :n] = True
        if width > n:
            pad = torch.arange(n, width, device=device)
            attn_b[i, :, pad, pad] = True
        ids_b[i:i + 1, :, at[i]:at[i] + T] = tokens
    timesteps = _get_time_steps(t_start=0.0, t_end=1.0, num_step=cfg.num_step, t_shift=cfg.t_shift).tolist()
    plan = G.schedule(int((tokens == mask_id).sum()), timesteps)
    layer_ids = torch.arange(C, device=device).view(1, -1, 1)
    g = float(cfg.guidance_scale)
    for step in range(cfg.num_step):
        logits = model(input_ids=ids_b, audio_mask=audio_b, attention_mask=attn_b).logits.to(torch.float32)
        k = plan[step]
        if k <= 0:
            continue
        lc = F.log_softmax(logits[0:1, :, at[0]:at[0] + T, :], dim=-1)
        lu = F.log_softmax(logits[1:2, :, :T, :], dim=-1)
        ln = F.log_softmax(logits[2:3, :, at[2]:at[2] + T, :], dim=-1)
        lp = F.log_softmax(lc + g * (lc - lu) + h * (lc - ln), dim=-1)
        lp[..., mask_id] = -float("inf")
        pred, scores = lp.argmax(dim=-1), lp.max(dim=-1)[0]
        scores = scores - (layer_ids * cfg.layer_penalty_factor)
        if cfg.position_temperature > 0.0:
            scores = _gumbel_sample(scores, cfg.position_temperature)
        sample = tokens[0:1, :, :T]
        scores.masked_fill_(sample != mask_id, -float("inf"))
        _, top = torch.topk(scores.flatten(), k)
        flat = sample.flatten()
        flat[top] = pred.flatten()[top]
        sample.copy_(flat.view_as(sample))
        tokens[0:1, :, :T] = sample
        for i in range(3):
            ids_b[i:i + 1, :, at[i]:at[i] + T] = sample
    return tokens[0]


def edit(model, cfg, prompt, source, bounds: dict, text: str, language: str, neg_text: str | None = None, h: float = 0.0):
    """Fill the hole of ``source`` under ``text`` (the whole reply, corrected). -> (new grid (C, T'), raw decode)."""
    import torch
    mask_id = model.config.audio_mask_id
    with torch.inference_mode():
        model.eval()
        grid = hole_grid(source.to(torch.long).cpu(), bounds, mask_id)
        task = G.task_for(model, text, language, prompt, cfg)
        neg = G.task_for(model, neg_text, language, prompt, cfg) if neg_text and h else None
        tokens = fill_neg(model, task, neg, cfg, grid, h).cpu()
        keep = grid != mask_id
        if bool((tokens == mask_id).any()) or not torch.equal(tokens[keep], grid[keep]):
            raise ValueError("the hole was not filled, or a held frame was written over")
        raw = G.decode(model, tokens)
    return tokens, np.asarray(raw, dtype=np.float32).reshape(-1)


def codec_eq(edit: np.ndarray, orig: np.ndarray, codec: np.ndarray, cut1: float, cut2: float, src_cut2: float, sr: int,
             ctx_s: float = 1.5, n_fft: int = 1024, hop: int = 256, xf_s: float = 0.020, smooth: int = 9, clip=(0.5, 2.0)) -> dict:
    """W2d: undo the codec's colour in the edited region of a real recording. ``orig`` and ``codec`` (the original and its
    codec-only decode) share a timeline; ``cut1`` / ``src_cut2`` are the hole's edges in it, ``cut1`` / ``cut2`` in the
    edit. H(f) = sqrt(P_codec / P_orig) over ``ctx_s`` on each side of the hole (outside it), smoothed and clipped; the
    edit's region (cuts +/- ``xf_s``) is filtered by 1 / H and crossfaded back; every other sample is the edit's."""
    from scipy.signal import istft, stft
    n = min(orig.size, codec.size)
    a, b = int(cut1 * sr), int(src_cut2 * sr)
    ctx = int(ctx_s * sr)
    idx = np.r_[max(0, a - ctx):a, min(n, b):min(n, b + ctx)]
    if idx.size < n_fft * 4:
        return {"wave": edit.copy(), "applied": False}
    _, _, O = stft(orig[idx], nperseg=n_fft, noverlap=n_fft - hop)
    _, _, C = stft(codec[idx], nperseg=n_fft, noverlap=n_fft - hop)
    H = np.sqrt((np.abs(C) ** 2).mean(axis=1) / ((np.abs(O) ** 2).mean(axis=1) + 1e-12) + 1e-12)
    H = np.convolve(H, np.ones(smooth) / smooth, mode="same")
    H = np.clip(H, *clip)
    xf = int(xf_s * sr)
    r0, r1 = max(0, int(cut1 * sr) - xf), min(edit.size, int(cut2 * sr) + xf)
    pad = n_fft
    seg = np.pad(edit[r0:r1].astype(np.float64), pad, mode="reflect")
    _, _, E = stft(seg, nperseg=n_fft, noverlap=n_fft - hop)
    _, y = istft(E / H[:, None], nperseg=n_fft, noverlap=n_fft - hop)
    y = y[pad:pad + (r1 - r0)]
    w = np.ones(r1 - r0)
    k = min(xf, (r1 - r0) // 2)
    w[:k], w[-k:] = np.linspace(0, 1, k), np.linspace(1, 0, k)
    out = edit.astype(np.float64).copy()
    out[r0:r1] = w * y + (1 - w) * out[r0:r1]
    return {"wave": out.astype(np.float32), "applied": True, "region": [r0, r1], "H_mean_db": round(float(20 * np.log10(H).mean()), 3),
                "H_range_db": [round(float(20 * np.log10(H.min())), 2), round(float(20 * np.log10(H.max())), 2)]}
