"""Generation into OmniVoice's own token grid, the path B's arrangements use.

OmniVoice fills a grid of ``C x T`` audio tokens over a fixed number of steps and never writes a cell that already holds a token.
``fill`` is its ``_generate_iterative`` for one item, started from a grid the caller has partly filled: the silences between
phrases are written into the grid first, so the voice speaks around them. It makes the package's own calls in the package's own
order (one seed gives the package's own tokens when the grid is empty: ``parity``), with two changes: the target starts as the
grid, and the cells written per step are a share of the cells that are empty.

Guidance can be set apart. The package pushes towards "text and prompt" with one weight ``g``: ``c + g (c - u)`` (``c``: computed
with text and prompt, ``u``: with neither). With a third row ``t`` (the reply's text, no prompt) the push towards the text and
the push towards the prompt are separate weights: ``c + p (c - t) + x (t - u)``; equal weights give exactly the package's rule.
A fourth row ``q`` (the prompt as served, no reply text) adds a push towards the voice alone: ``+ v (q - u)``.

Paths (``run``):

    phrases     one call per phrase, cut to its speech and joined with the plan's silences        (Pj)
    sentences   one call per sentence with the plan's holds inside it; later calls carry the last phrase of the call before
                them as context; the first call is short and runs under the package's guidance    (S4X42p, StW331pkc)
    hold        one call for the whole reply with the plan's holds inside it                       (HtW331)

The layout arithmetic is plain python and tested on a laptop. What touches the model imports torch inside the function; the
parity checks that need a GPU are in ``tests/test_gpu.py``.
"""
from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable, Sequence

import numpy as np

from frontend.bridge import audio as A
from frontend.bridge import plan as P
from frontend.bridge.arrangement import Arrangement
from frontend.bridge.prompt import Voice, silent_frames

MIN_HOLD = 3                    # frames: the shortest silence written into a grid (120 ms at 25 frames a second)
SILENCE_FRAMES = 64             # frames of digital silence encoded for the fallback hold
SILENCE_MARGIN = 8              # frames dropped at each end of that clip (the codec's own edges)
CALL_SLACK = 100                # frames kept under the package's own chunking length when a grid is laid out


# ------------------------------------------------------------------------------------------------------------ layout
def hold_frames(pause_s: float, frame_rate: float = 25.0, hold: str | None = "full") -> int:
    """Frames of silence written between two phrases whose planned silence is ``pause_s``. ``full``: the planned silence, to the
    nearest frame. ``short``: ``EDGE_S`` less (never under ``MIN_HOLD``): the quiet opening and closing a phrase has in a call of
    its own are left to make up the rest. ``None``: no hold."""
    if hold not in (None, "full", "short"):
        raise ValueError(f"unknown hold {hold!r}")
    if pause_s <= 0 or hold is None:
        return 0
    seconds = pause_s if hold == "full" else pause_s - P.EDGE_S
    return max(MIN_HOLD, int(seconds * frame_rate + 0.5))


def layout(frames: Sequence[int], pauses: Sequence[float], frame_rate: float = 25.0, hold: str | None = "full") -> dict:
    """Where everything sits in the grid of one call: phrase k gets ``frames[k]`` frames, and after it (except the last) come the
    held frames of its planned silence ``pauses[k]``. -> dict(total, regions=[[first, end) per phrase], holds=[[first, end) | None])"""
    if len(pauses) != len(frames) - 1:
        raise ValueError("one planned silence per join")
    if any(f < 1 for f in frames):
        raise ValueError("a phrase needs at least one frame")
    regions, holds, at = [], [], 0
    for k, n in enumerate(frames):
        regions.append([at, at + int(n)])
        at += int(n)
        if k < len(pauses):
            h = hold_frames(pauses[k], frame_rate, hold)
            holds.append([at, at + h] if h else None)
            at += h
    return {"total": at, "regions": regions, "holds": holds}


def schedule(cells: int, timesteps: Sequence[float]) -> list[int]:
    """Cells written at each step when ``cells`` are empty at the start: the package's own rule (a share of the empty cells per
    step, rounded up, the last step takes what is left), counted over the cells that are empty."""
    steps, left, out = len(timesteps) - 1, cells, []
    for step in range(steps):
        n = left if step == steps - 1 else min(math.ceil(cells * (timesteps[step + 1] - timesteps[step])), left)
        out.append(int(n))
        left -= int(n)
    return out


def tiled(columns, frames: int):
    """``frames`` frames of a pause: its columns in order, again from the start when the hold is the longer one."""
    reps = -(-frames // columns.shape[-1])
    wide = np.tile(columns, (1, reps)) if isinstance(columns, np.ndarray) else columns.repeat(1, reps)
    return wide[:, :frames]


def first_capped(groups: Sequence[Sequence[int]], budget: Sequence[tuple[int, bool]], cap: int | None) -> list[list[int]]:
    """When the first sentence's planned frames exceed ``cap``, the first call covers only the longest run of its first phrases
    within ``cap`` (at least one phrase) and the rest of that sentence is the next call; every other sentence stays whole."""
    groups = [list(g) for g in groups]
    if not cap or not groups or len(groups[0]) < 2 or sum(budget[k][0] for k in groups[0]) <= cap:
        return groups
    first, total = [], 0
    for k in groups[0]:
        if first and total + budget[k][0] > cap:
            break
        first.append(k)
        total += budget[k][0]
    rest = [k for k in groups[0] if k not in first]
    return [first] + ([rest] if rest else []) + groups[1:]


def fitted(groups: Sequence[Sequence[int]], budget: Sequence[tuple[int, bool]], limit: int) -> list[list[int]]:
    """A call longer than ``limit`` frames (what the package generates in one piece) is cut at phrase boundaries into calls that
    fit (a phrase alone is never cut)."""
    out = []
    for g in groups:
        run, total = [], 0
        for k in g:
            if run and total + budget[k][0] > limit:
                out.append(run)
                run, total = [], 0
            run.append(k)
            total += budget[k][0]
        out.append(run)
    return out


def plain_first(setting, calls: int) -> bool:
    """Whether the first of a reply's ``calls`` runs under the package's own guidance: ``True`` always; ``"several"`` only when a
    call follows it (so that a reply of one call keeps its pushes)."""
    if setting == "several":
        return calls > 1
    if setting not in (None, False, True):
        raise ValueError(f"first_plain: {setting!r}")
    return bool(setting)


# ------------------------------------------------------------------------------------------------------- guidance
def guided(c, t, u, g_text: float, g_prompt: float):
    """Log-probabilities with the push towards the text and the push towards the prompt set apart. ``c``: text and prompt, ``t``:
    text alone, ``u``: neither. The package's own guidance is ``c + g (c - u)``; since ``c - u = (c - t) + (t - u)``, equal
    pushes give exactly that. Arrays or tensors."""
    return c + g_prompt * (c - t) + g_text * (t - u)


def guided_both(c, t, q, u, g_text: float, g_prompt: float, g_voice: float):
    """``guided`` with a third, independent push towards the speaker: ``+ v (q - u)``, ``q`` the prompt as served without the
    reply's text. ``v = 0`` is ``guided``."""
    return guided(c, t, u, g_text, g_prompt) + g_voice * (q - u)


def split_scores(c_logits, t_logits, u_logits, split: Sequence[float], mask_id: int, q_logits=None):
    """``OmniVoice._predict_tokens_with_scoring`` at class temperature 0, with ``guided`` (or ``guided_both`` when ``split`` has a
    voice push and ``q_logits`` is given) in place of its one push. Logits are (1, layers, T, V)."""
    import torch
    import torch.nn.functional as F
    c, t, u = (F.log_softmax(x, dim=-1) for x in (c_logits, t_logits, u_logits))
    if len(split) > 2:
        log_probs = torch.log_softmax(guided_both(c, t, F.log_softmax(q_logits, dim=-1), u, *[float(v) for v in split]), dim=-1)
    else:
        log_probs = torch.log_softmax(guided(c, t, u, float(split[0]), float(split[1])), dim=-1)
    log_probs[..., mask_id] = -float("inf")
    return log_probs.argmax(dim=-1), log_probs.max(dim=-1)[0]


# ------------------------------------------------------------------------------------------------------- the model
def default_config():
    from omnivoice import OmniVoiceGenerationConfig
    return OmniVoiceGenerationConfig()


def task_for(model, text, language, prompt, cfg, duration=None):
    """The package's own preprocessing of one text under one prompt (language, texts, prompt tokens, target length)."""
    return model._preprocess_all(text=text, language=language, voice_clone_prompt=prompt, preprocess_prompt=cfg.preprocess_prompt,
                                 speed=None, duration=duration, normalize_text=False)


def decode(model, tokens) -> np.ndarray:
    """A grid as a waveform, (1, samples), before any post-processing: what ``OmniVoice.generate`` decodes."""
    import torch
    with torch.inference_mode():
        return model.audio_tokenizer.decode(tokens.to(model.audio_tokenizer.device).unsqueeze(0)).audio_values[0].cpu().numpy()


def silence_tokens(model, frames: int = SILENCE_FRAMES, margin: int = SILENCE_MARGIN):
    """(C, frames) tokens the codec writes for digital silence (the fallback when no pause of the voice's own was found)."""
    import torch
    hop = int(model.audio_tokenizer.config.hop_length)
    wave = torch.zeros((1, (frames + 2 * margin) * hop), dtype=torch.float32).to(model.audio_tokenizer.device)
    with torch.inference_mode():
        codes = model.audio_tokenizer.encode(wave.unsqueeze(0)).audio_codes.squeeze(0)
    return codes[:, margin:margin + frames].to(torch.long).cpu()


def free_call(model, text, language, prompt, cfg):
    """One short reply generated freely (a calibration clip): -> (token grid (C, T) on the CPU, waveform before post-processing)."""
    import torch
    with torch.inference_mode():
        model.eval()
        task = task_for(model, text, language, prompt, cfg)
        tokens = model._generate_iterative(task.slice_task([0]), cfg)[0].cpu()
        return tokens, np.asarray(decode(model, tokens), dtype=np.float32).reshape(-1)


def plain_call(model, text, language, prompt, cfg, duration=None):
    """``OmniVoice.generate`` for one text, keeping the waveform before post-processing: -> (returned waveform, raw waveform).
    ``duration``: seconds to ask for (None: the package's own estimate)."""
    import torch
    from omnivoice.utils.audio import cross_fade_chunks
    with torch.inference_mode():
        model.eval()
        task = task_for(model, text, language, prompt, cfg, duration)
        short, long_ = task.get_indices(cfg, model.audio_tokenizer.config.frame_rate)
        if short:
            raw = decode(model, model._generate_iterative(task.slice_task(short), cfg)[0])
        else:
            raw = cross_fade_chunks([decode(model, c) for c in model._generate_chunked(task.slice_task(long_), cfg)[0]], model.sampling_rate)
        final = model._post_process_audio(raw.copy(), ref_rms=task.ref_rms[0], gen_config=cfg).squeeze(0)
    return np.asarray(final, dtype=np.float32), np.asarray(raw, dtype=np.float32).reshape(-1)


def _inputs_alone(model, task, cfg, T: int, kind: str, served=None):
    """The package's inputs for a third row: "text", the reply's text without the prompt (what it builds for a call without a
    reference); "voice_served", the prompt as served without the reply's text."""
    if kind == "voice_served":
        return model._prepare_inference_inputs("", T, served.ref_text, served.ref_audio_tokens, task.langs[0], task.instructs[0], cfg.denoise)
    return model._prepare_inference_inputs(task.texts[0], T, None, None, task.langs[0], task.instructs[0], cfg.denoise)


def batch_of(model, task, cfg, tokens, extra: Sequence[str] = (), served=None):
    """The package's batch for one item (conditional row, unconditional row) and one row per entry of ``extra`` ("text",
    "voice_served"). ``tokens``: the target (1, C, T). -> (input ids, audio mask, attention mask, where the target starts per row)."""
    import torch
    C, mask_id, device = model.config.num_audio_codebook, model.config.audio_mask_id, model.device
    T = int(tokens.size(-1))
    inp = model._prepare_inference_inputs(task.texts[0], T, task.ref_texts[0], task.ref_audio_tokens[0], task.langs[0], task.instructs[0], cfg.denoise)
    rows = [(inp["input_ids"], inp["audio_mask"]), (inp["input_ids"][..., -T:], inp["audio_mask"][..., -T:])]
    for kind in extra:
        alone = _inputs_alone(model, task, cfg, T, kind, served)
        rows.append((alone["input_ids"], alone["audio_mask"]))
    lens = [int(ids.size(-1)) for ids, _ in rows]
    width, at = max(lens), [n - T for n in lens]
    batch_input_ids = torch.full((len(rows), C, width), mask_id, dtype=torch.long, device=device)
    batch_audio_mask = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    batch_attention_mask = torch.zeros((len(rows), 1, width, width), dtype=torch.bool, device=device)
    for i, ((ids, audio), n) in enumerate(zip(rows, lens)):
        batch_input_ids[i, :, :n] = ids
        batch_audio_mask[i, :n] = audio
        batch_attention_mask[i, :, :n, :n] = True
        if width > n:
            pad_diag = torch.arange(n, width, device=device)
            batch_attention_mask[i, :, pad_diag, pad_diag] = True
        batch_input_ids[i:i + 1, :, at[i]:at[i] + T] = tokens
    return batch_input_ids, batch_audio_mask, batch_attention_mask, at


def fill(model, task, cfg, grid, split: Sequence[float] | None = None, served=None):
    """``OmniVoice._generate_iterative`` for one item, started from ``grid``: a (C, T) tensor of audio tokens with the mask token
    wherever the model is to write. ``split``: None for the package's own guidance (two rows a step), ``(text, prompt)`` for the
    two pushes set apart (a third row), ``(text, prompt, voice)`` for a push towards the voice alone too (a fourth row: the prompt
    ``served``). -> (C, T) tokens; filled cells are unchanged."""
    import torch
    from omnivoice.models.omnivoice import _get_time_steps, _gumbel_sample
    C, mask_id, device = model.config.num_audio_codebook, model.config.audio_mask_id, model.device
    grid = grid.to(device=device, dtype=torch.long)
    if grid.dim() != 2 or grid.size(0) != C:
        raise ValueError("a grid is (codebooks, frames)")
    if split is not None and cfg.class_temperature > 0.0:
        raise ValueError("split guidance is written for class temperature 0")
    if split is not None and len(split) > 2 and served is None:
        raise ValueError("a push towards the voice needs the prompt as served")
    T = int(grid.size(-1))
    tokens = grid.clone().unsqueeze(0)
    extra = () if split is None else ("text",) if len(split) == 2 else ("text", "voice_served")
    batch_input_ids, batch_audio_mask, batch_attention_mask, at = batch_of(model, task, cfg, tokens, extra, served)
    timesteps = _get_time_steps(t_start=0.0, t_end=1.0, num_step=cfg.num_step, t_shift=cfg.t_shift).tolist()
    plan = schedule(int((tokens == mask_id).sum()), timesteps)
    layer_ids = torch.arange(C, device=device).view(1, -1, 1)
    for step in range(cfg.num_step):
        batch_logits = model(input_ids=batch_input_ids, audio_mask=batch_audio_mask, attention_mask=batch_attention_mask).logits.to(torch.float32)
        k = plan[step]
        if k <= 0:
            continue
        c_logits = batch_logits[0:1, :, at[0]:at[0] + T, :]
        u_logits = batch_logits[1:2, :, :T, :]
        if split is None:
            pred_tokens, scores = model._predict_tokens_with_scoring(c_logits, u_logits, cfg)
        else:
            q_logits = batch_logits[3:4, :, at[3]:at[3] + T, :] if len(at) > 3 else None
            pred_tokens, scores = split_scores(c_logits, batch_logits[2:3, :, at[2]:at[2] + T, :], u_logits, split, mask_id, q_logits)
        scores = scores - (layer_ids * cfg.layer_penalty_factor)
        if cfg.position_temperature > 0.0:
            scores = _gumbel_sample(scores, cfg.position_temperature)
        sample_tokens = tokens[0:1, :, :T]
        scores.masked_fill_(sample_tokens != mask_id, -float("inf"))
        _, topk_idx = torch.topk(scores.flatten(), k)
        flat_tokens = sample_tokens.flatten()
        flat_tokens[topk_idx] = pred_tokens.flatten()[topk_idx]
        sample_tokens.copy_(flat_tokens.view_as(sample_tokens))
        tokens[0:1, :, :T] = sample_tokens
        for i in range(batch_input_ids.size(0)):
            batch_input_ids[i:i + 1, :, at[i]:at[i] + T] = sample_tokens
    return tokens[0]


def parity(model, text, language, prompt, cfg, frames: int, seed: int) -> dict:
    """With nothing filled the loop is the package's own generation: the same tokens for the same seed and length, and the same
    again on a repeat."""
    import torch
    with torch.inference_mode():
        model.eval()
        task = task_for(model, text, language, prompt, cfg)
        task.target_lens = [int(frames)]
        empty = torch.full((model.config.num_audio_codebook, int(frames)), model.config.audio_mask_id, dtype=torch.long)
        torch.manual_seed(seed)
        theirs = model._generate_iterative(task, cfg)[0]
        torch.manual_seed(seed)
        mine = fill(model, task, cfg, empty)
        torch.manual_seed(seed)
        again = fill(model, task, cfg, empty)
    same = bool(theirs.shape == mine.shape and torch.equal(theirs.to(mine.device), mine))
    return {"frames": int(frames), "fill_equals_package": same, "repeat_equals": bool(torch.equal(mine, again))}


# ------------------------------------------------------------------------------------------------------ phrase length
def phrase_seconds(model, prompt, phrase: P.Phrase, frame_rate: float, served=None) -> tuple[float, bool]:
    """(seconds a phrase gets, whether a bound set them): the package's own estimate under ``prompt``, or the phrase's
    ``min_seconds`` when the estimate is shorter. ``served_floor``: under an edited prompt it gets no fewer seconds than the prompt
    as served would give it."""
    frames = int(prompt.ref_audio_tokens.size(-1))
    seconds, forced = model._estimate_target_tokens(phrase.text, prompt.ref_text, frames, speed=1.0) / frame_rate, False
    if (phrase.min_seconds or 0.0) > seconds:
        seconds, forced = phrase.min_seconds, True
    if phrase.served_floor:
        if served is None:
            raise ValueError("a served floor needs the prompt as served")
        other = model._estimate_target_tokens(phrase.text, served.ref_text, int(served.ref_audio_tokens.size(-1)), speed=1.0) / frame_rate
        if other > seconds:
            seconds, forced = other, True
    return seconds, forced


def phrase_frames(model, prompt, phrase: P.Phrase, frame_rate: float, served=None) -> tuple[int, bool]:
    """(frames a phrase gets as a call of its own, whether a bound set them), what the package would use."""
    seconds, forced = phrase_seconds(model, prompt, phrase, frame_rate, served)
    if forced:
        return max(1, int(seconds * frame_rate)), True
    return int(model._estimate_target_tokens(phrase.text, prompt.ref_text, int(prompt.ref_audio_tokens.size(-1)), speed=1.0)), False


# ------------------------------------------------------------------------------------------------------------ calls
def synth(model, plan: Sequence[P.Phrase], language, prompt, cfg, budget, silence, hold, split=None, served=None, prefix=None):
    """One call: the phrases of ``plan`` in one grid, the planned silences between them already written into it. ``budget``:
    (frames, forced) per phrase; ``silence``: the (C, n) frames a hold is made of, repeated when a hold is longer; ``prefix``: the
    (C, n) finished frames of the first phrase, written into its region first and kept.

    -> (returned waveform, waveform before post-processing, the finished grid (C, T), layout)"""
    import torch
    frame_rate = float(model.audio_tokenizer.config.frame_rate)
    lay = layout([n for n, _ in budget], [p.pause_after_s for p in plan][:-1], frame_rate, hold)
    C, mask_id = model.config.num_audio_codebook, model.config.audio_mask_id
    held = [h for h in lay["holds"] if h is not None]
    quiet = {tuple(h): tiled(silence, h[1] - h[0]) for h in held}
    if prefix is not None and int(budget[0][0]) != int(prefix.shape[-1]):
        raise ValueError("a carried phrase keeps its own frames")
    with torch.inference_mode():
        model.eval()
        grid = torch.full((C, lay["total"]), mask_id, dtype=torch.long)
        for s, e in held:
            grid[:, s:e] = torch.as_tensor(quiet[(s, e)], dtype=torch.long)
        if prefix is not None:
            grid[:, :prefix.shape[-1]] = torch.as_tensor(prefix, dtype=torch.long)
        task = task_for(model, " ".join(p.text for p in plan), language, prompt, cfg)
        tokens = fill(model, task, cfg, grid, split, served).cpu()
        if bool((tokens == mask_id).any()) or tokens.size(-1) != lay["total"]:
            raise ValueError("the grid was not filled")
        if prefix is not None and not torch.equal(tokens[:, :prefix.shape[-1]], torch.as_tensor(prefix, dtype=torch.long).cpu()):
            raise ValueError("the carried phrase was written over")
        if any(not torch.equal(tokens[:, s:e], torch.as_tensor(quiet[(s, e)], dtype=torch.long)) for s, e in held):
            raise ValueError("a held silence was written over")
        raw = decode(model, tokens)
        final = model._post_process_audio(raw.copy(), ref_rms=task.ref_rms[0], gen_config=cfg).squeeze(0)
    return np.asarray(final, dtype=np.float32), np.asarray(raw, dtype=np.float32).reshape(-1), tokens, lay


def _level(wave: np.ndarray, prompt) -> np.ndarray:
    """The generator's own level rule for a quiet prompt, applied to a joined reply."""
    if prompt.ref_rms is not None and prompt.ref_rms < 0.1:
        return wave * prompt.ref_rms / 0.1
    return wave


def phrase_calls(model, plan, language, prompt, served, cfg, on_call=None):
    """One call per phrase, each cut to its speech and joined with the plan's silence after it."""
    import torch
    rate, frame_rate = int(model.sampling_rate), float(model.audio_tokenizer.config.frame_rate)
    parts, calls = [], []
    for k, ph in enumerate(plan):
        seconds, forced = phrase_seconds(model, prompt, ph, frame_rate, served)
        t0 = time.monotonic()
        _, raw = plain_call(model, ph.text, language, prompt, cfg, duration=seconds if forced else None)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        parts.append(raw)
        calls.append({"phrases": [k], "generation_seconds": round(time.monotonic() - t0, 4), "floored": forced})
        if on_call:
            on_call(k, raw)
    return _level(A.join_segments(parts, rate, [p.pause_after_s for p in plan][:-1]), prompt).astype(np.float32), calls


def sentence_calls(model, plan, language, prompt, served, cfg, arr: Arrangement, silence, on_call=None):
    """One call per sentence, each with the plan's holds inside it, the sentences cut to their speech and joined with the plan's
    silence after a sentence. The first sentence's generation is the time to first audio. ``arr.first_cap_s``: the first call covers at
    most that much planned speech; ``arr.first_plain``: it runs without the split. ``arr.carry``: every call after the first starts
    with the last phrase of the call before it (its finished frames written into the grid and kept, then the plan's hold at that
    mark); the carried phrase and its hold are cut off the call's audio before the join, so what is said is unchanged and only
    the context is new."""
    import torch
    rate, hop = int(model.sampling_rate), int(model.audio_tokenizer.config.hop_length)
    frame_rate = float(model.audio_tokenizer.config.frame_rate)
    budget = [phrase_frames(model, prompt, ph, frame_rate, served) for ph in plan]
    cap = int(round(arr.first_cap_s * frame_rate)) if arr.first_cap_s else None  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    limit = int(cfg.audio_chunk_threshold * frame_rate) - CALL_SLACK
    groups = fitted(first_capped(P.sentences(plan), budget, cap), budget, limit)
    parts, calls, kept = [], [], None
    for n, group in enumerate(groups):
        split = None if n == 0 and plain_first(arr.first_plain, len(groups)) else arr.split
        mine, frames, prefix = [plan[k] for k in group], [budget[k] for k in group], None
        if kept is not None:
            prefix, mine, frames = kept[0], [kept[1]] + mine, [(int(kept[0].shape[-1]), True)] + frames
        t0 = time.monotonic()
        _, raw, tokens, lay = synth(model, mine, language, prompt, cfg, frames, silence, arr.hold, split, served, prefix)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds = round(time.monotonic() - t0, 4)
        regions, skip = lay["regions"], 0 if prefix is None else 1
        if arr.carry:
            a, b = regions[-1]
            kept = (tokens[:, a:b].clone(), mine[-1])
        if skip:                                                  # the carried phrase and its hold leave the call's audio
            start = regions[skip][0]
            raw = raw[start * hop:]
            regions = [[a - start, b - start] for a, b in regions[skip:]]
        parts.append(raw)
        quiet = silent_frames(raw, rate, hop)
        unspoken = [group[j] for j, (a, b) in enumerate(regions) if b > a and quiet[a:b].mean() >= 0.8]
        calls.append(dict(phrases=group, frames=int(lay["total"]), generation_seconds=seconds, unspoken=unspoken,
                          **({"carried_frames": int(prefix.shape[-1])} if skip else {}), split=None if split is None else list(split)))
        if on_call:
            on_call(n, raw)
    pauses = [plan[group[-1]].pause_after_s for group in groups][:-1]
    return _level(A.join_segments(parts, rate, pauses), prompt).astype(np.float32), calls


def run(model, voice: Voice, plan: Sequence[P.Phrase], arr: Arrangement, language: str, *, seed: int, cfg=None, on_call: Callable | None = None):
    """The arrangement ``arr`` over the phrases of ``plan`` under ``voice``. -> (waveform, list of calls, fallback or None)."""
    import torch
    cfg = cfg or default_config()
    prompt, served = voice.prompt(arr.tight), voice.served
    frame_rate = float(model.audio_tokenizer.config.frame_rate)
    torch.manual_seed(seed)
    if len(plan) == 1:                                            # nothing to cut or hold: one call, with the phrase's own bound
        seconds, forced = phrase_seconds(model, prompt, plan[0], frame_rate, served)
        t0 = time.monotonic()
        final, raw = plain_call(model, plan[0].text, language, prompt, cfg, duration=seconds if forced else None)
        if on_call:
            on_call(0, raw)
        return final, [{"phrases": [0], "generation_seconds": round(time.monotonic() - t0, 4), "floored": forced}], None
    if arr.kind == "phrases":
        wave, calls = phrase_calls(model, plan, language, prompt, served, cfg, on_call)
        return wave, calls, None
    silence = voice.pause(arr.tight) if arr.own_pause else silence_tokens(model)
    if arr.kind == "hold":
        budget = [phrase_frames(model, prompt, ph, frame_rate, served) for ph in plan]
        lay = layout([n for n, _ in budget], [p.pause_after_s for p in plan][:-1], frame_rate, arr.hold)
        if lay["total"] <= int(cfg.audio_chunk_threshold * frame_rate) - CALL_SLACK:
            t0 = time.monotonic()
            final, raw, _, lay = synth(model, plan, language, prompt, cfg, budget, silence, arr.hold, arr.split, served)
            if on_call:
                on_call(0, raw)
            return final, [{"phrases": list(range(len(plan))), "frames": int(lay["total"]), "generation_seconds": round(time.monotonic() - t0, 4),
                                "split": list(arr.split) if arr.split else None}], None
        arr = dataclasses.replace(arr, kind="sentences", carry=True, first_plain="several")      # too long for one grid: by sentence
        wave, calls = sentence_calls(model, plan, language, prompt, served, cfg, arr, silence, on_call)
        return wave, calls, "sentences"
    wave, calls = sentence_calls(model, plan, language, prompt, served, cfg, arr, silence, on_call)
    return wave, calls, None
