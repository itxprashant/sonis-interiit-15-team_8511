"""Generation into a grid that already holds some of its audio tokens (sixth stage: README, "Sixth stage").

OmniVoice fills a grid of ``C x T`` audio tokens over a fixed number of steps and never writes a cell that already
holds a token. ``fill`` is its ``_generate_iterative`` for one item, started from a grid the caller has partly filled.
A request names one of three uses in ``grid["mode"]``:

    plain   one call, nothing filled: the same text and frames (the control; equal to the package's own call)
    hold    one call for the whole reply: each phrase's frames empty, the planned silence between two phrases filled
    left    one call per phrase: everything generated so far and the held silences filled, the new phrase's frames
            empty; the text of a call is the reply up to and including its phrase

``grid["shares"]``: the phrases' frames are not each phrase's own (what the length rule gives it as a call of its
own) but their sum divided in these shares (``divided``); the total is unchanged.

``grid["mode"] == "repair"`` is not a layout of phrases: ``repair`` takes the finished grid of another clip, empties
the frames of ``grid["spans"]`` (optionally putting more frames there) and fills them with everything else held.

``grid["source"]`` says what a held silence is made of: ``zero``, the codec's tokens for digital silence, or ``own``,
the frames of a pause the model itself wrote under the same prompt (``own_pause``). ``grid["hold"]`` says how long it
is (``full``, ``short``, or ``none``: the phrases simply follow each other). ``grid["bar"]``: the codec's first-layer
code for digital silence may be written nowhere outside the holds.

The layout arithmetic is plain python and tested on a laptop. Everything that touches the model imports torch inside
the function and is checked against the installed package inside the job (``parity``, and the checks in ``synth``).
"""
from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence

import numpy as np
from frontend.handoff.delivery import EDGE_S

from eval.experiments.prosody_research import acoustics as A

MODES = ("plain", "hold", "left")              # and "whole" (``whole``): one call at the generator's own length, no plan;
                                                # "sentences" (``by_sentence``): one hold-mode call per sentence
HOLDS = ("full", "short", "none")
SOURCES = ("zero", "own")
ROOMS = ("own", "call", "mid")   # the frames of a grid's phrases: each phrase's own call, the one call of the whole text, or between
MIN_OWN = 3                     # frames: the shortest pause of the model's own that a hold may be made of
MIN_PHRASE = 5                  # frames: no phrase gets less when a reply's frames are divided by shares
MIN_HOLD = 3                    # frames: the shortest silence written into a grid (120 ms at 25 frames a second)
SILENCE_FRAMES = 64             # frames of digital silence encoded once per job; a hold is cut from them
SILENCE_MARGIN = 8              # frames dropped at each end of that clip (the codec's own edges)
HELD_DB = 35.0                  # a held silence counts as silent this far under the clip's speech level


# ------------------------------------------------------------------------------------------------------------ layout
def hold_frames(pause_s: float, frame_rate: float = 25.0, hold: str = "full") -> int:
    """Frames of silence written between two phrases whose planned silence is ``pause_s``. ``full``: the planned
    silence, to the nearest frame. ``short``: ``EDGE_S`` less (never under ``MIN_HOLD`` frames): the quiet opening and
    closing a phrase has in a call of its own are left to make up the rest."""
    if hold not in HOLDS:
        raise ValueError(f"unknown hold {hold!r}")
    if pause_s <= 0 or hold == "none":
        return 0
    seconds = pause_s if hold == "full" else pause_s - EDGE_S
    return max(MIN_HOLD, int(seconds * frame_rate + 0.5))


def layout(frames: Sequence[int], pauses: Sequence[float], frame_rate: float = 25.0, hold: str = "full") -> dict:
    """Where everything sits in the grid of one reply: phrase k gets ``frames[k]`` frames, and after it (except the
    last) come the held frames of its planned silence ``pauses[k]``.

    -> dict(total, regions=[[first frame, end) per phrase], holds=[[first frame, end) | None per join])"""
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


def divided(total: int, shares: Sequence[float], least: int = MIN_PHRASE) -> list[int]:
    """``total`` frames among the phrases in proportion to ``shares``: whole frames, the remainder to the largest
    fractions, and no phrase under ``least`` (taken from the longest)."""
    if not shares or any(x <= 0 for x in shares) or total < least * len(shares):
        raise ValueError("shares must be positive and the total long enough for every phrase")
    exact = [total * x / sum(shares) for x in shares]
    out = [int(x) for x in exact]
    for k in sorted(range(len(out)), key=lambda k: exact[k] - out[k], reverse=True)[:total - sum(out)]:
        out[k] += 1
    while min(out) < least:
        out[out.index(max(out))] -= 1
        out[out.index(min(out))] += 1
    return out


def call_room(budget: Sequence[tuple[int, bool]], weights: Sequence[float], total: int) -> list[tuple[int, bool]]:
    """The ninth stage's second line: a grid's phrases share ``total`` frames, what the package's one call of the whole
    text gets, by text weight, in place of the frames each phrase would get as a call of its own (where the length
    rule raises a text under two seconds: 50 * (est / 50) ** (1 / 3) frames). -> (frames, whether a bound set them)
    per phrase, as ``budget``."""
    if len(weights) != len(budget) or not total or sum(weights) <= 0:
        raise ValueError("one positive weight per phrase, and a length")
    return [(n, forced) for n, (_, forced) in zip(divided(int(total), [w / sum(weights) for w in weights]), budget)]


def mid_room(own: Sequence[tuple[int, bool]], call: Sequence[tuple[int, bool]]) -> list[tuple[int, bool]]:
    """The ninth stage's ninth line: each phrase gets the geometric mean of its own call's frames and its share of the one
    call's (``call_room``), and never less than that share: a long phrase, whose two are close, keeps about the one
    call's room; a short phrase, which the length rule raises, gets part of that raise back (under the one call's room
    alone a two-word phrase was left silent in 6 of 435)."""
    if len(own) != len(call):
        raise ValueError("one budget per phrase")
    return [(max(c, int(round((o * c) ** 0.5))), forced) for (o, forced), (c, _) in zip(own, call)]  # noqa: RUF046 - kept as written, the value may be a numpy scalar


def schedule(cells: int, timesteps: Sequence[float]) -> list[int]:
    """Cells written at each step when ``cells`` are empty at the start: the package's own rule (a share of the empty
    cells per step, rounded up, the last step takes what is left), counted over the cells that are empty."""
    steps, left, out = len(timesteps) - 1, cells, []
    for step in range(steps):
        n = left if step == steps - 1 else min(math.ceil(cells * (timesteps[step + 1] - timesteps[step])), left)
        out.append(int(n))
        left -= int(n)
    return out


def held_levels(raw: np.ndarray, rate: int, hop: int, holds: Sequence[Sequence[int] | None]) -> dict:
    """How quiet the held frames came out: per hold the level (dB) of its frames without the first and the last (the
    codec decodes a frame together with its neighbours; a hold of three frames keeps its middle one), and how far that
    is under the clip's speech level."""
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    speech = A.speech_level(A.frame_db(raw, rate))
    rows = []
    for h in holds:
        if h is None:
            rows.append(None)
            continue
        a, b = (h[0] + 1, h[1] - 1) if h[1] - h[0] >= 3 else (h[0], h[1])
        part = raw[a * hop:b * hop]
        level = 10 * math.log10(max(float(np.mean(part ** 2)), 1e-12)) if part.size else None
        rows.append(None if level is None else {"frames": [int(h[0]), int(h[1])], "level_db": round(level, 2), "under_speech_db": round(speech - level, 2),
                                                    "silent": bool(speech - level >= HELD_DB)})
    return {"speech_level_db": round(float(speech), 2), "holds": rows}


def silent_frames(raw: np.ndarray, rate: int, hop: int, floor_db: float = HELD_DB) -> np.ndarray:
    """Per codec frame: is its level at least ``floor_db`` under the clip's speech level?"""
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    n = raw.size // hop
    power = (raw[:n * hop].reshape(n, hop) ** 2).mean(axis=1)
    return 10 * np.log10(np.maximum(power, 1e-12)) <= A.speech_level(A.frame_db(raw, rate)) - floor_db


def silent_runs(quiet: np.ndarray) -> list[tuple[int, int]]:
    """[(first frame, end)] of every run of silent frames."""
    runs, k = [], 0
    while k < quiet.size:
        if not quiet[k]:
            k += 1
            continue
        j = k
        while j < quiet.size and quiet[j]:
            j += 1
        runs.append((k, j))
        k = j
    return runs


def own_pause(clips: Sequence[tuple[str, np.ndarray, np.ndarray, int]], hop: int) -> dict:
    """A pause the model itself wrote: over ``clips`` ((id, grid (C, T), waveform before post-processing, sampling
    rate) of replies generated freely under one prompt), the longest run of silent frames that touches neither end
    of its clip, without its first and its last frame. When no clip pauses inside its speech for ``MIN_OWN`` frames
    beyond those two, the longest silent run at a clip's end is taken instead (``inside`` False); and when a voice
    has no silence that long anywhere, its longest silent run as it stands, edges and all (``trimmed`` False).

    -> dict(id, frames=[first, end), inside, trimmed, columns=(C, n) array)"""
    best = None
    for inside, trim in ((True, 1), (False, 1), (None, 0)):
        for cid, tokens, raw, rate in clips:
            quiet = silent_frames(raw, rate, hop)[:tokens.shape[1]]
            for a, b in silent_runs(quiet):
                within = a > 0 and b < quiet.size
                if inside is not None and within != inside:
                    continue
                a, b = a + trim, b - trim
                if b - a >= (MIN_OWN if trim else 1) and (best is None or b - a > best["frames"][1] - best["frames"][0]):
                    best = {"id": cid, "frames": [int(a), int(b)], "inside": bool(within), "trimmed": bool(trim), "columns": np.asarray(tokens[:, a:b]).copy()}
        if best is not None:
            return best
    raise ValueError("no clip of this voice has a silent frame to make a hold of")


def tiled(columns, frames: int):
    """``frames`` frames of a pause: its columns in order, again from the start when the hold is the longer one."""
    reps = -(-frames // columns.shape[-1])
    wide = np.tile(columns, (1, reps)) if isinstance(columns, np.ndarray) else columns.repeat(1, reps)
    return wide[:, :frames]


# ------------------------------------------------------------------------------------------------------- the model
def silence_tokens(model, frames: int = SILENCE_FRAMES, margin: int = SILENCE_MARGIN):
    """(C, frames) tokens the codec writes for digital silence, the silence the plan's joins are made of."""
    import torch
    hop = int(model.audio_tokenizer.config.hop_length)
    wave = torch.zeros((1, (frames + 2 * margin) * hop), dtype=torch.float32).to(model.audio_tokenizer.device)
    with torch.inference_mode():
        codes = model.audio_tokenizer.encode(wave.unsqueeze(0)).audio_codes.squeeze(0)
    if codes.dim() != 2 or codes.size(-1) != frames + 2 * margin:
        raise ValueError(f"the codec gave {tuple(codes.shape)} for {frames + 2 * margin} frames of silence")
    return codes[:, margin:margin + frames].to(torch.long).cpu()


def describe_silence(model, silence) -> dict:
    """What the codec's silence is: how many different frames, the commonest one, and the level it decodes to."""
    columns = [tuple(int(x) for x in silence[:, t]) for t in range(silence.size(-1))]
    counts = Counter(columns).most_common()
    top, n = counts[0]
    wave = decode(model, silence).reshape(-1).astype(np.float64)
    return {"frames": len(columns), "distinct": len(counts), "commonest": list(top), "commonest_share": round(n / len(columns), 4),
                "columns": [{"tokens": list(c), "frames": k} for c, k in counts[:16]], "first": [list(c) for c in columns[:4]],
                "decoded_peak_db": round(20 * math.log10(max(float(np.abs(wave).max()), 1e-9)), 2),
                "decoded_rms_db": round(10 * math.log10(max(float(np.mean(wave ** 2)), 1e-18)), 2)}


def decode(model, tokens) -> np.ndarray:
    """A grid as a waveform, (1, samples), before any post-processing: what ``OmniVoice.generate`` decodes."""
    import torch
    device = model.audio_tokenizer.device
    with torch.inference_mode():
        return model.audio_tokenizer.decode(tokens.to(device).unsqueeze(0)).audio_values[0].cpu().numpy()


def task_for(model, text, language, prompt, cfg):
    """The package's own preprocessing of one text under one prompt (language, texts, prompt tokens)."""
    return model._preprocess_all(text=text, language=language, voice_clone_prompt=prompt, preprocess_prompt=cfg.preprocess_prompt,
                                 speed=None, duration=None, normalize_text=False)


def guided(c, t, u, g_text: float, g_prompt: float):
    """Log-probabilities with the push towards the text and the push towards the prompt set apart. ``c``: computed
    with text and prompt, ``t``: with the text alone, ``u``: with neither. The package's own guidance is
    ``c + g * (c - u)``; since ``c - u = (c - t) + (t - u)``, equal pushes give exactly that. Arrays or tensors."""
    return c + g_prompt * (c - t) + g_text * (t - u)


def guided_voice(c, q, u, g_text: float, g_prompt: float):
    """The other order of the same two pushes (the ninth stage, "voice-anchored"): ``q`` is computed with the prompt
    and without the reply's text, so the push towards the text is ``c - q``, what the text adds *in this voice*, and
    the push towards the prompt is ``q - u``. ``c - u = (c - q) + (q - u)``: equal pushes again give the package's
    guidance. As a sum of rows: ``(1 + x) c + (p - x) q - p u``, where ``guided`` is ``(1 + p) c + (x - p) t - x u``;
    a push towards the text above the push towards the prompt adds the voiceless row ``t`` there, and subtracts the
    textless row ``q`` here."""
    return c + g_text * (c - q) + g_prompt * (q - u)


def guided_both(c, t, q, u, g_text: float, g_prompt: float, g_voice: float):
    """The eighth stage's split with a third, independent push towards the speaker: ``guided(c, t, u, x, p) +
    v (q - u)``, ``q`` the prompt without the reply's text. The push towards the text still comes from the voiceless
    row ``t`` (which brings the words back); ``v`` pulls towards the voice with no text in it. ``v = 0`` is ``guided``."""
    return guided(c, t, u, g_text, g_prompt) + g_voice * (q - u)


ANCHORS = ("text", "voice", "both", "both_served")   # the extra rows of a split: the reply's text alone, the prompt alone, or both
SERVED_PROMPT = None              # the voice's prompt as served, set by the job before each request (``voice_from="served"``)


def anchor_of(split) -> str:
    """The rows a split needs beyond the package's two: "text" (``guided``; every split before the ninth stage),
    "voice" (``guided_voice``) from a split's ``anchor`` key, or "both" (``guided_both``) when a dict split has a
    ``voice`` push."""
    if not isinstance(split, dict):
        return "text"
    a = ("both_served" if split.get("voice_from") == "served" else "both") if "voice" in split else (split.get("anchor") or "text")
    if a not in ANCHORS or ("voice" in split and split.get("anchor") not in (None, "both")) or split.get("voice_from") not in (None, "served"):
        raise ValueError(f"unknown anchor {split.get('anchor')!r} / voice_from {split.get('voice_from')!r}")
    return a


def pushes(split, layers: int):
    """The two pushes of a split, as (text, prompt). ``split`` is ``[text, prompt]`` (the same for every codebook
    layer) or ``{"text": [...], "prompt": [...]}`` with one weight per layer (layer-disentangled guidance: the push
    towards the text where content and timing are written, towards the prompt where the voice is); a dict may hold
    one number a push instead, and an ``anchor`` (``anchor_of``). -> floats, or lists of ``layers`` floats."""
    if isinstance(split, dict):
        x, p = split["text"], split["prompt"]
        if isinstance(x, (int, float)) and isinstance(p, (int, float)):
            return float(x), float(p)
        x, p = [float(v) for v in x], [float(v) for v in p]
        if len(x) != layers or len(p) != layers:
            raise ValueError(f"a layered split needs {layers} weights a push")
        return x, p
    x, p = (float(v) for v in split)
    return x, p


def layered(coarse, fine, k: int = 2, layers: int = 8) -> dict:
    """A layered split: the first ``k`` codebook layers get ``coarse`` = (text, prompt), the rest ``fine``."""
    return {"text": [float(coarse[0])] * k + [float(fine[0])] * (layers - k), "prompt": [float(coarse[1])] * k + [float(fine[1])] * (layers - k)}


def split_scores(c_logits, t_logits, u_logits, split, mask_id: int, q_logits=None):
    """``OmniVoice._predict_tokens_with_scoring`` at class temperature 0, with ``guided`` in place of its one push
    (``guided_voice`` when the split is anchored on the voice: ``t_logits`` is then the third row, the prompt without
    the reply's text; ``guided_both`` with ``q_logits``, the fourth row, when it has a ``voice`` push). Logits are
    (1, layers, T, V); a layered split weighs each layer with its own pair of pushes."""
    import torch
    import torch.nn.functional as F
    g_text, g_prompt = pushes(split, int(c_logits.size(1)))
    if isinstance(g_text, list):
        shape = {"dtype": torch.float32, "device": c_logits.device}
        g_text = torch.tensor(g_text, **shape).view(1, -1, 1, 1)
        g_prompt = torch.tensor(g_prompt, **shape).view(1, -1, 1, 1)
    c, t, u = (F.log_softmax(x, dim=-1) for x in (c_logits, t_logits, u_logits))
    if anchor_of(split) in ("both", "both_served"):
        q = F.log_softmax(q_logits, dim=-1)
        log_probs = torch.log_softmax(guided_both(c, t, q, u, g_text, g_prompt, float(split["voice"])), dim=-1)
    else:
        rule = guided_voice if anchor_of(split) == "voice" else guided
        log_probs = torch.log_softmax(rule(c, t, u, g_text, g_prompt), dim=-1)
    log_probs[..., mask_id] = -float("inf")
    return log_probs.argmax(dim=-1), log_probs.max(dim=-1)[0]


def third_inputs(model, task, cfg, T: int, anchor: str = "text") -> dict:
    """The package's own inputs for the third row: "text", the reply's text without the prompt (what it builds for a
    call without a reference: style, text, target); "voice", the prompt without the reply's text (style, the prompt's
    text, the prompt's audio, target)."""
    if anchor == "voice":
        return model._prepare_inference_inputs("", T, task.ref_texts[0], task.ref_audio_tokens[0], task.langs[0], task.instructs[0], cfg.denoise)
    if anchor == "voice_served":                                   # the prompt as served, though the call itself is under an edited one
        if SERVED_PROMPT is None:
            raise ValueError("voice_from='served' needs the served prompt (infill.SERVED_PROMPT)")
        return model._prepare_inference_inputs("", T, SERVED_PROMPT.ref_text, SERVED_PROMPT.ref_audio_tokens, task.langs[0], task.instructs[0],
                                               cfg.denoise)
    if anchor == "text":
        return model._prepare_inference_inputs(task.texts[0], T, None, None, task.langs[0], task.instructs[0], cfg.denoise)
    raise ValueError(f"unknown anchor {anchor!r}")


def batch_of(model, task, cfg, tokens, third):
    """The package's batch for one item (conditional row, unconditional row) and, when ``third``, a third row
    (``third_inputs``): ``True`` or "text", the reply's text and no prompt; "voice", the prompt and not the reply's
    text. ``tokens``: the target (1, C, T). -> (input ids, audio mask, attention mask, the position at which the target
    starts in each row)."""
    import torch
    C, mask_id, device = model.config.num_audio_codebook, model.config.audio_mask_id, model.device
    T = int(tokens.size(-1))
    inp = model._prepare_inference_inputs(task.texts[0], T, task.ref_texts[0], task.ref_audio_tokens[0], task.langs[0], task.instructs[0],
                                          cfg.denoise)
    rows = [(inp["input_ids"], inp["audio_mask"]),                         # conditional: style, text, prompt audio, target
            (inp["input_ids"][..., -T:], inp["audio_mask"][..., -T:])]     # unconditional: the target alone
    for kind in (("text", "voice") if third == "both" else ("text", "voice_served") if third == "both_served"
                 else ("text" if third is True else third,) if third else ()):
        alone = third_inputs(model, task, cfg, T, kind)
        rows.append((alone["input_ids"], alone["audio_mask"]))             # the third (and fourth) row: style, text or prompt, target
    lens = [int(ids.size(-1)) for ids, _ in rows]
    width, at = max(lens), [n - T for n in lens]                           # the target is the last T positions of every row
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


def fill(model, task, cfg, grid, barred=None, split=None, third=False):
    """``OmniVoice._generate_iterative`` for one item, started from ``grid``: a (C, T) tensor of audio tokens with the
    mask token wherever the model is to write. The same calls in the same order as the package (so one seed gives the
    package's own tokens when the grid is empty; ``parity``), with two changes: the target starts as ``grid``, and
    the cells written per step are a share of the cells that are empty. ``barred``: (layer, token) pairs the model may
    not write (a third change, off unless asked for). ``split``: (text, prompt) guidance (a fourth, off unless asked
    for): a third row sees the reply's text and no prompt, the inputs the package itself builds for a call without a
    reference, and the two pushes are set apart (``guided``); a split anchored on the voice has the prompt without the
    reply's text there instead (``guided_voice``). ``third``: carry that row without using it (the control of
    ``split_parity``: what a batch of three alone changes; ``True`` or an anchor). -> (C, T) tokens; filled cells are
    unchanged."""
    import torch
    from omnivoice.models.omnivoice import _get_time_steps, _gumbel_sample
    C, mask_id, device = model.config.num_audio_codebook, model.config.audio_mask_id, model.device
    grid = grid.to(device=device, dtype=torch.long)
    if grid.dim() != 2 or grid.size(0) != C:
        raise ValueError("a grid is (codebooks, frames)")
    if split is not None and cfg.class_temperature > 0.0:
        raise ValueError("split guidance is written for class temperature 0")
    T = int(grid.size(-1))
    tokens = grid.clone().unsqueeze(0)                                     # (1, C, T): what is already there stays
    batch_input_ids, batch_audio_mask, batch_attention_mask, at = batch_of(model, task, cfg, tokens, anchor_of(split) if split is not None else third)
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
        for layer, token in barred or ():
            c_logits[:, layer, :, token] = -float("inf")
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
    """With nothing filled the loop is the package's own generation: the same tokens for the same seed and length,
    and the same again on a repeat."""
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
    return {"frames": int(frames), "fill_equals_package": same, "repeat_equals": bool(torch.equal(mine, again)),
                "cells_different": 0 if same else int((theirs.to(mine.device) != mine).sum()) if theirs.shape == mine.shape else None}


def split_parity(model, text, language, prompt, cfg, frames: int, seed: int, anchor: str = "text") -> dict:
    """Is the three-row path with both pushes at the package's guidance the package's own generation? ``anchor``: the
    third row of the split checked (``third_inputs``; "voice" for the ninth stage's order, ``guided_voice``).

    The sampler is chaotic: one cell that differs changes what every later step sees, and the finer codebooks are
    close to noise, so finished grids agree poorly after any difference at all. The check is therefore made where
    nothing has diverged yet, and the finished grids are set against a control:

      first step      on an empty grid: the conditional row's logits in a batch of three against a batch of two; the
                      guided log-probabilities by the split formula (three rows, equal pushes) against the package's
                      (two rows); the share of cells whose most likely token is the same
      the third row   with equal pushes the third row cancels, so none of the above says whether it is right. At the
                      first step its logits are set against the same sequence run alone and unpadded (the package's
                      own inputs for a call without a reference)
      finished grids  share of cells equal, by codebook: two rows against three rows scored by the package's formula
                      (what a batch of three alone changes), and three rows by the package's formula against three
                      rows by the split formula with equal pushes (what the formula alone changes)
    """
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        model.eval()
        task = task_for(model, text, language, prompt, cfg)
        task.target_lens = [int(frames)]
        C, mask_id, T = model.config.num_audio_codebook, model.config.audio_mask_id, int(frames)
        empty = torch.full((C, T), mask_id, dtype=torch.long)
        start = empty.clone().unsqueeze(0).to(model.device)
        logits = {}
        for rows in (2, 3):
            ids, audio, attention, at = batch_of(model, task, cfg, start, anchor if rows == 3 else False)
            out = model(input_ids=ids, audio_mask=audio, attention_mask=attention).logits.to(torch.float32)
            logits[rows] = (out[0:1, :, at[0]:at[0] + T, :], out[1:2, :, :T, :], out[2:3, :, at[2]:at[2] + T, :] if rows == 3 else None)
            if rows == 3 and anchor in ("both", "both_served"):    # the fourth row: the prompt without the reply's text
                fourth = out[3:4, :, at[3]:at[3] + T, :]
        g = float(cfg.guidance_scale)
        c2, u2 = (F.log_softmax(x, dim=-1) for x in logits[2][:2])
        package = torch.log_softmax(c2 + g * (c2 - u2), dim=-1)
        c3, u3, t3 = (F.log_softmax(x, dim=-1) for x in logits[3])
        if anchor in ("both", "both_served"):                              # equal pushes and no push towards the voice alone
            ours = torch.log_softmax(guided_both(c3, t3, F.log_softmax(fourth, dim=-1), u3, g, g, 0.0), dim=-1)
        else:
            ours = torch.log_softmax((guided_voice if anchor == "voice" else guided)(c3, t3, u3, g, g), dim=-1)
        same = torch.log_softmax(c3 + g * (c3 - u3), dim=-1)               # the package's formula on the batch of three
        def unpadded(kind):
            free = third_inputs(model, task, cfg, T, kind)
            n = int(free["input_ids"].size(-1))
            return model(input_ids=free["input_ids"], audio_mask=free["audio_mask"],
                         attention_mask=torch.ones((1, 1, n, n), dtype=torch.bool, device=model.device)).logits.to(torch.float32)[0:1, :, n - T:, :]
        alone = unpadded("text" if anchor in ("both", "both_served") else anchor)
        first = {"conditional_logits_max_abs_difference": round(float((logits[2][0] - logits[3][0]).abs().max()), 6),
                     "guided_max_abs_difference_formula": round(float((ours - same).abs().max()), 6),
                     "guided_max_abs_difference_batch": round(float((package - same).abs().max()), 6),
                     "most_likely_token_same_share": round(float((package.argmax(-1) == ours.argmax(-1)).float().mean()), 4),
                     "text_row_differs_from_conditional": round(float((c3 - t3).abs().mean()), 4),
                     "text_row_against_unpadded_max_abs_difference": round(float((alone - logits[3][2]).abs().max()), 6),
                     "text_row_most_likely_token_same_share": round(float((alone.argmax(-1) == logits[3][2].argmax(-1)).float().mean()), 4)}
        if anchor in ("both", "both_served"):
            voice_alone = unpadded("voice_served" if anchor == "both_served" else "voice")
            first.update(voice_row_against_unpadded_max_abs_difference=round(float((voice_alone - fourth).abs().max()), 6),
                         voice_row_most_likely_token_same_share=round(float((voice_alone.argmax(-1) == fourth.argmax(-1)).float().mean()), 4))
        grids = {}
        equal = layered((g, g), (g, g), 2, C)                              # the layered form with every layer at the package's pushes
        flat = ((g, g) if anchor == "text" else {"anchor": anchor, "text": g, "prompt": g} if anchor == "voice"
                else dict(text=g, prompt=g, voice=0.0, **({"voice_from": "served"} if anchor == "both_served" else {})))
        if anchor == "voice":
            equal = dict(equal, anchor=anchor)
        elif anchor in ("both", "both_served"):
            equal = dict(equal, voice=0.0, **({"voice_from": "served"} if anchor == "both_served" else {}))
        for name, kw in (("two", {}), ("three", {"third": anchor}), ("split", {"split": flat}), ("split_again", {"split": flat}),
                         ("layered", {"split": equal})):
            torch.manual_seed(seed)
            grids[name] = fill(model, task, cfg, empty, **kw)
        by_layer = lambda a, b: [round(float(x), 3) for x in (grids[a] == grids[b]).float().mean(dim=1)]
    return {"frames": T, "anchor": anchor, "cells": int(grids["two"].numel()), "first_step": first,
                "layered_equals_split": bool(torch.equal(grids["layered"], grids["split"])),
                "cells_equal_share": round(float((grids["two"] == grids["split"]).float().mean()), 4),
                "batch_of_three_alone": {"share": round(float((grids["two"] == grids["three"]).float().mean()), 4), "by_codebook": by_layer("two", "three")},
                "formula_alone": {"share": round(float((grids["three"] == grids["split"]).float().mean()), 4), "by_codebook": by_layer("three", "split")},
                "repeat_equals": bool(torch.equal(grids["split"], grids["split_again"]))}


def whole(model, request, prompt, cfg):
    """One reply in one call at the generator's own length, through the study's loop: the grid starts empty, and
    ``request["grid"]["split"]`` sets the push towards the text and the push towards the prompt apart. With no split
    it is the package's own call (``parity``).

    -> (returned waveform, waveform before post-processing, facts for the clip's record, the finished grid (C, T))"""
    import torch
    from omnivoice.models.omnivoice import _combine_text
    g = request["grid"]
    with torch.inference_mode():
        model.eval()
        task = task_for(model, request["text"], request["language"], prompt, cfg)
        T = int(task.target_lens[0])
        if T > int(cfg.audio_chunk_threshold * float(model.audio_tokenizer.config.frame_rate)):
            raise ValueError(f"{request['id']}: over the length the package generates in one piece")
        grid = torch.full((model.config.num_audio_codebook, T), model.config.audio_mask_id, dtype=torch.long)
        tokens = fill(model, task, cfg, grid, split=g.get("split")).cpu()
        if bool((tokens == model.config.audio_mask_id).any()):
            raise ValueError(f"{request['id']}: the grid was not filled")
        raw = decode(model, tokens)
        final = model._post_process_audio(raw.copy(), ref_rms=task.ref_rms[0], gen_config=cfg).squeeze(0)
    raw = np.asarray(raw, dtype=np.float32).reshape(-1)
    facts = {"frames": T, "chunked": False, "segmented": False, "language": task.langs[0], "pieces": [{"text": task.texts[0], "frames": T}],
                 "model_text": _combine_text(ref_text=task.ref_texts[0], text=task.texts[0]), "effective_speed": None,
                 "grid": dict(g, total_frames=T, holds=[], regions=[[0, T]])}
    return np.asarray(final, dtype=np.float32), raw, facts, tokens


def room_of(model, request, prompt, cfg, budget: Sequence[tuple[int, bool]]) -> list[tuple[int, bool]]:
    """The frames each phrase of ``request`` gets under its grid's ``room``: ``"own"`` (or none) leaves ``budget``;
    ``"call"`` gives the speech the one call's own frames for the request's text, by text weight (``call_room``);
    ``"mid"`` the middle of the two (``mid_room``)."""
    g, segs = request["grid"], request["segments"]
    if g.get("room") not in ("call", "mid"):
        return list(budget)
    from frontend.handoff import backend as B
    whole_call = int(task_for(model, request["text"], request["language"], prompt, cfg).target_lens[0])
    shared = call_room(budget, [B.text_weight(seg["text"]) for seg in segs], whole_call)
    return shared if g["room"] == "call" else mid_room(budget, shared)


def synth(model, request, prompt, cfg, budget: Sequence[tuple[int, bool]], silence, barred=None, prefix=None):
    """One reply through the grid. ``budget``: (frames, whether a bound set them) per phrase of ``request["segments"]``,
    what each phrase would get as a call of its own; ``silence``: the (C, n) frames a hold is made of
    (``silence_tokens`` of this model, or the columns of ``own_pause``), repeated when a hold is longer; ``barred``:
    (layer, token) pairs the model may not write; ``prefix``: the (C, n) finished frames of the first phrase, written
    into its region before the fill and kept (``by_sentence``'s carried phrase; hold mode, its own room).

    -> (returned waveform, waveform before post-processing, facts for the clip's record, the finished grid (C, T))"""
    import torch
    from omnivoice.models.omnivoice import _combine_text
    g, segs = request["grid"], request["segments"]
    if g["mode"] not in MODES or g.get("source", "zero") not in SOURCES or g.get("room", "own") not in ROOMS:
        raise ValueError(f"unknown grid request {g!r}")
    rate, hop = int(model.sampling_rate), int(model.audio_tokenizer.config.hop_length)
    frame_rate = float(model.audio_tokenizer.config.frame_rate)
    own = [int(n) for n, _ in budget]                               # what the length rule gives each phrase as a call of its own
    if g.get("shares"):
        if len(g["shares"]) != len(segs):
            raise ValueError(f"{request['id']}: one share per phrase")
        budget = [(n, forced) for n, (_, forced) in zip(divided(sum(own), g["shares"]), budget)]
    if prefix is not None and (g["mode"] != "hold" or g.get("room", "own") != "own" or g.get("shares") or int(budget[0][0]) != int(prefix.shape[-1])):
        raise ValueError(f"{request['id']}: a carried phrase needs hold mode, its own frames first and no room or shares")
    budget = room_of(model, request, prompt, cfg, budget)
    lay = layout([n for n, _ in budget], [s.get("pause_after_s") or 0.0 for s in segs][:-1], frame_rate, g["hold"])
    C, mask_id = model.config.num_audio_codebook, model.config.audio_mask_id
    held = [h for h in lay["holds"] if h is not None]
    quiet = {tuple(h): tiled(silence, h[1] - h[0]) for h in held}
    seconds = []
    with torch.inference_mode():
        model.eval()
        if g["mode"] == "left":
            tokens = torch.empty((C, 0), dtype=torch.long)
            for k, (a, b) in enumerate(lay["regions"]):
                grid = torch.full((C, b), mask_id, dtype=torch.long)
                grid[:, :tokens.size(-1)] = tokens
                if k and lay["holds"][k - 1] is not None:
                    s, e = lay["holds"][k - 1]
                    grid[:, s:e] = quiet[(s, e)]
                t0 = time.monotonic()
                task = task_for(model, " ".join(x["text"] for x in segs[:k + 1]), request["language"], prompt, cfg)
                tokens = fill(model, task, cfg, grid, barred, g.get("split")).cpu()
                torch.cuda.synchronize()
                seconds.append(round(time.monotonic() - t0, 4))
        else:
            grid = torch.full((C, lay["total"]), mask_id, dtype=torch.long)
            if g["mode"] == "hold":
                for s, e in held:
                    grid[:, s:e] = quiet[(s, e)]
            if prefix is not None:
                grid[:, :prefix.shape[-1]] = torch.as_tensor(prefix, dtype=torch.long)
            task = task_for(model, request["text"], request["language"], prompt, cfg)
            tokens = fill(model, task, cfg, grid, barred, g.get("split")).cpu()
        if bool((tokens == mask_id).any()) or tokens.size(-1) != lay["total"]:
            raise ValueError(f"{request['id']}: the grid was not filled")
        if prefix is not None and not torch.equal(tokens[:, :prefix.shape[-1]], torch.as_tensor(prefix, dtype=torch.long).cpu()):
            raise ValueError(f"{request['id']}: the carried phrase was written over")
        if g["mode"] != "plain" and any(not torch.equal(tokens[:, s:e], quiet[(s, e)]) for s, e in held):
            raise ValueError(f"{request['id']}: a held silence was written over")
        raw = decode(model, tokens)
        final = model._post_process_audio(raw.copy(), ref_rms=task.ref_rms[0], gen_config=cfg).squeeze(0)
    raw = np.asarray(raw, dtype=np.float32).reshape(-1)
    pieces = []
    for k, (seg, (n, forced)) in enumerate(zip(segs, budget)):
        piece = {"text": seg["text"], "frames": int(n), "rule_frames": own[k], "start_frame": lay["regions"][k][0], "pause_after_s": seg.get("pause_after_s") or 0.0,
                     "floored": bool(forced),
                     "hold_frames": 0 if k >= len(lay["holds"]) or lay["holds"][k] is None else lay["holds"][k][1] - lay["holds"][k][0]}
        if seconds:
            piece["generation_seconds"] = seconds[k]                # the first one is the time to first audio
        pieces.append(piece)
    facts = {"frames": int(lay["total"]), "chunked": False, "segmented": g["mode"] == "left", "language": task.langs[0], "pieces": pieces,
                 "model_text": _combine_text(ref_text=task.ref_texts[0], text=task.texts[0]), "effective_speed": None,
                 "grid": dict(g, total_frames=int(lay["total"]), holds=lay["holds"], regions=lay["regions"],
                           held=held_levels(raw, rate, hop, lay["holds"] if g["mode"] != "plain" else []))}
    return np.asarray(final, dtype=np.float32), raw, facts, tokens


def sentences_of(segments: Sequence[dict]) -> list[list[int]]:
    """The plan's phrases grouped into sentences: a sentence ends after a phrase whose end mark is a sentence mark
    (``major``) or at the reply's end. -> [[phrase index, ...] per sentence]."""
    groups, now = [], []
    for k, seg in enumerate(segments):
        now.append(k)
        if seg.get("end_mark") == "major" or k == len(segments) - 1:
            groups.append(now)
            now = []
    return groups


def first_capped(groups: Sequence[Sequence[int]], budget: Sequence[tuple[int, bool]], cap: int | None) -> list[list[int]]:
    """The ninth stage's follow-up of the sentence line: when the first sentence's planned frames exceed ``cap``, the
    first call covers only the longest run of its first phrases within ``cap`` (at least one phrase) and the rest of
    that sentence is the next call; every other sentence stays whole. ``None``: no cap."""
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


def plain_first(setting, calls: int) -> bool:
    """Whether the first of a reply's ``calls`` runs under the package's own guidance (grid key ``first_plain``):
    ``True`` always; ``"several"`` (the ninth stage's tenth line) only when there is a call after it."""
    if setting == "several":
        return calls > 1
    if setting not in (None, False, True):
        raise ValueError(f"first_plain: {setting!r}")
    return bool(setting)


def by_sentence(model, request, prompt, cfg, budget, silence, join):
    """One call per sentence, each with the plan's held silences inside it (``synth`` in hold mode on that sentence's
    phrases), the sentences cut to their speech and joined with the plan's pause after a sentence (``join``:
    ``frontend.handoff.audio.join_segments``). The first sentence's generation is the time to first audio. Grid keys:
    ``first_cap_s`` (``first_capped``) and ``first_plain`` (the first call without the split: two rows a step; ``True``
    always, ``"several"`` only when the reply takes more than one call, so that a reply of one call keeps its pushes);
    ``carry`` (0 or 1; the ninth stage's eleventh line): every call after the first starts with the last phrase of the
    call before it, its finished frames written into the grid and kept, then the plan's hold at that mark, then its
    own phrases (their frames as without it, under the grid's room); the carried phrase and the hold are cut off the
    call's audio before the join, so that what is said is unchanged and only the context is new.

    -> (returned waveform, the sentences before post-processing one after another, facts for the clip's record)"""
    import time
    g, segs = request["grid"], request["segments"]
    rate = int(model.sampling_rate)
    parts, pieces, made = [], [], []
    cap = int(round(float(g["first_cap_s"]) * float(model.audio_tokenizer.config.frame_rate))) if g.get("first_cap_s") else None  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    hop = int(model.audio_tokenizer.config.hop_length)
    carry = int(g.get("carry") or 0)
    if carry not in (0, 1):
        raise ValueError(f"carry: {carry!r}")
    groups = first_capped(sentences_of(segs), budget, cap)
    kept = None                                                       # (finished frames, segment) of the phrase carried on
    for n, group in enumerate(groups):
        held = {k: v for k, v in g.items() if k != "carry"}
        held["mode"] = "hold"
        if n == 0 and plain_first(g.get("first_plain"), len(groups)):  # the first call with the package's own two-row guidance
            held.pop("split", None)
        mine, frames = [segs[k] for k in group], [budget[k] for k in group]
        prefix = None
        if kept is not None:                                          # the room of its own phrases first, then the carried one before them
            frames = room_of(model, dict(request, segments=mine, text=" ".join(x["text"] for x in mine), grid=held), prompt, cfg, frames)
            held.pop("room", None)
            prefix, mine, frames = kept[0], [kept[1]] + mine, [(int(kept[0].shape[-1]), True)] + list(frames)
        sub = dict(request, segments=mine, text=" ".join(x["text"] for x in mine), grid=held)
        t0 = time.monotonic()
        _, raw, facts, tokens = synth(model, sub, prompt, cfg, frames, silence, prefix=prefix)
        seconds = round(time.monotonic() - t0, 4)
        regions, skip = facts["grid"]["regions"], 0 if prefix is None else 1
        if carry:
            a, b = regions[-1]
            last = tokens[:, a:b]
            kept = (last.clone() if hasattr(last, "clone") else last.copy(), mine[-1])
        if skip:                                                      # the carried phrase and its hold leave the call's audio
            start = regions[skip][0]
            raw = raw[start * hop:]
            regions = [[a - start, b - start] for a, b in regions[skip:]]
        parts.append(raw)
        quiet = silent_frames(raw, rate, hop)
        unspoken = [group[j] for j, (a, b) in enumerate(regions) if b > a and quiet[a:b].mean() >= 0.8]
        made.append(dict(phrases=group, frames=facts["frames"], generation_seconds=seconds, holds=facts["grid"]["holds"], held=facts["grid"]["held"],
                         unspoken=unspoken, **({"carried_frames": int(prefix.shape[-1])} if skip else {})))
        pieces += [dict(p, sentence=len(made) - 1) for p in facts["pieces"][skip:]]
    pauses = [segs[group[-1]].get("pause_after_s") or 0.0 for group in groups][:-1]
    wave = join(parts, rate, pauses)
    if prompt.ref_rms is not None and prompt.ref_rms < 0.1:
        wave = wave * prompt.ref_rms / 0.1                            # the generator's own level rule for a quiet prompt
    for k, piece in enumerate(pieces):                                # the sentence's generation on its first phrase: first audio
        piece["generation_seconds"] = made[piece["sentence"]]["generation_seconds"] if k == 0 or pieces[k - 1]["sentence"] != piece["sentence"] else 0.0
    facts = {"frames": sum(m["frames"] for m in made), "chunked": False, "segmented": True, "language": request["language"], "pieces": pieces,
                 "model_text": " || ".join(" ".join(segs[k]["text"] for k in m["phrases"]) for m in made), "effective_speed": None,
                 "grid": dict(g, sentences=made)}
    return np.asarray(wave, dtype=np.float32), np.concatenate(parts).astype(np.float32), facts


def spliced(source, spans: Sequence[Sequence[int]], mask_id: int):
    """A finished grid with some spans emptied: ``spans`` are [first frame, end, frames to put there] in the source's
    frames, in any order and not overlapping. -> (grid (C, T'), [[first, end) of each emptied span in the new grid])."""
    import torch
    parts, at, made = [], 0, []
    for a, b, n in sorted(spans):
        if not (at <= a < b <= source.size(-1)) or n < 1:
            raise ValueError("spans must lie inside the grid, in order, and get at least one frame")
        parts.append(source[:, at:a])
        start = sum(p.size(-1) for p in parts)
        parts.append(torch.full((source.size(0), int(n)), mask_id, dtype=torch.long))
        made.append([start, start + int(n)])
        at = b
    parts.append(source[:, at:])
    return torch.cat(parts, dim=-1), made


def repair(model, request, prompt, cfg, source):
    """Some spans of a finished reply generated again, with every other frame of it held (``source``: the finished
    grid (C, T) of the clip being repaired; the text is the reply's own).

    -> (returned waveform, waveform before post-processing, facts for the clip's record, the new grid (C, T'))"""
    import torch
    from omnivoice.models.omnivoice import _combine_text
    g = request["grid"]
    mask_id = model.config.audio_mask_id
    source = source.to(torch.long).cpu()
    with torch.inference_mode():
        model.eval()
        grid, made = spliced(source, g["spans"], mask_id)
        task = task_for(model, request["text"], request["language"], prompt, cfg)
        tokens = fill(model, task, cfg, grid).cpu()
        keep = grid != mask_id
        if bool((tokens == mask_id).any()) or not torch.equal(tokens[keep], grid[keep]):
            raise ValueError(f"{request['id']}: the grid was not filled, or a held frame was written over")
        raw = decode(model, tokens)
        final = model._post_process_audio(raw.copy(), ref_rms=task.ref_rms[0], gen_config=cfg).squeeze(0)
    raw = np.asarray(raw, dtype=np.float32).reshape(-1)
    total = int(tokens.size(-1))
    facts = {"frames": total, "chunked": False, "segmented": False, "language": task.langs[0], "pieces": [{"text": task.texts[0], "frames": total}],
                 "model_text": _combine_text(ref_text=task.ref_texts[0], text=task.texts[0]), "effective_speed": None,
                 "grid": dict(g, total_frames=total, source_frames=int(source.size(-1)), filled=made)}
    return np.asarray(final, dtype=np.float32), raw, facts, tokens
