"""E runs (1 Dec 2026, agent 1): LoRA + conditioner + planner trained on top of FROZEN c3 (the final pipeline's OmniVoice with its soft prompts), starting from the final Joint's conditioner.
Mix per epoch: ~20% emotional rows (happy / angry / sad, language- and emotion-balanced, emotional cross-entropy weighted E_EMO_W) and ~80% neutral rows (Joint's neutral rows + run B's Bhojpuri
rows, language-balanced) whose output is PINNED to c3 with a KL term (teacher = the same network with the LoRA switched off), so the default reading cannot drift.
Optional (env): DX_SPK=1 speaker loss on emotional rows with a floor = what the real recording reaches + E_SPK_DELTA (E2); E_GUIDE=g guided-logit loss with the LoRA trained at E_SCALE (E3: E_GUIDE=2 E_SCALE=.25, the deployed recipe).
Neutral rows are drawn speaker-first (each speaker counts once, whatever its number of clips); emotional rows are drawn clip-first (CREMA has only 10 sentences)."""

import argparse
import faulthandler
import os as _os
if _os.environ.get('DX_STACK_AFTER'):
    faulthandler.dump_traceback_later(int(_os.environ['DX_STACK_AFTER']), exit=False)
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import timedelta
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

from b1_joint_data import JointData, LABELS, TARGETS, read, supervised_loss, write
from b1_joint_model import JointB1, frame_plan, predict_plan
from b1_joint_train import digest, save_torch
import torch.nn.functional as F
from dx_speaker_loss import SpeakerLoss
from dx_e_load import LORA, load_c3_joint


SEED = 20261130
BATCH = 16 // int(os.environ.get("WORLD_SIZE", "4"))         # global batch 16 whatever the number of GPUs (1, 2 or 4)
EPOCHS = int(os.environ.get("E_EPOCHS", "2"))
E_NEUTRAL_ROWS = int(os.environ.get("E_NEUTRAL_ROWS", "20000"))
EMO_SHARE = float(os.environ.get("E_EMO_SHARE", ".2"))
EMO_W = float(os.environ.get("E_EMO_W", "2.5"))
KL_W = float(os.environ.get("E_KL_W", "1.0"))
SPK_DELTA = float(os.environ.get("E_SPK_DELTA", ".1"))
FULL = os.environ.get("E_FULL", "0") == "1"                   # every emotional row of the Joint data once per epoch (Hindi repeated E_HI_REPEAT times), the paired neutral rows capped, all many-voice neutral rows
HI_REPEAT = int(os.environ.get("E_HI_REPEAT", "2"))
GUIDE = float(os.environ.get("E_GUIDE", "0"))          # E3: the loss is on the GUIDED logits  l0 + (1 + g)(le - l0)  (deployment recipe) ...
LORA_SCALE = float(os.environ.get("E_SCALE", "1"))     # ... with the LoRA trained at this fraction (0.25 = the 25% blend is what is trained)
CODEBOOK_W = torch.tensor([8., 8., 6., 6., 4., 4., 2., 2.])
MARGIN = .05
CONTRAST = .5
PLAN_WEIGHT = .25
SPK_ON = os.environ.get("DX_SPK", "0") == "1"
SPK_E = float(os.environ.get("DX_SPK_E", "1.0"))
SPK_W = float(os.environ.get("DX_SPK_W", "4.0"))
SPK_P = float(os.environ.get("DX_SPK_P", "0.35"))
SPK_RATIO = .8
_none = lambda v: "" if v == "none" else v
NO_BHO = os.environ.get("E_NO_BHO", "0") == "1"             # voice-gain rule: train on no Part-1 Bhojpuri row at all (hi / ta / en only); the shared recipe then differs between system and baseline only through the base
E_BASE = os.environ.get("E_BASE", "")                       # generator checkpoint folder the run sits on (empty = c3, as before)
E4_ON = os.environ.get("E_E4", "0") == "1"                # run E4: acted rows + neutral anchor rows + many-voice "voice only" rows with a random emotion tag
E4_INIT = _none(os.environ.get("E_INIT", ""))              # delta file the run starts from (E1's delta_ep1.pt)
E4_STEPS = int(os.environ.get("E_STEPS", "2000"))          # updates in the (single) epoch
E4_TARGET = float(os.environ.get("E4_TARGET", ".4"))       # the emotion critic only pushes the requested emotion up to this score (cap against gaming it)
E4_EMO_W = float(os.environ.get("E4_EMO_W", "4"))
E4_CE_W = float(os.environ.get("E4_CE_W", ".2"))           # small cross-entropy to the real neutral tokens of a voice-only row (keeps the words)
E4_FLOOR_CAP = .95                                         # voice floor = what the real neutral clip reaches, capped (no unreachable target)
E4_EXCLUDE = _none(os.environ.get("E4_EXCLUDE", ""))       # json with drop_row_ids {train, val}: data2 rows of read-panel speakers
E4_FLAG = 10_000_000                                       # order index offset that marks a voice-only row
RENDER_DIR = os.environ.get("E_RENDER_DIR", "")           # folder of final-pipeline renders <row id>.wav: the emotion model's reference prompt (and its enrollment statistics) come from them
if RENDER_DIR == "none":
    RENDER_DIR = ""
SVC_ON = os.environ.get("E_SVC", "0") == "1"              # frozen pitch-preserving Seed-VC inside the speaker loss (the gradient passes through it, its weights never change)
SVC_STEPS = int(os.environ.get("E_SVC_STEPS", "6"))
_RENDER_IDS = {}


def render_path(row):
    """The final pipeline's neutral render of this row's sentence in the row's speaker's voice, or None (no render folder, or no render for this row)."""
    if not RENDER_DIR:
        return None
    if not _RENDER_IDS:
        _RENDER_IDS.update(dict.fromkeys(f[:-4] for f in os.listdir(RENDER_DIR) if f.endswith(".wav")))
    return f"{RENDER_DIR}/{row['id']}.wav" if row["id"] in _RENDER_IDS else None
SPK_MAX_FRAMES = 330
TAG_ONLY_SHARE = float(os.environ.get("E_TAG_ONLY", ".25"))     # share of emotional draws rendered from the tag alone (no plan)
INIT_SHA = "df8f7d55838e765693f6cfb380da4566a21e0143e3b3618ceffbd15b6c82f7aa"
WRONG = {"happy": "angry", "angry": "sad", "sad": "happy"}
RATES = {"net": 1e-4 / float(os.environ.get("E_SCALE", "1")), "ctrl": 3e-5, "planner": 3e-5}


class AddedData:
    def __init__(self, work, original):
        self.rows = {split: read(work / f"{split}.json") for split in ("train", "val")}
        self.arrays = {}
        self.bank = np.load(work / "bank.npy", mmap_mode="r", allow_pickle=False)
        self.original = original
        ix = {t: i for i, t in enumerate(read(work / "texts.json"))}
        if self.bank.shape != (len(ix), *original.bank.shape[1:]) or self.bank.dtype != np.float16:
            raise ValueError("Expresso Gemma bank format changed")
        for split, rows in self.rows.items():
            with np.load(work / f"{split}.npz", allow_pickle=False) as ar:
                a = {k: ar[k] for k in ("text_id", "labels", "regs_raw", *TARGETS)}
            if (any(len(x) != len(rows) for x in a.values()) or np.any(a["text_id"] != [ix[r["text"]] for r in rows])
                    or np.any(a["labels"] != [LABELS.index(r["emotion"]) for r in rows])):
                raise ValueError(f"Misaligned Expresso arrays: {split}")
            self.arrays[split] = a

    def batch(self, split, indices, device):
        a = self.arrays[split]
        regs = a["regs_raw"][indices].copy()
        regs[:, 0] = (regs[:, 0] - 7) / 8
        regs[:, 1:] = (regs[:, 1:] - self.original.norm[0]) / self.original.norm[1]
        x = dict(text=torch.as_tensor(self.bank[a["text_id"][indices]], device=device),
                 labels=torch.as_tensor(a["labels"][indices], dtype=torch.long, device=device),
                 regs=torch.as_tensor(regs, device=device))
        return x, {k: torch.as_tensor(a[k][indices], device=device) for k in TARGETS}


class ContrastJoint(JointB1):
    @lru_cache(maxsize=256)
    def _target(self, path, text):
        if path not in self.added_audio:
            return super()._target(path, text)
        key = hashlib.sha256((path + "\0" + text).encode()).hexdigest()
        cached = self.cache / f"target_{key}.pt"
        if cached.is_file():
            return torch.load(cached, weights_only=True, map_location="cpu")
        value = super()._target(path, text)
        tmp = cached.with_suffix(f".{os.environ.get('JOB_ID', 'local')}.{os.getpid()}.part")
        try:
            torch.save(value, tmp)
            tmp.replace(cached)
        finally:
            tmp.unlink(missing_ok=True)
        return value

    @lru_cache(maxsize=4096)
    def render_stats(self, path):
        """Normalised enrollment statistics (pitch median, loudness, tilt) of a render: what the benchmark computes for 'c3 on the input side'."""
        key = hashlib.sha256(path.encode()).hexdigest()
        cached = self.cache / f"render_stats_{key}.pt" if self.cache else None
        if cached is not None and cached.is_file():
            return torch.load(cached, weights_only=True, map_location="cpu")
        stats = self._enrollment_stats(path).clone()
        stats[0] = (stats[0] - 7) / 8
        stats[1:] = (stats[1:] - self.enrollment_norm[0]) / self.enrollment_norm[1]
        if cached is not None:
            tmp = cached.with_suffix(f".{os.environ.get('JOB_ID', 'local')}.{os.getpid()}.part")
            try:
                torch.save(stats, tmp)
                tmp.replace(cached)
            finally:
                tmp.unlink(missing_ok=True)
        return stats

    def anchor(self, logits, batch, labels):
        """KL(c3 || student) on the masked positions: the teacher is the same network with the LoRA switched off (conditioner is off for neutral rows)."""
        sel = labels != -100
        with torch.no_grad(), self.net.llm.disable_adapter():
            teacher = self.net(**batch).logits
        lp = F.log_softmax(logits.float()[sel], dim=-1)
        lt = F.log_softmax(teacher.float()[sel], dim=-1)
        return (lt.exp() * (lt - lp)).sum(-1).mean()

    def e4_audio_losses(self, logits, tokens, masked, row, tag):
        """Generated audio of a voice-only row (straight-through Gumbel sample of the predicted codes, decoded by the frozen codec): voice floor loss
        (ECAPA, WavLM-SV vs the enrollment, floor = the real neutral clip's own similarity, capped) and the emotion critic's push (requested emotion up to E4_TARGET)."""
        import torchaudio.functional as AF
        from torch.utils.checkpoint import checkpoint
        from dx_speaker_loss import _Safe, soft_decode
        zero = logits.float().sum() * 0.
        try:
            with torch.autocast("cuda", enabled=False):
                soft = F.gumbel_softmax(_Safe.apply(logits[..., :1024].float()), tau=1., hard=True, dim=-1)
                real = F.one_hot(tokens.long(), 1024).float()
                mix = torch.where(masked[None, :, None], soft, real)
                wave = checkpoint(lambda m: soft_decode(self.spk.holder[0], m), mix, use_reentrant=False)[0]
                wave16 = AF.resample(wave, 24000, 16000)
                e, w = self.spk.embed(wave16)
                e0, w0 = self.spk.enrollment(row["ref"])
                floor = self.floors.get(row["id"], False)
                if floor is False:
                    real_c = self.spk.real_cos(tokens, row["ref"])
                    floor = None if real_c is None else (min(E4_FLOOR_CAP, real_c[0]), min(E4_FLOOR_CAP, real_c[1]))
                    self.floors[row["id"]] = floor
                spk = zero if floor is None else SPK_E * (floor[0] - e @ e0).relu() + SPK_W * (floor[1] - w @ w0).relu()
                score = self.critic(wave16)[self.critic.labels.index(tag)]
                emo = (E4_TARGET - score).relu()
            if not (bool(torch.isfinite(spk)) and bool(torch.isfinite(emo))):
                print("E4 audio losses skipped: non-finite value", flush=True)
                return zero, zero, zero.detach()
            return spk, emo, score.detach().float()
        except Exception as error:                      # a failing decode must never stall the other ranks
            print(f"E4 audio losses skipped: {type(error).__name__}: {str(error)[:120]}", flush=True)
            return zero, zero, zero.detach()

    def forward_e4(self, row, x, y, draw, use_plan):
        """Voice-only row of run E4: a many-voice NEUTRAL recording, a random emotion tag is requested (tag only or tag + predicted plan); the real tokens are
        mostly masked (80-100%), the generated audio is scored for voice and emotion (e4_audio_losses), plus a small cross-entropy to the real tokens.
        The planner is not trained by these rows (its plan is fed in detached) and there is no plan supervision (the real plan is a neutral one)."""
        tag = ("happy", "angry", "sad")[random.Random(SEED + 7 * draw).randrange(3)]
        tokens = self._target(row["emotional"], row["text"]).to(self.net.device)
        prompt = self._prompt(row["ref"], row["ref_text"])
        count = tokens.shape[-1]
        rng = torch.Generator(device=self.net.device).manual_seed(20261129 + draw)
        ratio = random.Random(20261128 + draw * 13).uniform(.8, 1.)
        masked = torch.rand(count, generator=rng, device=self.net.device) < ratio
        masked[0] = True
        x = dict(x, labels=torch.full_like(x["labels"], LABELS.index(tag)))
        try:
            pred = predict_plan(self.planner, x)
            fixed = tuple(p.detach() for p in pred)
            self.ctrl.provider = (lambda n: frame_plan(*fixed, n, logits=True)) if use_plan else None
            self.ctrl.emotion = LABELS.index(tag)
            batch = self.net._prepare_inference_inputs(row["text"], count, prompt.ref_text,
                                                        prompt.ref_audio_tokens.to(self.net.device), row["lang"])
            ids = batch["input_ids"]
            ids[:, :, -count:][:, :, ~masked] = tokens[:, ~masked]
            labels = torch.full_like(ids, -100)
            labels[:, :, -count:][:, :, masked] = tokens[:, masked]
            length = ids.shape[-1]
            batch["attention_mask"] = torch.ones((1, 1, length, length), dtype=torch.bool, device=ids.device)
            out = self.net(**batch, labels=labels)
            ce = out.loss.float()
            spk = emo = score = ce.new_zeros(())
            if self.training and count <= SPK_MAX_FRAMES:
                spk, emo, score = self.e4_audio_losses(out.logits[0, :, -count:, :], tokens, masked, row, tag)
            touch = .0 * sum(p.float().sum() for p in pred) + .0 * (self.ctrl.label[0].sum() + self.ctrl.frame_tag[0].sum())
            if not use_plan:
                touch = touch + sum(.0 * p.reshape(-1)[0] for head in (self.ctrl.pitch, self.ctrl.loud) for p in head.parameters())
            loss = E4_CE_W * ce + spk + E4_EMO_W * emo + touch
            return loss, torch.stack((loss, ce, emo, ce.new_zeros(()), score, spk)).detach().double()
        finally:
            self._clear()

    def forward(self, row, x, y, draw, use_plan):
        if row.get("e4"):
            return self.forward_e4(row, x, y, draw, use_plan)
        tokens = self._target(row["emotional"], row["text"]).to(self.net.device)
        rendered = render_path(row)
        if rendered:                                  # input = the final pipeline's neutral render of the sentence (its transcript is the sentence itself)
            prompt = self._prompt(rendered, row["text"])
            x = dict(x, regs=self.render_stats(rendered).to(device=x["regs"].device, dtype=x["regs"].dtype)[None])
        else:
            prompt = self._prompt(row["ref"], row["ref_text"])
        count = tokens.shape[-1]
        rng = torch.Generator(device=self.net.device).manual_seed(20261129 + draw)
        ratio = random.Random(20261128 + draw * 13).uniform(.4, 1.)
        masked = torch.rand(count, generator=rng, device=self.net.device) < ratio
        masked[0] = True
        neutral = row["emotion"] == "neutral"
        if neutral:
            use_plan = False                          # neutral rows are the anchor (tag 0, no plan, pinned to c3)
        try:
            pred = predict_plan(self.planner, x)
            self.ctrl.provider = (lambda n: frame_plan(*pred, n, logits=True)) if use_plan else None
            emotion = row["emotion"]
            self.ctrl.emotion = LABELS.index(emotion)
            batch = self.net._prepare_inference_inputs(row["text"], count, prompt.ref_text,
                                                        prompt.ref_audio_tokens.to(self.net.device), row["lang"])
            ids = batch["input_ids"]
            ids[:, :, -count:][:, :, ~masked] = tokens[:, ~masked]
            labels = torch.full_like(ids, -100)
            labels[:, :, -count:][:, :, masked] = tokens[:, masked]
            length = ids.shape[-1]
            batch["attention_mask"] = torch.ones((1, 1, length, length), dtype=torch.bool, device=ids.device)
            paired_rng = self.training and emotion in WRONG and self.net.llm.config.attention_dropout > 0
            if paired_rng:
                cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            out = self.net(**batch, labels=labels)
            right_ce = out.loss.float()
            aux = right_ce.new_zeros(())                  # speaker loss (emotional rows) or the anchor KL (neutral rows)
            if GUIDE > 0 and not neutral and self.training:
                self.ctrl.emotion = 0
                neutral_logits = self.net(**batch).logits       # same masked input, neutral tag (this is the guidance pass)
                self.ctrl.emotion = LABELS.index(emotion)
                lc, ln = F.log_softmax(out.logits.float(), dim=-1), F.log_softmax(neutral_logits.float(), dim=-1)
                guided = F.log_softmax(lc + GUIDE * (lc - ln), dim=-1)      # the guided distribution as deployed (logits combined, then normalised); without the log_softmax the loss is unbounded below in ln (found by Agent 2's review, 1 Dec)
                sel = labels != -100                           # [1, C, L]
                w = CODEBOOK_W.to(sel.device)[None, :, None].expand_as(sel)[sel]
                tgt = labels[sel]

                def wce(lp):
                    return (F.nll_loss(lp[sel], tgt, reduction="none") * w).sum() / w.sum()
                scale = (right_ce / wce(lc).clamp_min(1e-6)).detach()      # put the guided loss on the same scale as the model's own cross-entropy
                right_ce = .5 * right_ce + .5 * scale * wce(guided)
            if neutral and self.training and KL_W > 0:
                aux = KL_W * self.anchor(out.logits, batch, labels)
            if (SPK_ON and not neutral and self.training and ratio >= SPK_RATIO and count <= SPK_MAX_FRAMES
                    and random.Random(SEED + 91 * draw + 5).random() < SPK_P):
                post = None
                if SVC_ON:                              # measured where it is deployed: after the frozen Seed-VC, whose target voice is the real enrollment
                    voice = self.svc.reference(row["ref"])
                    post = lambda w, v=voice: (self.svc.convert(w, v), 44100)
                    floor = None
                else:
                    floor = self.floors.get(row["id"], False)
                    if floor is False:
                        real = self.spk.real_cos(tokens, row["ref"])
                        floor = None if real is None else (min(1., real[0] + SPK_DELTA), min(1., real[1] + SPK_DELTA))
                        self.floors[row["id"]] = floor
                if floor is not None or post is not None:
                    aux = self.spk.loss(out.logits[0, :, -count:, :], tokens, masked, row["ref"], SPK_E, SPK_W, floor=floor, post=post)
            plan_loss = supervised_loss(*pred, y)
            if emotion in WRONG:
                self.ctrl.emotion = LABELS.index(WRONG[emotion])
                with torch.random.fork_rng(devices=[self.net.device]) if paired_rng else nullcontext():
                    if paired_rng:
                        torch.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(gpu_rng)
                    wrong_ce = self.net(**batch, labels=labels).loss.float()
                hinge = (MARGIN - (wrong_ce - right_ce)).relu()
            else:
                wrong_ce = hinge = right_ce.new_zeros(())
                right_ce = right_ce + .0 * (self.ctrl.label[0].sum() + self.ctrl.frame_tag[0].sum())
            loss = (1. if neutral else EMO_W) * right_ce + PLAN_WEIGHT * plan_loss + CONTRAST * hinge + aux
            if not use_plan:
                loss = loss + sum(.0 * p.reshape(-1)[0] for head in (self.ctrl.pitch, self.ctrl.loud) for p in head.parameters())
            return loss, torch.stack((loss, right_ce, wrong_ce, plan_loss, hinge, aux)).detach().double()
        finally:
            self._clear()


def initialize(checkpoint, source=None, added=None, cache=None):
    torch.manual_seed(SEED)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    model = load_c3_joint(ContrastJoint, checkpoint)
    model.source = source
    model.added_audio = {r["emotional"] for split in ("train", "val") for r in added.rows[split]} if added else set()
    model.cache = cache
    model.floors = {}
    model.net.llm = get_peft_model(model.net.llm, LoraConfig(**LORA))
    if LORA_SCALE != 1.0:
        for _, m in model.net.llm.named_modules():
            if hasattr(m, "scaling") and isinstance(m.scaling, dict):
                for k in m.scaling:
                    m.scaling[k] *= LORA_SCALE
    model.ctrl.requires_grad_(True)
    if SPK_ON:
        model.spk = SpeakerLoss(model.net)
    if E4_ON:
        if not SPK_ON:
            raise ValueError("E_E4=1 needs DX_SPK=1 (the voice floor uses the speaker models); set DX_SPK_P=0 to keep acted rows free of the speaker loss")
        from dx_e4_critic import EmotionCritic
        model.critic = EmotionCritic()
    if SVC_ON:
        if not SPK_ON:
            raise ValueError("E_SVC=1 needs DX_SPK=1 (Seed-VC sits inside the speaker loss)")
        from dx_seedvc_diff import DiffSeedVC
        model.svc = DiffSeedVC("cuda", steps=SVC_STEPS)
    model.planner.requires_grad_(True)
    model.net.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def parameters(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def load_delta(model, state):
    named = parameters(model)
    if named.keys() != state.keys():
        raise ValueError("Continuation checkpoint parameter keys changed")
    with torch.no_grad():
        for key, parameter in named.items():
            if parameter.shape != state[key].shape:
                raise ValueError(f"Continuation checkpoint parameter shape changed: {key}")
            parameter.copy_(state[key])


def make_order_full(base, added, epoch, global_batch):
    """Whole-data epoch: ALL emotional rows (Hindi x HI_REPEAT), the neutral rows of speakers that also have emotional rows (RASA, ESD, CREMA) capped per language so that two voices
    cannot dominate, and ALL many-voice neutral rows (LibriSpeech, Bhojpuri, and the Hindi / Tamil / English rows of data2)."""
    rng = np.random.default_rng(SEED + epoch)
    rows = list(base) + list(added)
    spk_of = lambda i: rows[i].get("spk") or rows[i].get("speaker") or f"row{i}"
    emo_speakers = {spk_of(i) for i, r in enumerate(rows) if r["emotion"] != "neutral"}
    chosen, paired, many = [], defaultdict(list), []
    for i, r in enumerate(rows):
        if NO_BHO and r["lang"] == "bho":
            continue
        if r["emotion"] != "neutral":
            chosen.extend([i] * (HI_REPEAT if r["lang"] == "hi" else 1))
        elif i < len(base) and spk_of(i) in emo_speakers:
            paired[r["lang"]].append(i)
        else:
            many.append(i)
    for lang, pool in paired.items():
        cap = {"en": 2500, "hi": 3000, "ta": 3000}.get(lang, 2500)
        chosen.extend(rng.choice(pool, size=min(cap, len(pool)), replace=False).tolist())
    chosen.extend(many)
    order = rng.permutation(np.asarray(chosen))
    fill = rng.choice(order, size=(-len(order)) % global_batch, replace=False)
    order = np.concatenate((order, fill))
    return order.reshape(-1, global_batch), np.ones(len(order), dtype=bool)


def make_order_e4(base, added, epoch, global_batch):
    """Run E4, E4_STEPS updates of 16: 8 acted emotional rows (language x emotion pools, Hindi weighted x2), 4 neutral anchor rows (speaker-first, language
    weighted), 4 voice-only rows from the many-voice neutral rows of the added data (speaker-first, read-panel speakers dropped), marked with + E4_FLAG."""
    import json as _json
    if global_batch != 16:
        raise ValueError("E4 expects a global batch of 16")
    rng = np.random.default_rng(SEED + 4000 + epoch)
    rows = list(base) + list(added)
    drop = set()
    if E4_EXCLUDE:
        ids = _json.loads(Path(E4_EXCLUDE).read_text(encoding="utf-8"))["drop_row_ids"]
        drop = set(ids["train"]) | set(ids["val"]) if isinstance(ids, dict) else set(ids)
    spk_of = lambda i: rows[i].get("spk") or rows[i].get("speaker") or f"row{i}"
    acted, anchor, voices = defaultdict(list), defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if NO_BHO and r["lang"] == "bho":
            continue
        if r["emotion"] != "neutral":
            acted[r["lang"], r["emotion"]].append(i)
        else:
            anchor[r["lang"]][spk_of(i)].append(i)
            if i >= len(base) and r["id"] not in drop:
                voices[r["lang"]][spk_of(i)].append(i)
    pools = sorted(acted)
    pw = np.asarray([2. if lang == "hi" else 1. for lang, _ in pools])
    pw /= pw.sum()

    def speaker_first(by_lang, weights):
        langs = [l for l in weights if by_lang.get(l)]
        p = np.asarray([weights[l] for l in langs])
        lang = langs[rng.choice(len(langs), p=p / p.sum())]
        groups = list(by_lang[lang].values())
        g = groups[rng.integers(0, len(groups))]
        return g[rng.integers(0, len(g))]

    out = []
    for _ in range(E4_STEPS):
        b = [acted[pools[k]][rng.integers(0, len(acted[pools[k]]))] for k in rng.choice(len(pools), size=8, p=pw)]
        b += [speaker_first(anchor, {"en": .30, "hi": .25, "ta": .25, "bho": .20}) for _ in range(4)]
        b += [E4_FLAG + speaker_first(voices, {"hi": .30, "ta": .30, "en": .20, "bho": .20}) for _ in range(4)]
        out.append(rng.permutation(np.asarray(b)))
    order = np.stack(out)
    return order, np.ones(order.size, dtype=bool)


def make_order_e(base, added, epoch, global_batch):
    """Indices into base + added: ~EMO_SHARE emotional rows (language and emotion balanced), the rest neutral (language balanced)."""
    if E4_ON:
        return make_order_e4(base, added, epoch, global_batch)
    if FULL:
        return make_order_full(base, added, epoch, global_batch)
    rng = np.random.default_rng(SEED + epoch)
    rows = list(base) + list(added)
    pools = defaultdict(list)
    for i, r in enumerate(rows):
        if RENDER_DIR and render_path(r) is None:
            continue                                       # only rows whose final-pipeline render exists can be used
        pools[r["lang"], r["emotion"]].append(i)

    def draw(pool, n):
        return rng.choice(np.asarray(pool), size=n, replace=n > len(pool))

    def draw_by_speaker(pool, n):
        """Neutral rows: pick a speaker uniformly, then one of that speaker's clips, so a speaker with thousands of clips (RASA, 2 voices) counts as one voice, like a Vaani speaker with 6."""
        groups = defaultdict(list)
        for i in pool:
            groups[rows[i].get("spk") or rows[i].get("speaker") or f"row{i}"].append(i)
        groups = list(groups.values())
        return np.asarray([groups[g][rng.integers(0, len(groups[g]))] for g in rng.integers(0, len(groups), size=n)])

    n_emo = int(round(E_NEUTRAL_ROWS * EMO_SHARE / (1 - EMO_SHARE)))
    chosen = []
    spk_of = lambda i: rows[i].get("spk") or rows[i].get("speaker") or f"row{i}"
    emo_speakers = {spk_of(i) for i, r in enumerate(rows) if r["emotion"] != "neutral"}
    for lang, w in (("en", .30), ("hi", .25), ("ta", .25), ("bho", .20)):
        pool = pools.get((lang, "neutral"))
        if pool:
            n = int(E_NEUTRAL_ROWS * w)
            paired = [i for i in pool if spk_of(i) in emo_speakers]         # speakers that also have emotional rows (RASA, ESD, CREMA): keep them neutral too,
            many = [i for i in pool if spk_of(i) not in emo_speakers]       # otherwise "emotion" would be tied to those few voices
            n_paired = (int(n * .25) if many else n) if paired else 0
            if paired:
                chosen.append(draw(paired, n_paired))
            if many:
                chosen.append(draw_by_speaker(many, n - n_paired))
    for lang, w in (("en", .40), ("hi", .30), ("ta", .30)):
        for emotion in ("happy", "angry", "sad"):
            if pools.get((lang, emotion)):
                chosen.append(draw(pools[lang, emotion], int(n_emo * w / 3)))
    order = rng.permutation(np.concatenate(chosen))
    fill = rng.choice(order, size=(-len(order)) % global_batch, replace=False)
    order = np.concatenate((order, fill))
    return order.reshape(-1, global_batch), np.ones(len(order), dtype=bool)


def monitors(original, added):
    rng = np.random.default_rng(SEED)
    groups = {}
    for name, dataset in (("original", original), ("teacher", added)):
        for split, rows in dataset.rows.items():
            strata = defaultdict(list)
            for i, row in enumerate(rows):
                strata[row["lang"], row["emotion"]].append(i)
            for (lang, emotion), ids in sorted(strata.items()):
                groups[f"{name}/{split}/{lang}/{emotion}"] = (dataset, split, rng.choice(ids, min(4, len(ids)), replace=False))
    return groups


@torch.no_grad()
def monitor(model, groups, rank, world):
    model.eval()
    sums = torch.zeros((len(groups), 2, 7), dtype=torch.float64, device="cuda")
    for totals, (dataset, split, order) in zip(sums, groups.values(), strict=True):
        for i in order[rank::world]:
            row = dataset.rows[split][i]
            x, y = dataset.batch(split, [i], "cuda")
            draw = int.from_bytes(hashlib.blake2s(row["id"].encode(), digest_size=4).digest(), "big")
            for mode, use_plan in enumerate((True, False)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, values = model(row, x, y, draw, use_plan)
                totals[mode, :6] += values
                totals[mode, 6] += 1
    dist.all_reduce(sums)
    result = {}
    for label, modes in zip(groups, sums.tolist(), strict=True):
        result[label] = {}
        for mode, values in zip(("predicted", "tag_only"), modes, strict=True):
            loss, right, wrong, plan, hinge, spk = (v / values[6] for v in values[:6])
            contrast = not label.endswith("/neutral")
            result[label][mode] = dict(n=int(values[6]), speaker_loss=spk, loss=loss, right_ce=right, plan_loss=plan,
                                       wrong_ce=wrong if contrast else None, gap=wrong - right if contrast else None,
                                       contrast_hinge=hinge if contrast else None)
    model.train()
    return result


def train(args, rank, world):
    work, folder = args.work, args.work / args.arm
    folder.mkdir(exist_ok=True, parents=True)
    if rank == 0:
        (work / "target_cache").mkdir(exist_ok=True)
    checkpoint = args.joint / "stage2/model.pt"
    marker = read(args.joint / "stage2/done.json")
    if marker["artifact_sha256"] != INIT_SHA or marker["step"] != 21232:
        raise ValueError("Expected the final, matched Joint step 21232 export")
    extra = work / "data"
    prepared = read(extra / "done.json")
    if rank == 0:
        if digest(checkpoint) != INIT_SHA:
            raise ValueError("Final Joint checkpoint contents changed")
        if digest(args.joint / "data/joint_data.json") != marker["signature"]["data"]:
            raise ValueError("Original Joint feature provenance changed")
        if any(digest(extra / filename) != expected for filename, expected in prepared["files"].items()):
            raise ValueError("Expresso prepared feature contents changed")
    dist.barrier()
    original = JointData(args.original, args.joint / "data")
    added = AddedData(extra, original)
    batch = BATCH * world
    if RENDER_DIR:
        render_path({"id": ""})                            # index the render folder
        if not _RENDER_IDS:
            raise ValueError(f"No renders found in {RENDER_DIR}")
    signature = dict(arm=args.arm, init_sha=INIT_SHA, original_data=marker["signature"]["data"],
                     added_data=digest(extra / "done.json"), leading_rows=len(original.rows["train"]),
                     added_rows=len(added.rows["train"]), global_batch=batch, epochs=EPOCHS,
                     margin=MARGIN, contrast=CONTRAST, plan_weight=PLAN_WEIGHT, tag_only_share=TAG_ONLY_SHARE,
                     rates=RATES, seed=SEED, e=dict(base=E_BASE, no_bho=NO_BHO, e4=[E4_ON, E4_INIT, E4_STEPS, E4_TARGET, E4_EMO_W, E4_CE_W, E4_EXCLUDE], render=[RENDER_DIR, len(_RENDER_IDS)], svc=[SVC_ON, SVC_STEPS], full=[FULL, HI_REPEAT], lora_scale=LORA_SCALE, guide=GUIDE, neutral_rows=E_NEUTRAL_ROWS, emo_share=EMO_SHARE, emo_w=EMO_W, kl=KL_W, spk_delta=SPK_DELTA, lora=LORA), speaker_loss=dict(on=SPK_ON, ecapa=SPK_E, wavlm=SPK_W, ratio=SPK_RATIO),
                     code=digest(Path(__file__).resolve()))
    if (folder / "done.json").is_file():
        if read(folder / "done.json")["signature"] != signature:
            raise ValueError("Existing completed experiment has different input provenance")
        return
    if not args.smoke and read(folder / "smoke.json")["signature"] != signature:
        raise ValueError("Preflight must verify these exact data, model and training settings")
    model = initialize(checkpoint, args.original, added, work / "target_cache")
    if not np.array_equal(model.enrollment_norm.numpy(), original.norm):
        raise ValueError("Final checkpoint and original Joint normalization differ")
    if E4_ON and E4_INIT and not args.smoke and not (folder / "resume.pt").is_file():
        load_delta(model, torch.load(E4_INIT, map_location="cpu", weights_only=False)["delta"])
        if rank == 0:
            print(f"E4 starts from {E4_INIT}", flush=True)
    params = parameters(model)
    if any(not name.startswith("net.llm.") or ".lora_" not in name for name in params if name.startswith("net.")):
        raise ValueError("Expected only the new adapters to be trainable in the speech backbone")
    groups = [dict(params=[p for key, p in params.items() if key.startswith(part + ".")], lr=rate)
              for part, rate in RATES.items()]
    if any(not group["params"] for group in groups) or sum(len(g["params"]) for g in groups) != len(params):
        raise ValueError("Expected matching nonempty LoRA, planner and conditioner groups")
    opt = torch.optim.AdamW(groups, fused=True, weight_decay=.01)
    ddp = DistributedDataParallel(model, device_ids=[0], broadcast_buffers=False, gradient_as_bucket_view=True)
    base, new = original.rows["train"], added.rows["train"]
    orders = [make_order_e(base, new, epoch, batch) for epoch in range(EPOCHS)]
    per_epoch = len(orders[0][0])
    total = EPOCHS * per_epoch
    subsets = monitors(original, added)
    state_path = folder / "resume.pt"
    step, history, elapsed = 0, [], 0.
    if state_path.is_file() and not args.smoke:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Requested run differs from its continuation signature")
        load_delta(model, state["delta"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"][rank][0])
        torch.cuda.set_rng_state(state["rng"][rank][1])
        step, history, elapsed = state["step"], state["history"], state["elapsed"]
        del state
    else:
        torch.manual_seed(SEED + rank)

    def evaluate():
        history.append(dict(step=step, strata=monitor(model, subsets, rank, world)))
        if rank == 0:
            write(folder / "curves.json", history)

    model.train()
    if not history and not args.smoke:
        evaluate()
    start, initial = time.monotonic(), step
    last_logged = step
    recent = torch.zeros(7, dtype=torch.float64, device="cuda")
    e4acc = torch.zeros(4, dtype=torch.float64, device="cuda")          # voice-only rows: count, critic score of the requested emotion, voice loss, emotion loss
    while step < total:
        epoch, update = divmod(step, per_epoch)
        ids = orders[epoch][0][update, rank::world]
        if args.smoke:
            ids = [next(i for i, row in enumerate(base) if row["emotion"] == label) for label in ("angry", "happy", "sad", "neutral")]
            if E4_ON:                                          # the smoke must also run one voice-only row
                ids[2] = E4_FLAG + len(base) + next(j for j, r in enumerate(new) if r["emotion"] == "neutral")
        factor = min(1., (step + 1) / 150) * (.2 + .8 * (1 + math.cos(math.pi * step / total)) / 2)
        for group, rate in zip(opt.param_groups, RATES.values(), strict=True):
            group["lr"] = factor * rate
        opt.zero_grad(set_to_none=True)
        for micro, i in enumerate(ids):
            e4 = int(i) >= E4_FLAG
            i = int(i) - E4_FLAG if e4 else int(i)
            dataset, index = (original, i) if i < len(base) else (added, i - len(base))
            row = dataset.rows["train"][index]
            if e4:
                row = dict(row, e4=True)
            x, y = dataset.batch("train", [index], "cuda")
            draw = step * batch + rank + micro * world
            use_plan = micro % 2 == 0 if args.smoke else random.Random(SEED + 47 * draw).random() >= TAG_ONLY_SHARE
            with ddp.no_sync() if micro + 1 < len(ids) else nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics = ddp(row, x, y, draw, use_plan)
                (loss / len(ids)).backward()
            recent[:6] += metrics
            if e4:
                e4acc += torch.stack((metrics.new_ones(()), metrics[4], metrics[5], metrics[2]))
            recent[6] += row["emotion"] in WRONG
        grad = nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=False)
        if not bool(torch.isfinite(grad)):
            # A non-finite gradient (rare, from the speaker-loss path) would end the run. Every rank holds the same all-reduced gradient, so all
            # ranks drop this update together.
            opt.zero_grad(set_to_none=True)
            if rank == 0:
                print(f"step {step}: non-finite gradient, update skipped", flush=True)
        if args.smoke:
            witness = {part: torch.stack([p.grad.detach().float().square().sum() for p in g["params"]
                                         if p.grad is not None]).sum().sqrt().item()
                       for part, g in zip(RATES, groups, strict=True)}
            if any(not math.isfinite(v) or v <= 0 for v in witness.values()):
                raise ValueError(f"Missing trainable-group gradient: {witness}")
            opt.step()
            evidence = [None] * world
            dist.all_gather_object(evidence, dict(rank=rank, group_grad_norm=witness, loss=float(recent[0] / BATCH),
                                                  peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3))
            if rank == 0:
                write(folder / "smoke.json", dict(signature=signature, ranks=evidence))
            return
        opt.step()
        step += 1
        if step % 50 == 0 or step == initial + 1:
            dist.all_reduce(recent)
            dist.all_reduce(e4acc)
            if rank == 0:
                step_time = (time.monotonic() - start) / (step - initial)
                if E4_ON and e4acc[0] > 0:
                    write(folder / "e4_progress.json", dict(step=step, rows=int(e4acc[0]), critic_score=float(e4acc[1] / e4acc[0]), voice_loss=float(e4acc[2] / e4acc[0]), emotion_loss=float(e4acc[3] / e4acc[0])))
                write(folder / "progress.json", dict(step=step, total=total, epoch=epoch + 1,
                                                     seconds_per_update=step_time, loss=float(recent[0]) / (batch * (step - last_logged)),
                                                     grad_norm=float(grad), eta_minutes=(total - step) * step_time / 60))
            recent.zero_()
            e4acc.zero_()
            last_logged = step
        end_epoch = step % per_epoch == 0
        if end_epoch or step % 400 == 0:
            evaluate()
        pause = torch.tensor(int(time.monotonic() - start >= args.minutes * 60), device="cuda")
        dist.all_reduce(pause, op=dist.ReduceOp.MAX)
        if step % 300 == 0 or pause.item() or end_epoch:
            rng = [None] * world
            dist.all_gather_object(rng, (torch.get_rng_state(), torch.cuda.get_rng_state()))
            if rank == 0:
                weights = {k: p.detach().cpu() for k, p in params.items()}
                if end_epoch:                                     # a usable checkpoint after every epoch: benchmark and listen to epoch 1 while epoch 2 trains
                    save_torch(folder / f"delta_ep{epoch + 1}.pt", dict(delta=weights, signature=signature))
                save_torch(state_path, dict(signature=signature, delta=weights, optimizer=opt.state_dict(), step=step,
                                            history=history, elapsed=elapsed + time.monotonic() - start, rng=rng))
                if end_epoch:
                    order = orders[epoch][0].reshape(-1) % E4_FLAG
                    write(folder / f"coverage_{epoch + 1}.json", dict(rows=int(len(order)), labels=dict(Counter((base[i] if i < len(base) else new[i - len(base)])["emotion"] for i in order)),
                                                                     langs=dict(Counter((base[i] if i < len(base) else new[i - len(base)])["lang"] for i in order))))
            dist.barrier()
        if pause.item() and step < total:
            if rank == 0:
                write(folder / f"paused_{os.environ['JOB_ID']}.json", dict(step=step))
            return
    if rank == 0:
        artifact = folder / "delta.pt"
        save_torch(artifact, dict(delta={k: p.detach().cpu() for k, p in params.items()}, signature=signature))
        write(folder / "done.json", dict(step=step, signature=signature, artifact=artifact.name,
                                         sha256=digest(artifact), seconds=elapsed + time.monotonic() - start))
    dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=float(os.environ.get("E_MINUTES", "93")))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world not in (1, 2, 4) or torch.cuda.device_count() != 1:
        raise ValueError("Expected four GPU ranks with precisely one CUDA device per rank")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        train(args, rank, world)
    except BaseException:
        # print the error NOW and take the whole job down: otherwise this rank blocks in destroy_process_group while the others wait in a collective
        import sys
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    finally:
        dist.destroy_process_group()
