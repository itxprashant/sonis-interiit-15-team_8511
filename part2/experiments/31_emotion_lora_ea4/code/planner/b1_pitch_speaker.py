"""Estimate a pitch gradient from actual frozen B1 synthesis and WavLM speaker scores."""
import json
import time
import zlib
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch

from prosody_planner import LS, PS, TS, ProsodyTransformer
from p2bench import MODELS as SCORER_MODELS, load16
from semantic_pitch import EMOTIONS, SEED, read

ROOT = Path("<ROOT>")
RUNS = ROOT / "t1_bench/runs"
SOURCE = RUNS / "pitch_semantic_v2_20261127"
ORIGINAL = RUNS / "pitch_semantic_10k_20261125"
EVERY = 96
WARMUP = 192
EPSILON_ST = 1.0
WEIGHT = 0.5
MODES = 4


class SpeakerScorer:
    def __init__(self):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        path = SCORER_MODELS / "wavlm-base-plus-sv"
        self.fe = AutoFeatureExtractor.from_pretrained(str(path))
        self.sv = WavLMForXVector.from_pretrained(str(path)).cuda().eval().requires_grad_(False)

    @torch.no_grad()
    def embed(self, path):
        # The WavLM branch of p2bench.Scorers.emb, omitting its separate ECAPA diagnostic.
        inputs = self.fe(load16(path), sampling_rate=16000, return_tensors="pt", padding=True)
        vector = self.sv(input_values=inputs["input_values"].cuda()).embeddings
        return torch.nn.functional.normalize(vector, dim=-1)[0].cpu()

    @lru_cache(maxsize=512)
    def enrollment(self, path):
        return self.embed(path)

    def similarity(self, path, ref):
        return float(self.embed(path) @ self.enrollment(ref))

    def wave_similarity(self, wave, sample_rate, ref):
        # Use the same PCM-16 WAV and official path-based loader as held-out synthesis.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generated.wav"
            sf.write(path, wave, sample_rate, subtype="PCM_16")
            return self.similarity(path, ref)


def training_cases(work, b1):
    from make_plans import enrollment
    from tracks import file_for

    held_voices = {row["spk"] for row in read(b1 / "eval.json")}
    english = {row["id"]: row for row in read(work / "english_train.json")}
    with np.load(work / "train.npz") as archive:
        indices = {ident: i for i, ident in enumerate(archive["ids"].tolist())}
    with np.load(ORIGINAL / "prosody_context_full.npz") as archive:
        texts = set(archive["texts"].tolist())
    rows = {}
    for row in read(SOURCE / "en_train.json"):
        if (row["id"] not in english or row["id"] not in indices or row["corpus"] != "crema"
                or row["emotion"] not in ("happy", "angry") or row["spk"] in held_voices or row["text"] not in texts):
            continue
        prompt = enrollment(row)
        if prompt is None:
            continue
        ref, ref_text = prompt
        track = next((path for folder in (b1, SOURCE, ORIGINAL)
                      if (path := file_for(folder, ref)).is_file()), None)
        if track is None or not Path(ref).is_file():
            continue
        idx = indices[row["id"]]
        rows[idx] = dict(english[row["id"]], idx=idx, ref=ref, ref_text=ref_text, real=row["path"],
                         track=str(track), seed=zlib.crc32(row["id"].encode()) & 0x7fffffff)
    return rows


def schedule(batches, candidates):
    selected = {}
    for due in range(WARMUP, len(batches) + 1, EVERY):
        for step in range(due, min(due + EVERY, len(batches) + 1)):
            row = next((candidates[i] for i in batches[step - 1] if i in candidates), None)
            if row is not None:
                selected[step] = row
                break
    if not selected:
        raise ValueError("No eligible in-batch speaker-loss cases")
    return selected


@torch.inference_mode()
def frozen_loudness(rows):
    checkpoint = torch.load(ORIGINAL / "prosody_joint.pt", map_location="cpu", weights_only=False)
    with np.load(ORIGINAL / "prosody_context_full.npz") as archive:
        lookup = {text: i for i, text in enumerate(archive["texts"].tolist())}
        features = archive["features"][[lookup[row["text"]] for row in rows]]
    text = torch.from_numpy(features).cuda()
    net = ProsodyTransformer(text.shape[-1])
    nlabels, width = checkpoint["model"]["emotion.weight"].shape
    net.emotion = torch.nn.Embedding(nlabels, width)
    net.load_state_dict(checkpoint["model"])
    net.cuda().eval()
    mean, std = checkpoint["norm"]
    labels = torch.tensor([EMOTIONS.index(row["emotion"]) for row in rows], device="cuda")
    regs = torch.tensor([[(row["register"] - 7)/8, (row["ref_db"] - mean[0])/std[0],
                          (row["ref_tilt"] - mean[1])/std[1]] for row in rows], dtype=torch.float32, device="cuda")
    return [
        dict(plan=dict(loud=loud.tolist(), tilt=float(tilt)), register=row["register"], ref_tilt=row["ref_tilt"])
        for row, loud, tilt in zip(rows, *predict_loudness(net, text, labels, regs))
    ]


def predict_loudness(net, text, labels, regs):
    loudness, tilts = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for inputs in zip(text.split(32), labels.split(32), regs.split(32)):
            _, _, _, level, shape, tilt, _ = net(*inputs)
            loudness.extend(((level[:, None] + shape) * LS).cpu().numpy())
            tilts.extend((tilt * TS).cpu().numpy())
    return loudness, tilts


def smooth_direction(rng, points):
    x = (np.arange(points) + .5) / points
    basis = np.sqrt(2) * np.cos(np.pi * np.arange(MODES)[:, None] * x)
    basis[0] = 1
    return ((rng.choice([-1, 1], MODES) @ basis) / np.sqrt(MODES)).astype(np.float32)


class SpeakerLoss:
    def __init__(self, work, b1, batches):
        from control3c import Control
        from frame_tts3 import EMOTIONS as B1_EMOTIONS
        from omnivoice import OmniVoice
        from peft import PeftModel

        self.rows = schedule(batches, training_cases(work, b1))
        self.steps = set(self.rows)
        with torch.random.fork_rng(devices=[0]):
            self.entries = dict(zip(self.rows, frozen_loudness(list(self.rows.values()))))
            weights = b1 / "adapter_J3"
            self.net = OmniVoice.from_pretrained(str(ROOT / "models/omnivoice"), device_map="cuda:0",
                                                  dtype=torch.float16).eval()
            self.net.llm = PeftModel.from_pretrained(self.net.llm, weights).eval()
            self.net.requires_grad_(False)
            self.ctl = Control(self.net.config.llm_config.hidden_size).to(self.net.device).eval()
            self.ctl.load_state_dict(torch.load(weights / "condition.pt", map_location=self.net.device, weights_only=True))
            self.ctl.requires_grad_(False)
            self.ctl.attach(self.net)
            self.judge = SpeakerScorer()
        self.emotions = B1_EMOTIONS
        self.out = work / "speaker"
        self.log = self.out / "speaker_updates.jsonl"
        self.log.touch(exist_ok=True)
        (self.out / "speaker_cases.json").write_text(json.dumps(self.rows, ensure_ascii=False), encoding="utf-8")
        reference_path = self.out / "speaker_config.json"
        if reference_path.is_file():
            previous = read(reference_path)
            if previous["cases"] != [row["id"] for row in self.rows.values()]:
                raise ValueError("The speaker-loss training cases changed during a resume")
            self.reference_mean = previous["real_enrollment_cosine"]
        else:
            self.reference_mean = float(np.mean([self.judge.similarity(row["real"], row["ref"])
                                                 for row in self.rows.values()]))
            config = dict(cases=[row["id"] for row in self.rows.values()], real_enrollment_cosine=self.reference_mean,
                          epsilon_st=EPSILON_ST, weight=WEIGHT, warmup=WARMUP, interval=EVERY, smooth_modes=MODES)
            temporary = reference_path.with_suffix(".part")
            temporary.write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(reference_path)

    @lru_cache(maxsize=256)
    def ref_stats(self, path, track):
        from plan_frames import frame_prosody, reference_stats
        from tracks import median, waveform

        return median(np.load(track, allow_pickle=False)), reference_stats(frame_prosody(waveform(path)))

    @torch.inference_mode()
    def similarity(self, row, original, curve, voiced):
        from plan_frames import build_plan
        from tracks import SR

        entry = dict(original, plan=dict(original["plan"], pitch=curve, voiced=voiced))
        centre, stats = self.ref_stats(row["ref"], row["track"])
        self.ctl.emotion = self.emotions.index(row["emotion"])
        self.ctl.provider = lambda count: build_plan(entry, "plan", "plan", count, centre, stats)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(row["seed"])
            wave = self.net.generate(text=row["text"], language="en", ref_audio=row["ref"], ref_text=row["ref_text"])[0]
        wave = np.asarray(wave, dtype=np.float32).reshape(-1)
        if len(wave) < SR // 5 or not np.isfinite(wave).all() or not np.any(wave):
            raise ValueError(f"Invalid B1 synthesis for {row['id']}")
        return self.judge.wave_similarity(wave, SR, row["ref"])

    def gradient(self, step, net, bank, train, forward):
        start = time.monotonic()
        row, entry = self.rows[step], self.entries[step]
        net.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            level, shape, logits = forward(net, bank, [v[row["idx"]:row["idx"]+1] for v in train], None)
        net.train()
        curve = ((level[:, None]+shape)*PS)[0]
        samples = curve.detach().cpu().numpy()
        voiced = (logits[0].detach() >= 0).cpu().numpy()
        direction = smooth_direction(np.random.default_rng(SEED + 6 + step), len(samples))
        plus = self.similarity(row, entry, samples + EPSILON_ST*direction, voiced)
        minus = self.similarity(row, entry, samples - EPSILON_ST*direction, voiced)
        denominator = self.reference_mean if self.reference_mean > 0 else 1.
        slope = (minus - plus) / (2*EPSILON_ST*denominator)
        # Four orthogonal low-frequency modes. The gradient of the surrogate is the
        # antithetic estimate for one minus the unclipped English similarity ratio.
        projected = (curve * torch.from_numpy(direction).to(curve.device)).mean()
        surrogate = WEIGHT * MODES * slope * (projected - projected.detach())
        head_grad = torch.autograd.grad(surrogate, net.frame.weight, retain_graph=True)[0]
        norm = float(head_grad[0].norm())
        self.record = dict(step=step, case=row["id"], similarity_plus=plus, similarity_minus=minus,
                           directional_loss_slope=slope, pitch_shape_gradient_norm=norm,
                           seconds=round(time.monotonic()-start, 2))
        return surrogate

    def record_update(self, change):
        self.record["pitch_head_parameter_change"] = change
        with self.log.open("a", encoding="utf-8") as out:
            out.write(json.dumps(self.record, allow_nan=False) + "\n")
        print("speaker loss", self.record, flush=True)
