"""Infer the frozen planners from target text and the actual emotional enrollment."""

import argparse
from pathlib import Path

import numpy as np
import torch

from b_emoprompt_eval import B1, BRANCH, FIT, read, write
from b1_pitch_fit import VARIANTS, predict
from b1_pitch_speaker import ORIGINAL
from plan_frames import frame_prosody, reference_stats
from prosody_planner import B1FrameTags, LS, PS, TS, ProsodyTransformer, predicted
from semantic_pitch import EMOTIONS
from tracks import file_for, load_pitch, median, usable, waveform


def inputs(rows, statistics, norm, device):
    mean, std = norm
    registers = [[(pitch - 7) / 8, (db - mean[0]) / std[0], (tilt - mean[1]) / std[1]]
                 for pitch, db, tilt in statistics]
    return [torch.arange(len(rows), device=device),
            torch.tensor([EMOTIONS.index(row["emotion"]) for row in rows], device=device),
            torch.tensor(registers, dtype=torch.float32, device=device)]


def features(bank, texts, rows, device):
    index = {text: position for position, text in enumerate(texts)}
    return torch.from_numpy(np.asarray(bank[[index[row["text"]] for row in rows]], dtype=np.float16)).to(device)


def enrollment_statistics(work, refs):
    output = {}
    for ref in refs:
        if not file_for(work, ref).is_file():
            raise ValueError(f"Missing pitch track for enrollment {ref}")
        track = load_pitch(work, ref)
        if usable(track).sum() < 8:
            raise ValueError(f"Insufficient voiced enrollment frames in {ref}")
        db, tilt = reference_stats(frame_prosody(waveform(ref)))
        output[ref] = [float(median(track)), float(db), float(tilt)]
    return output


def plans_for(rows, statistics, original, curves, masks):
    plans = {}
    for row, params, old, curve, mask in zip(rows, statistics, original, curves, masks, strict=True):
        centre, db, tilt = params
        plans[row["id"]] = dict(register=centre, ref_db=db, ref_tilt=tilt, actual_enrollment=params,
                                plan=dict(old, pitch=curve.tolist(), voiced=mask.astype(int).tolist()))
    return plans


def build(work):
    device = torch.device("cuda:0")
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    rows = read(work / "manifest.json")
    if len(rows) != 48 or len({r["id"] for r in rows}) != 48:
        raise ValueError("Expected 48 unique evaluation rows")
    refs = {r["ref"] for r in rows}
    if refs != set(read(work / "pitch_inputs.json")):
        raise ValueError("Pitch extraction manifest differs from the actual enrollments")
    cache = enrollment_statistics(work, refs)
    statistics = [cache[row["ref"]] for row in rows]
    out = work / "plans"
    out.mkdir(exist_ok=True)

    checkpoint = torch.load(ORIGINAL / "prosody_joint.pt", map_location="cpu", weights_only=False)
    with np.load(ORIGINAL / "prosody_context_full.npz", allow_pickle=False) as archive:
        bank = features(archive["features"], archive["texts"].tolist(), rows, device)
    net = ProsodyTransformer(bank.shape[-1])
    net.emotion = torch.nn.Embedding(*checkpoint["model"]["emotion.weight"].shape)
    net.load_state_dict(checkpoint["model"])
    net.to(device).eval()
    original = predicted(net, inputs(rows, statistics, checkpoint["norm"], device), bank, device)
    shared = [dict(loud=curve.tolist(), tilt=float(tilt)) for curve, tilt in zip(
        (original["l_level"][:, None] + original["l_shape"]) * LS, original["tilt"] * TS, strict=True)]
    write(out / "original_plan.json", plans_for(rows, statistics, shared,
          (original["p_level"][:, None] + original["p_shape"]) * PS, original["voice"] >= 0))
    del net, checkpoint, bank

    fit = work.parent / FIT
    b1 = work.parent / BRANCH / B1 / "adapter_J3/condition.pt"
    bank = features(np.load(fit / "bank.npy", mmap_mode="r"), read(fit / "texts.json"), rows, device)
    torch.set_float32_matmul_precision("high")
    for name in VARIANTS:
        ckpt = torch.load(fit / name / "predictor.pt", map_location="cpu", weights_only=True)
        if ckpt["variant"] != name or tuple(ckpt["emotions"]) != tuple(EMOTIONS):
            raise ValueError(f"Unexpected predictor checkpoint for {name}")
        net = ProsodyTransformer(bank.shape[-1])
        if name != "label":
            net.emotion = B1FrameTags(b1)
            if net.emotion.sha256 != ckpt["b1_sha256"]:
                raise ValueError(f"B1 tag weights differ for {name}")
        net.load_state_dict(ckpt["model"])
        net.to(device)
        prior = tuple(values.to(device) for values in ckpt["prior"]) if ckpt["prior"] is not None else None
        curve, mask = predict(net, bank, inputs(rows, statistics, ckpt["norm"], device), prior)
        write(out / f"{name}.json", plans_for(rows, statistics, shared, curve, mask))
        print(f"{name}: {len(curve)} plans from actual enrollment", flush=True)


def score_references(work):
    """Score real target recordings separately from generation and plan inference."""
    from b_enroll_seed_score import score

    rows = read(work / "manifest.json")
    targets = {r["id"]: r["emotional"] for r in read(work.parent / FIT / "code/canonical48.json")}
    if len(targets) != 48 or targets.keys() != {r["id"] for r in rows}:
        raise ValueError("The reference recordings differ from the benchmark targets")
    directory = work / "references"
    directory.mkdir(exist_ok=True)
    for ident, audio in targets.items():
        path = directory / (ident + ".wav")
        if not path.is_symlink():
            path.symlink_to(audio)
        if path.resolve(strict=True) != Path(audio).resolve(strict=True):
            raise ValueError(f"Reference target differs for {ident}")
    for stratum, field in (("neutral", "neutral_ref"), ("emotional", "ref")):
        dest = work / f"real_{stratum}.json"
        if not dest.is_file():
            score([dict(row, ref=row[field]) for row in rows], directory, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--references", action="store_true")
    args = parser.parse_args()
    (score_references if args.references else build)(args.work)
