"""Build the evaluation items, the three kinds of plan for each, and the conditioner's training manifest.

Evaluation voices are the 12 CREMA-D actors the joint prosody planner never trained on (its en_acted split). The
conditioner's training manifest is the earlier F0 run's, minus any of those actors, so no voice is seen by either model.
Plans per item (all relative to the planner's reference, the pooled neutral clips):
  oracle  what the real emotional clip did
  plan    the joint prosody planner's prediction from text, emotion and the neutral register
  avg     the per-emotion average of the planner's 10,000 English training clips
"""

import argparse
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from prosody_planner import (LS, PS, TS, ProsodyTransformer, add_prosody, average_prediction, predicted, to_arrays)
from semantic_pitch import read
from semantic_pitch_large import targets

TEXT = {
    "DFA": "Don't forget a jacket.", "IEO": "It's eleven o'clock.", "IOM": "I'm on my way to the meeting.",
    "ITH": "I think I have a doctor's appointment.", "ITS": "I think I've seen this before.",
    "IWL": "I would like a new alarm clock.", "IWW": "I wonder what this is about.", "MTI": "Maybe tomorrow it will be cold.",
    "TAI": "The airplane is almost full.", "TIE": "That is exactly what happened.", "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
EMOTIONS = ("happy", "angry")


RATED = Path("<ROOT>/t1_bench/runs/emo_cr")


def order(ident):
    return zlib.crc32(ident.encode())


def confirmed_stems(rated):
    """Stems of real CREMA-D clips that listeners' votes confirmed as the intended emotion (the sprint's own filter)."""
    stems = set()
    for pack in ("crema", "crema_af"):
        for r in json.loads((rated / pack / "manifest.json").read_text()):
            if r.get("confirmed") and r.get("role") == "real" and r.get("ver") == "orig":
                stems.add(Path(r["path"]).stem)
    return stems


def enrollment(row):
    """First neutral reference whose sentence differs from the target sentence (OmniVoice copies a prompt that says the same words)."""
    for ref in row["refs"]:
        code = Path(ref).stem.split("_")[1]
        if code in TEXT and TEXT[code] != row["text"]:
            return ref, TEXT[code]
    return None


def choose(pool, unseen_ids, smoke, rated):
    """Per speaker and emotion: one clip with a sentence the planner trained on, one with a sentence it never saw.

    Only clips whose emotion listeners confirmed, and with an enrollment clip that says different words."""
    cells = defaultdict(list)
    for r in pool:
        if r["emotion"] in EMOTIONS and Path(r["path"]).stem in rated and enrollment(r) is not None:
            cells[r["spk"], r["emotion"]].append(r)
    speakers = sorted({s for s, e in cells if all((s, x) in cells for x in EMOTIONS)})
    if smoke:
        speakers = speakers[:2]
    picked = []
    for s in speakers:
        for e in EMOTIONS:
            group = sorted(cells[s, e], key=lambda r: order(r["id"]))
            seen = [r for r in group if r["id"] not in unseen_ids]
            new = [r for r in group if r["id"] in unseen_ids]
            chosen = seen[:1] + new[:1] if not smoke else (seen or new)[:1]
            chosen += [r for r in group if r not in chosen][:max(0, (1 if smoke else 2) - len(chosen))]
            picked += chosen
    return picked


def choose_everything(pool, confirmed):
    """Every happy and angry clip of the held-out voices that has an enrollment clip with different words (no listener filter;
    each item records whether listeners confirmed its emotion)."""
    return sorted((r for r in pool if r["emotion"] in EMOTIONS and enrollment(r) is not None), key=lambda r: order(r["id"]))


def scalar(x):
    return float(np.asarray(x))


def run(planner, work, source, smoke, rated=RATED, everything=False):
    work.mkdir(parents=True, exist_ok=True)
    parts = {k: read(planner / f"{k}.json") for k in ("en_train", "en_acted", "en_unseen_text")}
    parts = add_prosody(planner, targets(planner, parts))
    english = parts["en_train"]
    if (planner / "en_reserve.json").is_file() and len(english) < 10_000:
        reserve = add_prosody(planner, targets(planner, {"reserve": read(planner / "en_reserve.json")}))["reserve"]
        english = english + reserve[:10_000 - len(english)]
    if len(english) < 9_500:
        raise ValueError(f"Only {len(english)} usable English training clips; expected about 10,000")

    unseen_ids = {r["id"] for r in parts["en_unseen_text"]}
    pool = {r["id"]: r for r in parts["en_acted"] + parts["en_unseen_text"]}
    confirmed = confirmed_stems(rated)
    if everything:
        rows = choose_everything(list(pool.values()), confirmed)
        if smoke:
            rows = rows[:6]
    else:
        rows = choose(list(pool.values()), unseen_ids, smoke, confirmed)
    if not rows:
        raise ValueError("No evaluation items")
    if torch.cuda.is_available():     # the planner's own training run switched these off; keep its numerics
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.mha.set_fastpath_enabled(False)

    ckpt = torch.load(planner / "prosody_joint.pt", map_location="cpu", weights_only=False)
    cache = np.load(planner / "prosody_context_full.npz", allow_pickle=False)
    texts = cache["texts"].tolist()
    ids = {t: i for i, t in enumerate(texts)}
    missing = sorted({r["text"] for r in rows} - set(ids))
    if missing:
        raise ValueError(f"No cached text features for {missing}")
    bank = torch.as_tensor(np.asarray(cache["features"], dtype=np.float16))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ProsodyTransformer(bank.size(-1)).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    arrays = to_arrays(rows, ids, device, ckpt["norm"])
    pred = predicted(net, arrays, bank.to(device), device)
    avg = average_prediction(english, rows)
    print(f"joint planner checkpoint step {ckpt['step']}, dev ratio {ckpt['dev_ratio']:.3f}", flush=True)

    items, plans = [], {}
    for i, r in enumerate(rows):
        ref, ref_text = enrollment(r)
        ident = r["id"].replace("/", "_")
        items.append(dict(id=ident, spk=r["spk"], text=r["text"], lang="en", emotion=r["emotion"], ref=ref,
                          ref_text=ref_text, emotional=r["path"], seed=order(ident) & 0x7fffffff,
                          unseen_text=r["id"] in unseen_ids, confirmed=Path(r["path"]).stem in confirmed))
        plans[ident] = dict(
            register=scalar(r["register"]), ref_db=scalar(r["ref_db"]), ref_tilt=scalar(r["ref_tilt"]),
            real=dict(pitch_level=scalar(r["level"]), loud_level=scalar(r["llevel"]), tilt=scalar(r["tilt"])),
            oracle=dict(pitch=r["curve"].tolist(), voiced=r["mask"].astype(int).tolist(),
                        loud=r["lcurve"].tolist(), tilt=scalar(r["tilt"])),
            plan=dict(pitch=((pred["p_level"][i] + pred["p_shape"][i]) * PS).tolist(),
                      voiced=(pred["voice"][i] >= 0).astype(int).tolist(),
                      loud=((pred["l_level"][i] + pred["l_shape"][i]) * LS).tolist(),
                      tilt=scalar(pred["tilt"][i] * TS)),
            avg=dict(pitch=((avg["p_level"][i] + avg["p_shape"][i]) * PS).tolist(),
                     voiced=np.asarray(avg["voice"][i]).astype(int).tolist(),
                     loud=((avg["l_level"][i] + avg["l_shape"][i]) * LS).tolist(),
                     tilt=scalar(avg["tilt"][i] * TS)))
    held = {i["spk"] for i in items} | {r["spk"] for r in parts["en_acted"] + parts["en_unseen_text"]}
    old = json.loads((source / "train.json").read_text())
    train = [r for r in old if r["spk"] not in held]
    if len(train) < 200:
        raise ValueError(f"Only {len(train)} training pairs left after removing the evaluation voices")
    (work / "eval.json").write_text(json.dumps(items, indent=1))
    (work / "plans.json").write_text(json.dumps(plans))
    (work / "train.json").write_text(json.dumps(train, indent=1))
    inputs = {p for r in train for p in (r["ref"], r["neutral"], r["emotional"])}
    inputs |= {i["ref"] for i in items} | {i["emotional"] for i in items}
    (work / "inputs.json").write_text(json.dumps(sorted(inputs)))
    print(f"{len(items)} evaluation items over {len({i['spk'] for i in items})} voices "
          f"({sum(i['unseen_text'] for i in items)} with sentences unseen by the planner); "
          f"{len(train)} training pairs over {len({r['spk'] for r in train})} voices "
          f"({len(old) - len(train)} removed); {len(inputs)} audio files for pitch tracks", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("planner", type=Path, help="the 10k planner run directory (read only)")
    p.add_argument("work", type=Path)
    p.add_argument("--source", type=Path, required=True, help="earlier F0 run directory holding train.json")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--rated", type=Path, default=RATED, help="directory holding the crema and crema_af vote manifests")
    p.add_argument("--everything", action="store_true", help="all happy and angry clips of the held-out voices, not the 48 chosen ones")
    a = p.parse_args()
    run(a.planner, a.work, a.source, a.smoke, a.rated, a.everything)
