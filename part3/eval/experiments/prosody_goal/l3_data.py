"""L3 training data: Track P's aligned utterances -> pause-tagged text -> upstream OmniVoice shards.

    python -m eval.experiments.prosody_goal.l3_data build --labels $W/prosody_goal/p_align/labels \
        --manifest $W/prosody_goal/p_align/manifest --out $W/prosody_goal/l3/data/full [--scale 0.0833]      # CPU, no audio
    python -m eval.experiments.prosody_goal.l3_data pack --samples .../samples.jsonl --out .../shards --tts $R/models/omnivoice   # GPU

``build`` reads ``<set>/shard_*.{utterances,boundaries}.jsonl`` (``p_align``) and the manifest shard of the same name
(for where the audio is), decides per utterance whether it can be tagged, writes every tag into the text
(``word <|bnd_k|> word``), leaves 15% of the utterances untagged, and takes the hours each set is given. Everything is
a function of the rows and of seed 4 (``shared.rng.rng_for("pgoal_l3", ...)``): the same inputs give the same file.
``pack`` encodes the audio as the scaffold does for a training target (mono, 24 kHz, peak 0.9, Higgs v2 tokens) and
writes the upstream layout: ``shard_NNN.tar`` (``<key>.npy`` int16 [8, T]) + ``labels_NNN.jsonl`` + ``data.lst`` +
``data_config.json``. Half the samples (README L3-2 d) are upstream's explicit-prompt layout, the one ``generate()``
builds: ``clean_start_token_idx`` at a word boundary 10-30% into the utterance (aligner A's times), ``<|denoise|>`` in
the style. The other half is the plain layout, where the processor takes the first 0-30% of the frames as the prompt.
In both the text is the whole utterance, so the prompt's transcript is tagged because the utterance is. An utterance
with no word boundary between 1 s and half its length stays in the plain layout. Design: ``L3_DESIGN.md``.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

from shared.rng import rng_for

HERE = Path(__file__).parent
BINS = 5
TOKENS = tuple(f"<|bnd_{k}|>" for k in range(BINS))
TAG = re.compile(r" ?<\|bnd_([0-4])\|>")
UNTAGGED_SHARE = 0.15
DENOISE_SHARE = 0.5                              # README L3-2 (d): half explicit-prompt layout (what generation builds), half plain
KEPT_MARKS = set(".,;:!?।…")                     # a boundary's other characters (quotes, dashes, brackets) are not written
FRAME_RATE = 25.0                                # Higgs v2 frames per second (the scaffold measured 25.07 on 121 h)

# Hours of audio per set for the full run (x --scale for the pilot slice). README L3: hi / ta from IndicVoices-R and
# Rasa, en from LibriTTS-R, code-mixed from MUCS and IndicVoices. A set with no labels on disk gives nothing and is
# listed under "short" in summary.json; nothing is moved to another set silently.
QUOTA = {"rasa_hi": 13.0, "indicvoices_r_hi": 5.0, "rasa_ta": 13.0, "indicvoices_r_ta": 5.0,
             "mucs_hi": 8.0, "indicvoices_hi": 4.0, "indicvoices_ta": 4.0, "libritts_r_en": 8.0}
STUDIO = ("rasa:", "indictts:")                   # one voice each: no per-speaker cap, the set's quota is the cap
SPEAKER_SECONDS = 300.0                           # per speaker in every other set (hundreds of voices, none dominant)
QUALITY = {"min_seconds": 2.0, "max_seconds": 20.0, "min_words": 5, "min_snr_db": 20.0, "max_cer": 0.30}


# ----------------------------------------------------------------------------------------------------------- the tags
def tag(k: int) -> str:
    if not 0 <= int(k) < BINS:
        raise ValueError(f"no pause token for bin {k!r}")
    return TOKENS[int(k)]


def tag_text(pieces, tags) -> str:
    """``pieces``: the written words in order (each with its own marks). ``tags``: one entry per boundary (None: no
    tag there). -> ``w0 <|bnd_k|> w1 ...``; ``strip_tags`` of it is ``" ".join(pieces)``."""
    pieces, tags = list(pieces), list(tags)
    if len(tags) != max(len(pieces) - 1, 0):
        raise ValueError(f"{len(pieces)} words need {max(len(pieces) - 1, 0)} boundary entries, got {len(tags)}")
    if any(TAG.search(p) or not p or p != p.strip() or " " in p for p in pieces):
        raise ValueError("a piece is empty, has a space or already carries a tag")
    out = [pieces[0]] if pieces else []
    for piece, k in zip(pieces[1:], tags):
        if k is not None:
            out.append(tag(k))
        out.append(piece)
    return " ".join(out)


def strip_tags(text: str) -> str:
    return TAG.sub("", text)


def tags_in(text: str) -> list[int]:
    return [int(m.group(1)) for m in TAG.finditer(text)]


def clean_marks(chars: str) -> str:
    return "".join(c for c in chars or "" if c in KEPT_MARKS)


def final_mark(text: str) -> str:
    """The sentence mark a transcript ends with ('' when it has none; closing quotes and brackets are skipped)."""
    m = re.search(r"([.!?।…]+)[\"'”’»)\]\s]*$", text or "")
    return m.group(1) if m else ""


# ----------------------------------------------------------------------------------------------- which boundaries
def boundary_tags(rows, policy: str = "fill") -> tuple[list, dict]:
    """(tag per boundary | None, counts by source) for the boundary rows of one utterance, in ``index`` order.

    ``agreed``  the Track P label (both aligners in the same bin, A confident, the detector usable).
    ``filled``  policy "fill" only: no label, but A is confident, B exists and both say the same about "a pause of
                150 ms or more" (README P2-1's binary target); the tag is A's bin, the admitted aligner. The two then
                differ by where a short gap falls (bins 0-2, all under the pause line) or by how long a pause is.
    ``hard``    anything else (B missing, A unsure, the aligners on different sides of 150 ms): no tag.
    Policy "agreed" tags labels only; "a_bin" tags every boundary A is confident about with A's bin."""
    if policy not in ("fill", "agreed", "a_bin"):
        raise ValueError(f"unknown policy {policy!r}")
    tags, counts = [], {"agreed": 0, "filled": 0, "hard": 0}
    for r in sorted(rows, key=lambda r: r["index"]):
        if r.get("label") is not None:
            tags.append(int(r["label"]))
            counts["agreed"] += 1
        elif policy == "a_bin" and r.get("sure") and r.get("bin_a") is not None or (policy == "fill" and r.get("sure") and r.get("detector_ok", True) and r.get("bin_b") is not None and r.get("bin_a") is not None
              and r.get("pause_b") is not None and bool(r["pause_a"]) == bool(r["pause_b"])):
            tags.append(int(r["bin_a"]))
            counts["filled"] += 1
        else:
            tags.append(None)
            counts["hard"] += 1
    return tags, counts


def key_of(uid: str) -> str:
    """A webdataset key (no dot, slash or colon) that is a function of the utterance id."""
    return "u" + hashlib.sha1(uid.encode("utf-8")).hexdigest()[:20]


def qualified(set_name: str, uid: str) -> str:
    return uid if uid.startswith(set_name + "/") else f"{set_name}/{uid}"


def quality(u: dict, q: dict = QUALITY) -> str | None:
    """Why an utterance is not training speech for a voice model (None: it is). Signal and transcript only."""
    flags = u.get("flags") or {}
    if u.get("error"):
        return "error row"
    if not u.get("detector_ok"):
        return "detector not usable"
    if not q["min_seconds"] <= float(u.get("seconds") or 0.0) <= q["max_seconds"]:
        return "length"
    if len(u.get("words") or []) < q["min_words"]:
        return "few words"
    if flags.get("unintelligible") or flags.get("noise_tags") or flags.get("events"):
        return "noise or unintelligible tag"
    if u.get("snr_db") is None or u["snr_db"] < q["min_snr_db"]:
        return "snr"
    if u.get("mms_cer") is None or u["mms_cer"] > q["max_cer"]:
        return "transcript does not match the audio"
    return None


def sample_of(set_name: str, u: dict, rows: list, policy: str = "fill", max_hard_share: float = 0.0,
              untagged_share: float = UNTAGGED_SHARE, denoise_share: float = DENOISE_SHARE) -> tuple[dict | None, str | None]:
    """(training sample, None) or (None, why not) for one utterance row and its boundary rows."""
    why = quality(u)
    if why:
        return None, why
    words = list(u["words"])
    rows = sorted(rows, key=lambda r: r["index"])
    if len(rows) != len(words) - 1 or [r["index"] for r in rows] != list(range(len(words) - 1)):
        return None, "boundary rows do not cover the utterance"
    tags, counts = boundary_tags(rows, policy)
    if counts["hard"] > max_hard_share * len(rows):
        return None, "a boundary cannot be tagged"
    uid = qualified(set_name, u["id"])
    pieces = [w + clean_marks(r.get("mark_chars")) for w, r in zip(words, rows)] + [words[-1] + final_mark(u.get("text"))]
    if any(" " in p or TAG.search(p) for p in pieces):
        return None, "a word has a space or a tag in it"
    plain = " ".join(pieces)
    tagged = rng_for("pgoal_l3", "untagged", uid).random() >= untagged_share
    sample = {"id": uid, "key": key_of(uid), "set": set_name, "corpus": u.get("corpus"), "lang": u["lang"], "language_id": u["lang"], "speaker": u["speaker"],
                  "split": u.get("split"), "seconds": float(u["seconds"]), "tagged": tagged, "text": tag_text(pieces, tags) if tagged else plain,
                  "plain": plain, "bins": tags, "sources": counts, "switch": any(r.get("switch") for r in rows), "layout": "upstream"}
    times = u.get("times_a")
    if denoise_share and times and rng_for("pgoal_l3", "layout", uid).random() < denoise_share:
        want = rng_for("pgoal_l3", "cut", uid).uniform(0.10, 0.30) * sample["seconds"]
        cuts = [(times[i][1] + times[i + 1][0]) / 2 for i in range(len(words) - 1)]
        i = min(range(len(cuts)), key=lambda i: abs(cuts[i] - want))
        if 1.0 <= cuts[i] <= 0.5 * sample["seconds"]:                # the prompt-denoising layout, cut at a word boundary
            sample.update(layout="denoise", prompt_words=i + 1, prompt_cut_s=round(cuts[i], 3))
    return sample, None


# ------------------------------------------------------------------------------------------------------ selection
def select(samples: list, quota_hours: dict, speaker_seconds: float = SPEAKER_SECONDS) -> list:
    """The samples of each set up to its hours, in a seeded order; per-speaker cap outside the studio corpora; in
    ``indicvoices_*`` the utterances with a change of script come first (the code-mixed ones the plan asks for)."""
    chosen = []
    for name in sorted({s["set"] for s in samples}):
        budget, taken, per = quota_hours.get(name, 0.0) * 3600.0, 0.0, {}
        mine = [s for s in samples if s["set"] == name]
        mine.sort(key=lambda s: (not s["switch"] if name.startswith("indicvoices_") and not name.startswith("indicvoices_r") else False,
                                 rng_for("pgoal_l3", "pick", s["id"]).random(), s["id"]))
        for s in mine:
            if taken + s["seconds"] > budget:
                continue
            if not s["speaker"].startswith(STUDIO) and per.get(s["speaker"], 0.0) + s["seconds"] > speaker_seconds:
                continue
            per[s["speaker"]] = per.get(s["speaker"], 0.0) + s["seconds"]
            taken += s["seconds"]
            chosen.append(s)
    return sorted(chosen, key=lambda s: s["key"])


def summarise(chosen: list, dropped: dict, quota_hours: dict, eligible: dict) -> dict:
    sets = {}
    for name in sorted(set(quota_hours) | {s["set"] for s in chosen}):
        mine = [s for s in chosen if s["set"] == name]
        hours = sum(s["seconds"] for s in mine) / 3600.0
        sets[name] = {"utterances": len(mine), "hours": round(hours, 2), "quota_hours": round(quota_hours.get(name, 0.0), 2),
                          "short_hours": round(max(quota_hours.get(name, 0.0) - hours, 0.0), 2), "eligible_hours": round(eligible.get(name, 0.0) / 3600.0, 2),
                          "speakers": len({s["speaker"] for s in mine}), "untagged": sum(not s["tagged"] for s in mine),
                          "dropped": dict(sorted(dropped.get(name, {}).items()))}
    tagged = [s for s in chosen if s["tagged"]]
    bins = [0] * BINS
    for s in tagged:
        for k in s["bins"]:
            if k is not None:
                bins[k] += 1
    return {"sets": sets, "hours": round(sum(s["seconds"] for s in chosen) / 3600.0, 2), "utterances": len(chosen),
                "speakers": len({s["speaker"] for s in chosen}), "untagged_share": round(1 - len(tagged) / max(len(chosen), 1), 4),
                "hours_by_lang": {l: round(sum(s["seconds"] for s in chosen if s["lang"] == l) / 3600.0, 2) for l in sorted({s["lang"] for s in chosen})},
                "tags": {"bins": bins, "agreed": sum(s["sources"]["agreed"] for s in tagged), "filled": sum(s["sources"]["filled"] for s in tagged),
                          "left_untagged": sum(s["sources"]["hard"] for s in tagged)},
                "layouts": {l: sum(s["layout"] == l for s in chosen) for l in ("upstream", "denoise")}}


def read_jsonl(path) -> list:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def collect(labels: Path, manifest: Path | None, reserved: set, splits=("train",), sets=None, **how) -> tuple[list, dict, dict]:
    """(samples with their audio source, {set: {reason: n}}, {set: eligible seconds}) of every labelled shard."""
    samples, dropped, eligible = [], {}, {}
    for folder in sorted(p for p in Path(labels).iterdir() if p.is_dir()):
        name = folder.name
        if sets and name not in sets:
            continue
        why_not = dropped.setdefault(name, {})
        for shard in sorted(folder.glob("shard_*.utterances.jsonl")):
            stem = shard.name.removesuffix(".utterances.jsonl")
            by_utt = {}
            for r in read_jsonl(folder / f"{stem}.boundaries.jsonl"):
                by_utt.setdefault(qualified(name, r["utt"]), []).append(r)
            source = {}
            if manifest is not None and (Path(manifest) / name / f"{stem}.jsonl").exists():
                source = {qualified(name, r["id"]): r["src"] for r in read_jsonl(Path(manifest) / name / f"{stem}.jsonl")}
            for u in read_jsonl(shard):
                uid = qualified(name, u["id"])
                if u.get("speaker") in reserved:
                    why = "reserved speaker"
                elif splits and u.get("split") not in splits:
                    why = "split " + str(u.get("split"))
                elif manifest is not None and uid not in source:
                    why = "no audio source in the manifest"
                else:
                    sample, why = sample_of(name, u, by_utt.get(uid, []), **how)
                if why:
                    why_not[why] = why_not.get(why, 0) + 1
                    continue
                samples.append(dict(sample, src=source.get(uid)))
                eligible[name] = eligible.get(name, 0.0) + sample["seconds"]
    return samples, dropped, eligible


def build(a) -> dict:
    reserved = set(json.loads(Path(a.reserved).read_text(encoding="utf-8"))["all"])
    quota = {k: v * a.scale for k, v in QUOTA.items()}
    for item in a.quota or []:
        name, hours = item.split("=")
        quota[name] = float(hours) * a.scale
    samples, dropped, eligible = collect(a.labels, a.manifest, reserved, splits=tuple(a.splits.split(",")) if a.splits else None,
                                         sets=set(quota), policy=a.policy, max_hard_share=a.max_hard_share,
                                         untagged_share=a.untagged_share, denoise_share=a.denoise_share)
    chosen = select(samples, quota, a.speaker_seconds)
    if any(s["speaker"] in reserved for s in chosen):
        raise SystemExit("a reserved speaker reached the training set")
    a.out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n" for s in chosen)
    (a.out / "samples.jsonl").write_text(text, encoding="utf-8")
    summary = dict(summarise(chosen, dropped, quota, eligible), samples_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(), seed=4,
                   settings={"policy": a.policy, "max_hard_share": a.max_hard_share, "untagged_share": a.untagged_share, "denoise_share": a.denoise_share,
                                 "scale": a.scale, "splits": a.splits, "speaker_seconds": a.speaker_seconds, "quality": QUALITY, "reserved": len(reserved)})
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    return summary


# ------------------------------------------------------------------------------------------------- shards (GPU job)
def label_of(sample: dict, frames: int) -> dict:
    """The label row the upstream processor reads. ``clean_start_token_idx`` (prompt-denoising layout: an explicit
    prompt, ``<|denoise|>`` in the style, no loss on the prompt) only for the samples built that way."""
    label = {"id": sample["key"], "text": sample["text"], "language_id": sample["language_id"], "utt": sample["id"], "tagged": sample["tagged"]}
    if sample.get("layout") == "denoise":
        start = int(round(sample["prompt_cut_s"] * FRAME_RATE))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
        if 0 < start < frames:
            label["clean_start_token_idx"] = start
    return label


def write_shards(out: Path, items, shards: int) -> dict:
    """``items``: (sample, int16 tokens [8, T]) in any order -> the upstream layout under ``out``. A sample's shard is
    a function of its key, so two runs over the same samples write the same shards."""
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    rows = [[] for _ in range(shards)]
    for sample, tokens in items:
        rows[int(sample["key"][1:9], 16) % shards].append((sample, np.asarray(tokens, dtype=np.int16)))
    lines, total = [], 0
    for k, part in enumerate(rows):
        if not part:
            continue
        part.sort(key=lambda x: x[0]["key"])
        tar_path, label_path = out / f"shard_{k:03d}.tar", out / f"labels_{k:03d}.jsonl"
        seconds = 0.0
        with tarfile.open(tar_path, "w") as tar, label_path.open("w", encoding="utf-8") as labels:
            for sample, tokens in part:
                buf = io.BytesIO()
                np.save(buf, tokens)
                info = tarfile.TarInfo(name=f"{sample['key']}.npy")
                info.size = buf.tell()
                buf.seek(0)
                tar.addfile(info, buf)
                labels.write(json.dumps(label_of(sample, tokens.shape[1]), ensure_ascii=False, sort_keys=True) + "\n")
                seconds += tokens.shape[1] / FRAME_RATE
        lines.append(f"{tar_path} {label_path} {len(part)} {seconds:.1f}")
        total += len(part)
    (out / "data.lst").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "data_config.json").write_text(json.dumps({"train": [{"language_id": "multi", "manifest_path": [str(out / "data.lst")]}]}, indent=1) + "\n",
                                          encoding="utf-8")
    return {"shards": len(lines), "samples": total}


def pack(a) -> dict:
    """Decode, encode as a training target and write the shards. Resumable: finished token files are kept."""
    import math
    import time

    import numpy as np
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel

    from eval.experiments.prosody_goal import p_align as P
    samples = read_jsonl(a.samples)
    if a.limit:
        samples = samples[:a.limit]
    cache = a.out / "tokens"
    cache.mkdir(parents=True, exist_ok=True)
    codec = HiggsAudioV2TokenizerModel.from_pretrained(str(Path(a.tts) / "audio_tokenizer"), device_map="cuda").eval()
    extractor = AutoFeatureExtractor.from_pretrained(str(Path(a.tts) / "audio_tokenizer"))
    rate = int(extractor.sampling_rate)
    started, seconds, failed = time.monotonic(), 0.0, []
    todo = [s for s in samples if not (cache / f"{s['key']}.npy").exists()]
    for group in P.source_groups(todo):
        for s, got in zip(group, P.read_audio(group)):
            if isinstance(got, Exception):
                failed.append({"id": s["id"], "error": str(got)})
                continue
            wave, sr = got
            g = math.gcd(rate, sr)
            wave = resample_poly(wave, rate // g, sr // g).astype(np.float32) if sr != rate else wave.astype(np.float32)
            wave = wave / (np.abs(wave).max() + 1e-7) * 0.9                                  # upstream's target normalisation
            with torch.inference_mode():
                inputs = extractor(raw_audio=wave, sampling_rate=rate, return_tensors="pt").to("cuda")
                codes = codec.encode(inputs["input_values"]).audio_codes.squeeze(0)
            if codes.dim() != 2 or codes.size(0) != 8:
                raise ValueError(f"{s['id']}: codes of shape {tuple(codes.shape)}")
            tmp = cache / f"{s['key']}.tmp.npy"
            np.save(tmp, codes.to(torch.int16).cpu().numpy())
            tmp.replace(cache / f"{s['key']}.npy")
            seconds += wave.size / rate
    have = [s for s in samples if (cache / f"{s['key']}.npy").exists()]
    report = write_shards(a.out, ((s, np.load(cache / f"{s['key']}.npy")) for s in have), a.shards)
    report.update(encoded_now_hours=round(seconds / 3600.0, 3), wall_seconds=round(time.monotonic() - started, 1), failed=failed[:20],
                  failed_count=len(failed), hours=round(sum(s["seconds"] for s in have) / 3600.0, 2), tagged=sum(s["tagged"] for s in have))
    if len(failed) > 0.01 * max(len(samples), 1):
        raise SystemExit(f"{len(failed)} of {len(samples)} clips could not be read: {failed[:3]}")
    (a.out / "pack.json").write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--labels", type=Path, required=True)
    b.add_argument("--manifest", type=Path, default=None, help="p_manifest's folder (audio sources); without it no shard can be packed")
    b.add_argument("--reserved", type=Path, default=HERE / "reserved_speakers.json")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--scale", type=float, default=1.0, help="multiplies every quota: 5/60 gives the pilot slice")
    b.add_argument("--quota", action="append", help="set=hours, replaces one entry of QUOTA")
    b.add_argument("--policy", default="fill", choices=("fill", "agreed", "a_bin"))
    b.add_argument("--max-hard-share", type=float, default=0.0, help="share of boundaries of an utterance that may stay untagged")
    b.add_argument("--untagged-share", type=float, default=UNTAGGED_SHARE)
    b.add_argument("--denoise-share", type=float, default=DENOISE_SHARE,
                   help="share of utterances written in upstream's explicit-prompt layout with <|denoise|> (README L3-2 d: half)")
    b.add_argument("--splits", default="train", help="Track P splits to draw from ('' = all)")
    b.add_argument("--speaker-seconds", type=float, default=SPEAKER_SECONDS)
    b.set_defaults(run=build)
    k = sub.add_parser("pack")
    k.add_argument("--samples", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--tts", type=Path, required=True)
    k.add_argument("--shards", type=int, default=24)
    k.add_argument("--limit", type=int, default=0)
    k.set_defaults(run=pack)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
