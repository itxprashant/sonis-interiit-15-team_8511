"""The audio layer: every text in config.AUDIO through the voice and then each ASR. The voice (config.TTS_VOICE): Part 2's
submitted inference (``part2_frozen``, the default: the end-term outputs' voice), each reply in one speaker of its language (Part 2's
dev enrollees when ``P2C`` names Part 2's development folder, else the shipped reference voices); Part 2's final system from that
development folder (``part2``, not shipped); or base OmniVoice with one cloned voice per pair.
Clips are keyed by md5(pair|text)[:16], so two systems that write the same text share a clip, and a rerun only makes
clips / transcripts that are missing (copy wav/, tts.json, asr_*.json into a new OUT_DIR to reuse them)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import part2_voice
from .config import (
    ASRS,
    AUDIO,
    BRIDGE,
    FAKE,
    LANG,
    P2_SYSTEM,
    STRICT,
    TTS_SEED,
    TTS_VOICE,
    VOICE_DIR,
    VOICE_ENROLL,
    VOICE_GUARD,
    WAV,
    env_path,
)
from .data import items
from .store import jdump, jload, log, read_trace
from .systems import is_baseline


def clip_key(pair, text):
    return hashlib.md5(f"{pair}|{text}".encode()).hexdigest()[:16]


def tts_text(system, raw):
    """the text that goes to the voice: Appendix C sends the baseline's completion unchanged, unstripped; every other text stripped"""
    return raw if is_baseline(system) else raw.strip()


def clip_of(system, pair, raw):
    """the clip key of a system's text (the key audio_rows gives it)"""
    return clip_key(pair, tts_text(system, raw))


def texts_of(system):
    """{id: text} for '<frontend>@<level>', 'oracle' (the gold spoken text) or 'raw' (the input)"""
    if system == "oracle": return {it["id"]: it["oracle"] for it in items()}
    if system == "raw": return {it["id"]: it["text"] for it in items()}
    out = {i: r["output"] for i, r in read_trace(system).items()}
    if VOICE_GUARD and not is_baseline(system):            # Appendix C: the baseline's text goes to the voice unchanged
        from frontend.common.sanitize import voice_text
        out = {i: voice_text(t) for i, t in out.items()}
    return out


def audio_rows():
    its, out = items(), []
    for s in AUDIO:
        T = texts_of(s)
        for it in its:
            raw = T.get(it["id"]) or ""
            t = tts_text(s, raw)
            if raw.strip(): out.append({"id": it["id"], "pair": it["pair"], "system": s, "text": t, "key": clip_key(it["pair"], t)})
    return out


def _voice_files(pair):
    """(prompt wav, prompt text file): ``VOICE_DIR``/<lang>.{wav,txt}, else ``REF_DIR``/ref_<lang>.{wav,txt}"""
    lang = LANG[pair]
    if VOICE_DIR: return Path(VOICE_DIR) / f"{lang}.wav", Path(VOICE_DIR) / f"{lang}.txt"
    d = Path(env_path("REF_DIR"))
    return d / f"ref_{lang}.wav", d / f"ref_{lang}.txt"


def _ref_voice(pair):
    wav, txt = _voice_files(pair)
    return wav, txt.read_text(encoding="utf-8").strip()


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _voice_info():
    """{"dir": the voice folder, "sha256": {pair: sha256 of its prompt wav}} (a wav that is not there is left out: FAKE runs)"""
    shas = {p: _sha256(w) for p in LANG for w, _ in [_voice_files(p)] if w.is_file()}
    return {"dir": VOICE_DIR or env_path("REF_DIR"), "sha256": shas}


def _bridge_inputs(rows):
    """{clip key: what the bridge reads}: the spoken text, or (where the frontend wrote its render trace) a ``Reply`` that also
    knows the protected groups and glued endings; the text that goes to the voice is always ``rows``' own."""
    from frontend.bridge.text import from_render, from_text
    traces, out = {}, {}
    for r in rows:
        if r["key"] in out:
            continue
        if r["system"] not in traces:
            traces[r["system"]] = read_trace(r["system"]) if r["system"] not in ("oracle", "raw") else {}
        t = traces[r["system"]].get(r["id"])
        out[r["key"]] = from_render(t, r["text"]) if t and "tagged" in t and "rendered" in t else from_text(r["text"])
    return out


def _clip_seed(key):
    from shared.rng import rng_for
    return rng_for("tts", key, seed=TTS_SEED).getrandbits(31)


def _part2_voices():
    """(system, {lang: [voice]}) of Part 2's final system (TTS_VOICE=part2), read from their folder ``P2C`` and never written:
    the system's entry in train/pilots/systems_pilot.json, and per language the dev enrollees of that language whose converted-donor
    anchor is ready in the system's prompt set (outputs/dev24/psets/<pset>/plan.json + anchors/<key>.wav, key = <enrollee>_<lang>).
    A voice: speaker, enroll + enroll_text (the enrollment), anchor + anchor_text (the donor prompt alone, as their anchor_for)."""
    root = Path(env_path("P2C"))
    system = part2_voice.system_config(root, P2_SYSTEM)
    pset = root / "outputs" / "dev24" / "psets" / system["pset"]
    plan, voices = json.loads((pset / "plan.json").read_text(encoding="utf-8")), {}
    for lang in sorted(set(LANG.values())):
        for key in sorted(plan):
            spk = key[: -len(lang) - 1]
            if key.endswith(f"_{lang}") and spk.startswith(f"{lang}_") and (pset / "anchors" / f"{key}.wav").is_file():
                p = plan[key]
                voices.setdefault(lang, []).append({"speaker": spk, "enroll": p["enroll"], "enroll_text": p["enroll_text"],
                                                        "anchor": str(pset / "anchors" / f"{key}.wav"), "anchor_text": " ".join(t.strip() for t in p["texts"])})
    if sorted(voices) != sorted(set(LANG.values())): raise SystemExit(f"Part 2's prompt set {pset} has no ready voice for {sorted(set(LANG.values()) - set(voices))}")
    return system, voices


def _ref_voices():
    """{lang: [voice]} of the shipped reference voices, one per language: ``REF_DIR`` (default ``eval/runner/ref_voices``, two Google
    FLEURS clips, CC-BY-4.0) ``ref_<lang>.wav`` with ``ref_<lang>.txt``. Only the enrollment is given (Part 2 builds its anchor)."""
    d = Path(os.environ.get("REF_DIR") or Path(__file__).resolve().parent / "ref_voices")
    voices = {}
    for lang in sorted(set(LANG.values())):
        wav, txt = d / f"ref_{lang}.wav", d / f"ref_{lang}.txt"
        if not wav.is_file():
            raise SystemExit(f"no reference voice {wav}: set REF_DIR, or P2C for Part 2's dev enrollees")
        voices[lang] = [{"speaker": f"ref_{lang}", "enroll": str(wav), "enroll_text": txt.read_text(encoding="utf-8").strip() if txt.is_file() else "",
                         "anchor": "", "anchor_text": ""}]
    return voices


def _frozen_voices():
    """(speakers, source) of TTS_VOICE=part2_frozen: Part 2's dev enrollees when ``P2C`` names Part 2's development folder (not
    shipped; the reported heard numbers were made so), else the shipped reference voices (``_ref_voices``)"""
    if os.environ.get("P2C"):
        return _part2_voices()[1], "part2_dev_enrollees"
    log("tts: P2C (Part 2's development folder, not shipped) is not set: the speakers are the shipped reference voices (REF_DIR)")
    return _ref_voices(), "ref_voices"


def _fake_voices():
    return {lang: [{"speaker": f"{lang}_fake_{i}", "enroll": "", "enroll_text": "", "anchor": "", "anchor_text": ""} for i in range(8)] for lang in sorted(set(LANG.values()))}


def part2_speakers(rows, voices):
    """{clip key: voice}: every reply gets one voice of its language, rotated: a pair's reply ids in a seeded order
    (rng_for("part2_speaker", pair, seed=TTS_SEED)), the i-th reply gets voice i mod n, so the voices speak about equally many
    replies. Every system speaks a reply in the same voice; a text two replies share keeps the voice of the first one."""
    from shared.rng import rng_for
    ids, who, out = {}, {}, {}
    for r in rows: ids.setdefault(r["pair"], set()).add(r["id"])
    for pair, s in ids.items():
        order, vs = sorted(s), voices[LANG[pair]]
        rng_for("part2_speaker", pair, seed=TTS_SEED).shuffle(order)
        who.update({(pair, i): vs[j % len(vs)] for j, i in enumerate(order)})
    for r in rows: out.setdefault(r["key"], who[(r["pair"], r["id"])])
    return out


def _tts_part2(rows, info):
    """TTS_VOICE=part2: Part 2's final system speaks every missing clip, in its own Python env (eval/jobs/part2_voice.sh runs
    eval/runner/part2_voice.py: their long_generate, unjoined, the clip seed as the seed). tts.json records each clip's speaker
    and enrollment (what stage sv compares with)."""
    import soundfile as sf
    system, voices = (None, _fake_voices()) if FAKE else _part2_voices()
    spk = part2_speakers(rows, voices)
    voice = {"dir": f"part2:{P2_SYSTEM}", "sha256": {} if FAKE else {v["speaker"]: _sha256(v["enroll"]) for vs in voices.values() for v in vs}}
    if info["clips"] and info.get("voice") and info["voice"]["sha256"] != voice["sha256"]:
        raise SystemExit(f"{WAV.parent} holds clips made with another voice ({info['voice']['dir']}); use another OUT_DIR for {voice['dir']}")
    info["bridge"], info["voice"] = False, voice
    info["audio"] = sorted(set(info.get("audio", [])) | set(AUDIO))
    todo = {r["key"]: (r["pair"], r["text"]) for r in rows if r["key"] not in info["clips"]}
    log(f"tts: {len(todo)} clips to make ({len(spk)} unique), Part 2's {P2_SYSTEM}, {sum(map(len, voices.values()))} voices, bridge off")
    if FAKE:
        for k, (p, _) in todo.items():
            sf.write(WAV / f"{k}.wav", np.zeros(1600, dtype=np.float32), 16000)
            info["clips"][k] = {"pair": p, "dur": 0.1, "speaker": spk[k]["speaker"], "enroll": spk[k]["enroll"]}
        jdump(dict(info, settings="FAKE"), "tts.json"); return
    jobs = [dict(key=k, text=t, lang=LANG[p], seed=_clip_seed(k), **{f: spk[k][f] for f in ("enroll", "enroll_text", "anchor", "anchor_text")})
            for k, (p, t) in sorted(todo.items())]
    jpath, rpath = WAV.parent / "part2_jobs.json", WAV.parent / "part2_voice.json"
    jpath.write_text(json.dumps({"system": system, "jobs": jobs}, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    rc, res = part2_voice.run(jpath, WAV, rpath) if jobs else (0, json.loads(rpath.read_text(encoding="utf-8")) if rpath.is_file() else {"clips": {}, "failed": {}})
    if rc: log(f"tts: Part 2's voice exited with {rc}")
    for k, (p, _) in todo.items():
        c = res["clips"].get(k)
        if c and (WAV / f"{k}.wav").is_file():
            info["clips"][k] = dict(pair=p, speaker=spk[k]["speaker"], enroll=spk[k]["enroll"], **c); info["failed"].pop(k, None)
        else:
            info["failed"][k] = res["failed"].get(k, "no clip from Part 2's voice")
    audio_s = sum(c["dur"] for c in info["clips"].values())
    info.update(sr=res.get("sr"), synth_seconds=sum(c.get("generation_seconds", 0) for c in info["clips"].values()),
                settings={"voice": "part2", "system": P2_SYSTEM, "config": system, "seed": TTS_SEED, "batch": 1, "bridge": False, "load_seconds": res.get("load_seconds")})
    info["rtf"] = info["synth_seconds"] / max(audio_s, 1e-9)
    jdump(info, "tts.json"); log(f"tts: {len(info['clips'])} clips, {len(info['failed'])} failed, RTF {info['rtf']:.3f}, Part 2's {P2_SYSTEM}")
    if STRICT and info["failed"]: sys.exit("STRICT: TTS failures")


def _tts_part2_frozen(rows, info):
    """TTS_VOICE=part2_frozen: Part 2's submitted inference, the voice of the end-term outputs (``part2/scripts/run_inference.sh
    --batch items.csv --system final`` in Part 2's own environments, ``eval/runner/part2_frozen.py``), speaks every missing clip in
    one batch. Speakers (``_frozen_voices``): with ``P2C`` set, the rotation of Part 2's dev enrollees that TTS_VOICE=part2 uses
    (``part2_speakers`` over ``_part2_voices``), so the two voices pair by reply; without it, the shipped reference voices (one per
    language). Only the enrollment wav is given (Part 2 transcribes it, picks the donors and builds its anchor itself). A reply's batch key is the same for every system (``part3|bench<TTS_SEED>|<pair>|<id>``), so its
    clips share Part 2's seed (``seed_for(key)``). The batch, the enrollment copies and Part 2's log stay in ``part2_frozen/``."""
    import shutil

    import soundfile as sf

    from . import part2_frozen as P2
    voices, source = (_fake_voices(), "fake") if FAKE else _frozen_voices()
    spk = part2_speakers(rows, voices)
    voice = {"dir": f"part2_frozen:{P2.SYSTEM}", "sha256": {} if FAKE else {v["speaker"]: _sha256(v["enroll"]) for vs in voices.values() for v in vs}}
    if info["clips"] and info.get("voice") and info["voice"]["sha256"] != voice["sha256"]:
        raise SystemExit(f"{WAV.parent} holds clips made with another voice ({info['voice']['dir']}); use another OUT_DIR for {voice['dir']}")
    info["bridge"], info["voice"] = False, voice
    info["audio"] = sorted(set(info.get("audio", [])) | set(AUDIO))
    first = {}
    for r in rows:
        first.setdefault(r["key"], r)
    todo = {k: r for k, r in first.items() if k not in info["clips"]}
    log(f"tts: {len(todo)} clips to make ({len(first)} unique), Part 2's submitted inference (--system {P2.SYSTEM}), "
        f"{sum(map(len, voices.values()))} voices, bridge off")
    if FAKE:
        for k, r in todo.items():
            sf.write(WAV / f"{k}.wav", np.zeros(1600, dtype=np.float32), 16000)
            info["clips"][k] = {"pair": r["pair"], "dur": 0.1, "speaker": spk[k]["speaker"], "enroll": spk[k]["enroll"]}
        jdump(dict(info, settings="FAKE"), "tts.json"); return
    if not todo:
        jdump(info, "tts.json"); return
    d = WAV.parent / "part2_frozen"
    (d / "enroll").mkdir(parents=True, exist_ok=True)
    batch = []
    for k, r in sorted(todo.items()):
        v, lang = spk[k], LANG[r["pair"]]
        enroll = d / "enroll" / f"{v['speaker']}.wav"
        if not enroll.is_file():
            shutil.copyfile(v["enroll"], enroll)
        batch.append(dict(enrollment=f"enroll/{enroll.name}", enroll_lang=lang, text=r["text"], lang=lang,
                          key=f"part3|bench{TTS_SEED}|{r['pair']}|{r['id']}", out=f"{k}.wav"))
    (d / "items.csv").write_text(P2.batch_text(batch), encoding="utf-8")
    rc, seconds = P2.run(d / "items.csv", WAV, log=d / "run.log")
    if rc: log(f"tts: Part 2's inference exited with {rc} (log: {d / 'run.log'})")
    for k, r in todo.items():
        p = WAV / f"{k}.wav"
        if p.is_file():
            info["clips"][k] = dict(pair=r["pair"], speaker=spk[k]["speaker"], enroll=spk[k]["enroll"], dur=round(sf.info(p).duration, 3))
            info["failed"].pop(k, None)
        else:
            info["failed"][k] = f"no clip from Part 2's inference (rc {rc})"
    audio_s = sum(c["dur"] for c in info["clips"].values())
    info["synth_seconds"] = round(info.get("synth_seconds", 0) + seconds, 1)      # Part 2's wall time, model loads included
    info.update(sr=24000, settings={"voice": "part2_frozen", "part2": P2.describe(), "speakers": source, "seed": TTS_SEED, "batch": len(batch), "bridge": False})
    info["rtf"] = info["synth_seconds"] / max(audio_s, 1e-9)
    jdump(info, "tts.json"); log(f"tts: {len(info['clips'])} clips, {len(info['failed'])} failed, RTF {info['rtf']:.3f} (loads included), Part 2's submitted inference")
    if STRICT and info["failed"]: sys.exit("STRICT: TTS failures")


def _voice_kind(info) -> str:
    d = (info.get("voice") or {}).get("dir", "")
    return d.split(":", 1)[0] if d.startswith(("part2:", "part2_frozen:")) else "omnivoice"


def stage_tts():
    """Every text in AUDIO through the voice. TTS_VOICE=part2_frozen (default): Part 2's submitted inference (``_tts_part2_frozen``).
    TTS_VOICE=part2: Part 2's final system from its development folder (``_tts_part2``; not shipped). TTS_VOICE=omnivoice: OmniVoice. ``BRIDGE`` (env RIME_BRIDGE, default on): each clip through ``frontend.bridge.speak``
    with the pair's reference voice; off: one plain ``model.generate`` per clip (``speak(enabled=False)``, the call ``generate``
    makes for the baseline). Both one clip at a time, torch seeded per text (``_clip_seed``, ``TTS_SEED``). tts.json records the
    settings; a run keeps one bridge setting, voice and seed, so compare them in separate OUT_DIRs."""
    import soundfile as sf
    WAV.mkdir(parents=True, exist_ok=True)
    rows, info = audio_rows(), jload("tts.json", {"clips": {}, "failed": {}})
    if info["clips"] and info.get("voice") and _voice_kind(info) != (TTS_VOICE if TTS_VOICE in ("part2", "part2_frozen") else "omnivoice"):
        raise SystemExit(f"{WAV.parent} holds clips of another voice ({info['voice']['dir']}); use another OUT_DIR for TTS_VOICE={TTS_VOICE}")
    if TTS_VOICE == "part2": return _tts_part2(rows, info)
    if TTS_VOICE == "part2_frozen": return _tts_part2_frozen(rows, info)
    if info["clips"] and bool(info.get("bridge", False)) != BRIDGE:
        raise SystemExit(f"{WAV.parent} holds clips made with the bridge {'on' if info.get('bridge') else 'off'}; use another OUT_DIR for RIME_BRIDGE={int(BRIDGE)}")
    voice = _voice_info()
    if info["clips"] and info.get("voice") and info["voice"]["sha256"] != voice["sha256"]:
        raise SystemExit(f"{WAV.parent} holds clips made with another voice ({info['voice']['dir']}); use another OUT_DIR for {voice['dir']}")
    old_seed = info.get("settings", {}).get("seed") if isinstance(info.get("settings"), dict) else None
    if info["clips"] and old_seed is not None and old_seed != TTS_SEED:
        raise SystemExit(f"{WAV.parent} holds clips made with TTS_SEED={old_seed}; use another OUT_DIR for TTS_SEED={TTS_SEED}")
    info["bridge"], info["voice"] = BRIDGE, voice
    info["audio"] = sorted(set(info.get("audio", [])) | set(AUDIO))     # what was spoken: the score stage of a judge copy reads it
    todo = {r["key"]: (r["pair"], r["text"]) for r in rows if r["key"] not in info["clips"]}
    log(f"tts: {len(todo)} clips to make ({len({r['key'] for r in rows})} unique), bridge {'on' if BRIDGE else 'off'}")
    if FAKE:
        plans = _bridge_inputs([r for r in rows if r["key"] in todo]) if BRIDGE else {}
        for k, (p, _) in todo.items():
            sf.write(WAV / f"{k}.wav", np.zeros(1600, dtype=np.float32), 16000); info["clips"][k] = {"pair": p, "dur": 0.1}
            if BRIDGE:                                            # no model: the plan the bridge would deliver
                from frontend.bridge import dry_run
                d = dry_run(plans[k], LANG[p])
                info["clips"][k].update(arrangement=d["arrangement"], phrases=d["phrases"], cuts=len(d["cuts"]))
        jdump(dict(info, settings="FAKE"), "tts.json"); return
    import torch
    from omnivoice import OmniVoice
    model = OmniVoice.from_pretrained(env_path("OMNIVOICE"), device_map="cuda:0", dtype=torch.float16)
    sr_out, synth_s = int(model.sampling_rate), 0.0
    from frontend import bridge
    from frontend.bridge.prompt import voice_for
    inputs = _bridge_inputs([r for r in rows if r["key"] in todo]) if BRIDGE else {k: t for k, (_, t) in todo.items()}
    for pair in ("hi-en", "ta-en"):
        ref, ref_text = _ref_voice(pair)
        y, sr = sf.read(ref, dtype="float32", always_2d=True)
        w = torch.from_numpy(np.ascontiguousarray(y.mean(axis=1)))[None, :]
        keys = sorted([k for k, (p, _) in todo.items() if p == pair], key=lambda k: len(todo[k][1]))
        prepared = voice_for(model, (w, sr), ref_text, LANG[pair]) if BRIDGE else None   # prepared once: speed, tightened prompt, pauses
        for i, k in enumerate(keys):                              # one clip at a time, seeded per text: off = generate's plain call
            try:
                a, b = bridge.speak(model, inputs[k], (w, sr), ref_text, LANG[pair], enabled=BRIDGE, seed=_clip_seed(k), voice=prepared)
                a = np.asarray(a, dtype=np.float32).reshape(-1)
                if a.size == 0 or not np.isfinite(a).all(): info["failed"][k] = "empty or non-finite audio"; continue
                synth_s += b["generation_seconds"]
                sf.write(WAV / f"{k}.wav", a, sr_out)
                info["clips"][k] = {"pair": pair, "dur": a.size / sr_out, "arrangement": b["arrangement"], "phrases": b.get("phrases"), "calls": len(b["calls"]),
                                        "first_audio_seconds": b["first_audio_seconds"], "generation_seconds": b["generation_seconds"]}
                info["failed"].pop(k, None)
            except Exception as e:                                # one bad text must not lose the run  # noqa: BLE001 - the failure is recorded and the run goes on
                info["failed"][k] = f"{type(e).__name__}: {e}"
            if i % 25 == 0: log(f"  tts {pair}: {i + 1}/{len(keys)}"); jdump(info, "tts.json")
        if BRIDGE: info.setdefault("calibration_seconds", {})[pair] = round(prepared.calibration_seconds, 3)
    audio_s = sum(c["dur"] for c in info["clips"].values())
    info.update(sr=sr_out, synth_seconds=info.get("synth_seconds", 0) + synth_s,
                settings={"model": env_path("OMNIVOICE"), "dtype": "float16", "voice": voice["dir"], "seed": TTS_SEED, "batch": 1, "bridge": BRIDGE})
    info["rtf"] = info["synth_seconds"] / max(audio_s, 1e-9)
    jdump(info, "tts.json"); log(f"tts: {len(info['clips'])} clips, {len(info['failed'])} failed, RTF {info['rtf']:.3f}, bridge {'on' if BRIDGE else 'off'}")
    if STRICT and info["failed"]: sys.exit("STRICT: TTS failures")


def _read16k(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(axis=1)
    if sr != 16000:
        import torch
        import torchaudio
        y = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y)), sr, 16000).numpy()
    return y


def stage_asr(name):
    if name not in ASRS: raise SystemExit(f"unknown ASR {name!r}; known: {sorted(ASRS)}")
    rows, tts = audio_rows(), jload("tts.json")
    clips = sorted({(r["key"], r["pair"]) for r in rows if r["key"] in tts["clips"]})
    res = jload(f"asr_{name}.json", {"text": {}, "failed": {}})
    todo = [(k, p) for k, p in clips if k not in res["text"]]
    log(f"asr {name}: {len(todo)} clips"); t0 = time.time()
    if FAKE:
        text_of = {r["key"]: r["text"] for r in rows}
        for k, _ in todo: res["text"][k] = {m: text_of[k] for m in ASRS[name]}
    elif name == "whisper":
        from faster_whisper import WhisperModel
        m = WhisperModel(env_path("WHISPER"), device="cuda", compute_type="float16")
        for j, (k, p) in enumerate(todo):
            try:
                segs, _ = m.transcribe(_read16k(WAV / f"{k}.wav"), language=LANG[p], task="transcribe", beam_size=5)
                res["text"][k] = {"text": " ".join(s.text.strip() for s in segs).strip()}; res["failed"].pop(k, None)
            except Exception as e: res["failed"][k] = f"{type(e).__name__}: {e}"  # noqa: BLE001 - the failure is recorded and the run goes on
            if j % 500 == 0: log(f"  whisper {j}/{len(todo)}"); jdump(res, f"asr_{name}.json")
    elif name == "whisper_v3":                                    # the PS's CER tool: whisper-large-v3, language forced, greedy
        from eval.scoring.ps_tools import WhisperV3, load16
        m = WhisperV3(env_path("WHISPER_V3"))
        for j, (k, p) in enumerate(todo):
            try: res["text"][k] = {"text": m(load16(WAV / f"{k}.wav"), LANG[p])}; res["failed"].pop(k, None)
            except Exception as e: res["failed"][k] = f"{type(e).__name__}: {e}"  # noqa: BLE001 - the failure is recorded and the run goes on
            if j % 200 == 0: log(f"  whisper_v3 {j}/{len(todo)}"); jdump(res, f"asr_{name}.json")
    else:                                                         # Bodhan indic-transcribe core / flex
        d = env_path({"core": "INDIC_CORE", "flex": "INDIC_FLEX"}[name]); sys.path.insert(0, d)
        from indic_transcribe import IndicTranscribe
        from long_form import (
            transcribe_long,  # ships with the model: cuts long audio at pauses
        )
        asr = IndicTranscribe.from_pretrained(d, device="cuda")
        for j, (k, p) in enumerate(todo):
            try:
                wav = _read16k(WAV / f"{k}.wav")
                one = (lambda m, wav=wav, p=p: transcribe_long(asr, wav, lang=LANG[p], mode=m)) if len(wav) > 40 * 16000 else \
                      (lambda m, wav=wav, p=p: asr.transcribe(wav, lang=LANG[p], mode=m))      # the plain wrapper refuses > 45 s
                res["text"][k] = {m: one(m).strip() for m in ASRS[name]}; res["failed"].pop(k, None)
            except Exception as e: res["failed"][k] = f"{type(e).__name__}: {e}"  # noqa: BLE001 - the failure is recorded and the run goes on
            if j % 100 == 0: log(f"  {name} {j}/{len(todo)}"); jdump(res, f"asr_{name}.json")
    res["seconds"] = res.get("seconds", 0) + time.time() - t0
    jdump(res, f"asr_{name}.json"); log(f"asr {name}: {len(res['text'])} transcripts, {len(res['failed'])} failed")
    if STRICT and res["failed"]: sys.exit("STRICT: ASR failures")


FAKE_SV = 0.5                                                     # FAKE: every clip scores this, no model


def _enroll_file(pair, clip=None):
    """the speaker recording a clip is compared with: its enrollee's enrollment (Part 2's voice, tts.json), else VOICE_ENROLL/<lang>.wav,
    else the pair's prompt wav"""
    if clip and clip.get("enroll"): return Path(clip["enroll"])
    return Path(VOICE_ENROLL) / f"{LANG[pair]}.wav" if VOICE_ENROLL else _voice_files(pair)[0]


def stage_sv():
    """Speaker similarity (PS: microsoft/wavlm-base-plus-sv): cosine of each clip with its speaker's enrollment wav (``_enroll_file``)
    -> sv.json {"sim": {clip key: cosine}, "enroll": {path: {path, sha256}}, "failed", "seconds"}. Resumable."""
    rows, tts = audio_rows(), jload("tts.json")
    clips = sorted({(r["key"], r["pair"]) for r in rows if r["key"] in tts["clips"]})
    res = jload("sv.json", {"sim": {}, "enroll": {}, "failed": {}})
    enroll = {k: _enroll_file(p, tts["clips"][k]) for k, p in clips}
    res["enroll"] = {str(f): {"path": str(f), "sha256": _sha256(f) if f.is_file() else None} for f in sorted(set(enroll.values()))}
    todo = [(k, p) for k, p in clips if k not in res["sim"]]
    log(f"sv: {len(todo)} clips"); t0 = time.time()
    if FAKE:
        for k, _ in todo: res["sim"][k] = FAKE_SV
    else:
        from eval.scoring.ps_tools import WavLMSV
        m = WavLMSV(env_path("WAVLM_SV"))
        for j, (k, _p) in enumerate(todo):
            try: res["sim"][k] = m.sim(WAV / f"{k}.wav", enroll[k]); res["failed"].pop(k, None)
            except Exception as e: res["failed"][k] = f"{type(e).__name__}: {e}"  # noqa: BLE001 - the failure is recorded and the run goes on
            if j % 200 == 0: log(f"  sv {j}/{len(todo)}"); jdump(res, "sv.json")
    res["seconds"] = res.get("seconds", 0) + time.time() - t0
    jdump(res, "sv.json"); log(f"sv: {len(res['sim'])} clips scored, {len(res['failed'])} failed")
    if STRICT and res["failed"]: sys.exit("STRICT: speaker similarity failures")
