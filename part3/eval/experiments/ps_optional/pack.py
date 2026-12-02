"""Blind find-the-edit listening packs for §4.1 (CPU, from pulled W1 runs). Nothing here is scored by a machine.

    python -m eval.experiments.ps_optional.pack edit --runs w1_member_k w1_bn w1_gu --pull

Per language, 40 different replies, each heard once, order shuffled:
  24 edited       the `rate` edit (``--arm``) of a broken unit (only the name's region was regenerated and spliced in)
   8 untouched    a `regen` clip: the whole reply generated once with the gold name, never edited
   8 cut-paste    positive controls: the source with the name's waveform replaced by the regenerated reply's name
                  (aligned spans, 5 ms crossfades, no infill): an edit a listener should be able to find
All clips are raw decodes (no post-processing), equal loudness, 30 ms fades; the transcript shown is the gold reply.
Listeners answer per clip: was a word changed in this recording (yes / no / not sure), and if yes, click the word.
Report: hit rate on edited vs false-alarm rate on untouched (d'), localisation (clicked the name) on edited clips,
and the same on cut-paste clips (they must be found, or the listener is not attending).
Writes ``outputs/ps_optional/packs/edit_<lang>/`` and the private key ``outputs/ps_optional/packs/key_edit_<lang>.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.experiments.ps_optional.score import RUNS, w1_units

PACKS = RUNS.parent / "packs"
REMOTE = "cluster:/path/to/workdir/member_a/member_c_part3_optional/runs"
TARGET_DB = -24.0

PAGE = """<!doctype html><meta charset="utf-8"><title>Find the edit __NAME__</title>
<style>body{font-family:sans-serif;max-width:920px;margin:2em auto}div.item{border:1px solid #ccc;padding:1em;margin:1em 0}
span.w{display:inline-block;padding:.15em .35em;margin:.1em;border:1px solid #bbb;border-radius:4px;cursor:pointer}
span.w.on{background:#ffd54f;border-color:#a67c00}label{margin-right:1.2em}</style>
<h2>Find the edit __NAME__</h2>
<p>Each recording is a short customer-service message. In some recordings <b>one word was changed after recording</b>
(cut out and replaced); others are untouched. Listen at normal speed, as often as you need. Answer: <b>was a word changed in
this recording?</b> If yes, click the word you think was changed (click again to undo). Work alone; do not share notes.</p>
<p>Your name: <input id="who"> &nbsp; Languages you speak natively: <input id="native"> &nbsp; Headphones? <input id="phones"></p>
__ITEMS__
<button onclick="save()">Download answers</button>
<script>
const plays={};
document.querySelectorAll('audio').forEach(a=>{a.playbackRate=1;a.addEventListener('ratechange',()=>{a.playbackRate=1});
 a.addEventListener('play',()=>{plays[a.dataset.k]=(plays[a.dataset.k]||0)+1})});
document.querySelectorAll('span.w').forEach(s=>s.addEventListener('click',()=>{
 const d=s.closest('div.item');d.querySelectorAll('span.w').forEach(o=>{if(o!==s)o.classList.remove('on')});s.classList.toggle('on')}));
function save(){const out={test:'__NAME__',who:document.getElementById('who').value,native:document.getElementById('native').value,
 phones:document.getElementById('phones').value,exported_at:new Date().toISOString(),answers:[]};
 document.querySelectorAll('div.item').forEach(d=>{const c=d.dataset.code;const ch=d.querySelector('input[type=radio]:checked');
  const w=d.querySelector('span.w.on');out.answers.push({code:c,changed:ch?ch.value:null,word:w?Number(w.dataset.i):null,plays:plays[c]||0})});
 const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});const u=URL.createObjectURL(b);
 const l=document.createElement('a');l.href=u;l.download='answers___NAME__.json';l.click()}
</script>"""

ITEM = """<div class="item" data-code="__CODE__"><div>__N__.</div>
<audio controls preload="none" data-k="__CODE__" src="__CODE__.wav"></audio>
<div class="words">__WORDS__</div>
<label><input type="radio" name="c__CODE__" value="yes"> a word was changed</label>
<label><input type="radio" name="c__CODE__" value="no"> untouched</label>
<label><input type="radio" name="c__CODE__" value="unsure"> not sure</label></div>"""


def read_audio(path):
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


def level(y, sr):
    y = np.asarray(y, dtype=np.float64)
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    y = y * (10 ** (TARGET_DB / 20) / rms)
    n = int(0.03 * sr)
    ramp = np.linspace(0, 1, n)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return np.clip(y, -1, 1).astype(np.float32)


def cut_paste(src, regen, s_span, r_span, sr, xf_s=0.005):
    """The source with [s0, s1) replaced by the regenerated reply's [r0, r1) (seconds), 5 ms crossfades."""
    xf = int(xf_s * sr)
    s0, s1 = int(s_span[0] * sr), int(s_span[1] * sr)
    r0, r1 = int(r_span[0] * sr), int(r_span[1] * sr)
    mid = regen[r0:r1].copy()
    ramp = np.linspace(0, 1, xf)
    a = src[:s0].copy()
    b = src[s1:].copy()
    if xf and a.size >= xf and mid.size >= 2 * xf and b.size >= xf:
        mid[:xf] = mid[:xf] * ramp + a[-xf:] * (1 - ramp)
        a = a[:-xf]
        mid[-xf:] = mid[-xf:] * (1 - ramp) + b[:xf] * ramp
        b = b[xf:]
    return np.concatenate([a, mid, b]).astype(np.float32)


def cmd_edit(a):
    import soundfile as sf
    items, units, _edits, _tts = w1_units(a.runs, a.items)
    by_run_id = {}
    for run in a.runs:
        for line in (RUNS / run / "out" / "requests.jsonl").read_text(encoding="utf-8").splitlines():
            by_run_id[json.loads(line)["id"]] = run
    align = {}
    for run in a.runs:
        for line in (RUNS / run / "out" / "align.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            align[r["id"]] = r
    for lang, pair in (("hi", "hi-en"), ("ta", "ta-en")):
        rng = random.Random(f"4|pack|edit|{lang}")
        cands = []
        for (item, voice), m in sorted(units.items()):
            it = items[item]
            if it["pair"] != pair or not {"src", "regen", a.arm} <= set(m):
                continue
            ref, g_src = m["regen"].get("gop_gold"), m["src"].get("gop_gold")
            broken = ref is not None and g_src is not None and g_src < ref - 0.25
            cands.append({"item": item, "voice": voice, "broken": broken, "m": m})
        rng.shuffle(cands)
        used, chosen = set(), []
        for kind, n, need_broken in (("edited", 24, True), ("untouched", 8, False), ("cut-paste", 8, False)):
            got = 0
            for c in cands:
                if got >= n or c["item"] in used or (need_broken and not c["broken"]):
                    continue
                if kind == "cut-paste" and (not c["m"]["regen"].get("name_mms") or not align.get(c["m"]["src"]["id"], {}).get("seconds")):
                    continue
                used.add(c["item"])
                chosen.append(dict(c, kind=kind))
                got += 1
        need = set()
        for c in chosen:
            m = c["m"]
            need |= {m["src"]["id"], m["regen"]["id"], m[a.arm]["id"]}
        if a.pull:
            for rid in sorted(need):
                run = by_run_id[rid]
                dest = RUNS / run / "out" / "raw"
                dest.mkdir(parents=True, exist_ok=True)
                if not (dest / f"{rid}.flac").exists():
                    subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{REMOTE}/{run}/out/raw/{rid}.flac", str(dest) + "/"],
                                   check=True)
        folder = PACKS / f"{a.tag}_{lang}"
        folder.mkdir(parents=True, exist_ok=True)
        rng.shuffle(chosen)
        key, blocks = [], []
        for k, c in enumerate(chosen, 1):
            m, it = c["m"], items[c["item"]]
            raw = lambda rid: read_audio(RUNS / by_run_id[rid] / "out" / "raw" / f"{rid}.flac")
            if c["kind"] == "edited":
                y, sr = raw(m[a.arm]["id"])
            elif c["kind"] == "untouched":
                y, sr = raw(m["regen"]["id"])
            else:
                ys, sr = raw(m["src"]["id"])
                yr, _ = raw(m["regen"]["id"])
                a0, b0 = m["regen"]["name_mms"]
                y = cut_paste(ys, yr, align[m["src"]["id"]]["seconds"], [a0 * 0.02, (b0 + 1) * 0.02], sr)
            code = hashlib.sha1(f"{lang}|{c['item']}|{c['voice']}|{c['kind']}".encode()).hexdigest()[:8]
            sf.write(str(folder / f"{code}.wav"), level(y, sr), sr)
            words = it["text_gold"].split()
            spans = " ".join(f'<span class="w" data-i="{i}">{html.escape(w)}</span>' for i, w in enumerate(words))
            blocks.append(ITEM.replace("__CODE__", code).replace("__N__", str(k)).replace("__WORDS__", spans))
            key.append({"code": code, "kind": c["kind"], "item": c["item"], "voice": c["voice"], "name_word": it["word"], "kind_error": it["kind"],
                            "gold": it["gold"], "wrong": it["wrong"], "template": it["template"]})
        (folder / "index.html").write_text(PAGE.replace("__NAME__", f"{a.tag}_{lang}").replace("__ITEMS__", "\n".join(blocks)), encoding="utf-8")
        (PACKS / f"key_{a.tag}_{lang}.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"pack": f"{a.tag}_{lang}", "clips": len(key), "kinds": {k: sum(x["kind"] == k for x in key) for k in ("edited", "untouched", "cut-paste")}}))


def cmd_real(a):
    """W2 packs: per language, 40 different sentences: 24 `noref` edits (spliced into the original recording), 8 untouched
    originals, 8 codec-only originals (encoded and decoded, nothing edited), and 8 cut-and-paste controls (the new word's
    region cut from the `tts` re-recording and pasted into the original). The transcript shown is the new sentence for
    edits and cut-paste clips, the original sentence for untouched and codec clips."""
    import soundfile as sf
    out = RUNS / a.run / "out"
    items = {json.loads(l)["item"]: json.loads(l) for l in (out / "items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    meas = {}
    for line in (out / "measure.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        meas[r["id"]] = r
    align = {json.loads(l)["id"]: json.loads(l) for l in (out / "align.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    tts_span = {}
    if a.spans_run:
        for line in (RUNS / a.spans_run / "out" / "spans.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            tts_span[r["id"]] = r["span"]
    for lang in ("hi", "ta"):
        rng = random.Random(f"4|pack|real|{lang}")
        ids = sorted(i for i, it in items.items() if it["lang"] == lang and align.get(i, {}).get("aligned")
                     and f"{i}_{a.arm}" in meas and tts_span.get(f"{i}_tts"))
        rng.shuffle(ids)
        n_c = min(8, len(ids) // 6)                       # 24 edited + 3 x 8 controls, or proportionally fewer
        n_e = min(24, len(ids) - 3 * n_c)
        plan = [("edited", ids[:n_e]), ("untouched", ids[n_e:n_e + n_c]), ("codec", ids[n_e + n_c:n_e + 2 * n_c]),
                ("cut-paste", ids[n_e + 2 * n_c:n_e + 3 * n_c])]
        need = [f"{i}_{arm}" for kind, part in plan for i in part for arm in ({"edited": [a.arm], "codec": ["codec"],
                                                                                "cut-paste": ["tts"], "untouched": []}[kind])]
        if a.pull:
            for name in [f"raw/{n}.wav" for n in need] + [f"orig/{i}.wav" for _, part in plan for i in part]:
                dest = RUNS / a.run / "out" / Path(name).parent
                dest.mkdir(parents=True, exist_ok=True)
                if not (RUNS / a.run / "out" / name).exists():
                    subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{REMOTE}/{a.run}/out/{name}", str(dest) + "/"], check=True)
        folder = PACKS / f"{a.tag}_{lang}"
        folder.mkdir(parents=True, exist_ok=True)
        clips = [(kind, i) for kind, part in plan for i in part]
        rng.shuffle(clips)
        key, blocks = [], []
        for k, (kind, i) in enumerate(clips, 1):
            it = items[i]
            if kind == "edited":
                y, sr = read_audio(out / "raw" / f"{i}_{a.arm}.wav")
            elif kind == "codec":
                y, sr = read_audio(out / "raw" / f"{i}_codec.wav")
            elif kind == "untouched":
                y, sr = read_audio(out / "orig" / f"{i}.wav")
            else:
                yo, sr = read_audio(out / "orig" / f"{i}.wav")
                yt, _ = read_audio(out / "raw" / f"{i}_tts.wav")
                a0 = tts_span[f"{i}_tts"]                  # the tts clip's new word (MMS span, ``realedit_job spans``)
                y = cut_paste(yo, yt, align[i]["seconds"], [a0[0] * 0.02, (a0[1] + 1) * 0.02], sr)
            code = hashlib.sha1(f"real|{lang}|{i}|{kind}".encode()).hexdigest()[:8]
            sf.write(str(folder / f"{code}.wav"), level(y, sr), sr)
            text = it["text_new"] if kind in ("edited", "cut-paste") else it["text_old"]
            spans_html = " ".join(f'<span class="w" data-i="{j}">{html.escape(w)}</span>' for j, w in enumerate(text.split()))
            blocks.append(ITEM.replace("__CODE__", code).replace("__N__", str(k)).replace("__WORDS__", spans_html))
            key.append({"code": code, "kind": kind, "item": i, "word": it["word"], "old": it["old"], "new": it["new"]})
        (folder / "index.html").write_text(PAGE.replace("__NAME__", f"{a.tag}_{lang}").replace("__ITEMS__", "\n".join(blocks)), encoding="utf-8")
        (PACKS / f"key_{a.tag}_{lang}.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"pack": f"{a.tag}_{lang}", "clips": len(key), "kinds": {kk: sum(x["kind"] == kk for x in key) for kk in ("edited", "untouched", "codec", "cut-paste")}}))


def cmd_edit2(a):
    """L1b pack (README): own-reply edits with an audible control. Units of several W1 sets (``--set items_file:run,run``),
    names in ``--exclude`` packs left out, each name once: 24 `edited` (``--arm`` of a broken unit), 8 `untouched`
    (`regen`), 8 `cut-paste-other` (the name cut from another voice's `regen` of the same reply), 8 `cut-paste-same`
    (from the same voice's `regen`)."""
    import soundfile as sf
    lang, pair = a.lang, f"{a.lang}-en"
    items, units, by_run_id, align = {}, {}, {}, {}
    for spec in a.set:
        items_file, runs = spec.split(":")
        runs = runs.split(",")
        it_, un_, _, _ = w1_units(runs, items_file)
        items.update(it_)
        units.update(un_)
        for run in runs:
            for line in (RUNS / run / "out" / "requests.jsonl").read_text(encoding="utf-8").splitlines():
                by_run_id[json.loads(line)["id"]] = run
            for line in (RUNS / run / "out" / "align.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                align[r["id"]] = r
    used = {k["item"] for pk in a.exclude for k in json.loads((PACKS / f"key_{pk}.json").read_text(encoding="utf-8"))}
    voices_of = defaultdict(dict)
    for (item, voice), m in units.items():
        voices_of[item][voice] = m
    rng = random.Random(f"4|pack|edit2|{lang}")
    cands = []
    for (item, voice), m in sorted(units.items()):
        it = items[item]
        if it["pair"] != pair or item in used or not {"src", "regen", a.arm} <= set(m):
            continue
        ref, g_src = m["regen"].get("gop_gold"), m["src"].get("gop_gold")
        broken = ref is not None and g_src is not None and g_src < ref - 0.25
        cands.append({"item": item, "voice": voice, "broken": broken, "m": m})
    rng.shuffle(cands)
    taken, chosen = set(), []
    for kind, n, need_broken in (("edited", 24, True), ("cut-paste-other", 8, False), ("cut-paste-same", 8, False), ("untouched", 8, False)):
        got = 0
        for c in cands:
            if got >= n or c["item"] in taken or (need_broken and not c["broken"]):
                continue
            if kind.startswith("cut-paste"):
                if not align.get(c["m"]["src"]["id"], {}).get("seconds"):
                    continue
                if kind == "cut-paste-same":
                    donor = c["voice"]
                else:
                    others = sorted(v for v, mm in voices_of[c["item"]].items() if v != c["voice"] and mm.get("regen", {}).get("name_mms"))
                    if not others:
                        continue
                    donor = others[int(hashlib.sha1(f"{c['item']}|donor".encode()).hexdigest(), 16) % len(others)]
                if not voices_of[c["item"]][donor]["regen"].get("name_mms"):
                    continue
                c = dict(c, donor=donor)
            taken.add(c["item"])
            chosen.append(dict(c, kind=kind))
            got += 1
    need = set()
    for c in chosen:
        m = c["m"]
        need |= {m["src"]["id"], m["regen"]["id"], m[a.arm]["id"]}
        if c.get("donor"):
            need.add(voices_of[c["item"]][c["donor"]]["regen"]["id"])
    raw_path = lambda rid: RUNS / by_run_id[rid] / "out" / "raw" / f"{rid}.flac"
    if a.pull:
        for rid in sorted(need):
            if not raw_path(rid).exists():
                raw_path(rid).parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{REMOTE}/{by_run_id[rid]}/out/raw/{rid}.flac",
                                str(raw_path(rid).parent) + "/"], check=True)
    folder = PACKS / f"{a.tag}_{lang}"
    folder.mkdir(parents=True, exist_ok=True)
    rng.shuffle(chosen)
    key, blocks = [], []
    for k, c in enumerate(chosen, 1):
        m, it = c["m"], items[c["item"]]
        if c["kind"] == "edited":
            y, sr = read_audio(raw_path(m[a.arm]["id"]))
        elif c["kind"] == "untouched":
            y, sr = read_audio(raw_path(m["regen"]["id"]))
        else:
            dm = voices_of[c["item"]][c["donor"]]["regen"]
            ys, sr = read_audio(raw_path(m["src"]["id"]))
            yr, sr2 = read_audio(raw_path(dm["id"]))
            assert sr2 == sr
            a0, b0 = dm["name_mms"]
            y = cut_paste(ys, yr, align[m["src"]["id"]]["seconds"], [a0 * 0.02, (b0 + 1) * 0.02], sr)
        code = hashlib.sha1(f"edit2|{lang}|{c['item']}|{c['voice']}|{c['kind']}".encode()).hexdigest()[:8]
        sf.write(str(folder / f"{code}.wav"), level(y, sr), sr)
        words = it["text_gold"].split()
        spans = " ".join(f'<span class="w" data-i="{i}">{html.escape(w)}</span>' for i, w in enumerate(words))
        blocks.append(ITEM.replace("__CODE__", code).replace("__N__", str(k)).replace("__WORDS__", spans))
        key.append({"code": code, "kind": c["kind"], "item": c["item"], "voice": c["voice"], "donor": c.get("donor"), "name_word": it["word"],
                        "kind_error": it["kind"], "gold": it["gold"], "wrong": it["wrong"], "template": it["template"]})
    (folder / "index.html").write_text(PAGE.replace("__NAME__", f"{a.tag}_{lang}").replace("__ITEMS__", "\n".join(blocks)), encoding="utf-8")
    (PACKS / f"key_{a.tag}_{lang}.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pack": f"{a.tag}_{lang}", "clips": len(key), "kinds": {kk: sum(x["kind"] == kk for x in key) for kk in
                                                                         ("edited", "untouched", "cut-paste-other", "cut-paste-same")}}))


SPAGE = """<!doctype html><meta charset="utf-8"><title>Which name __NAME__</title>
<style>body{font-family:sans-serif;max-width:920px;margin:2em auto}div.item{border:1px solid #ccc;padding:1em;margin:1em 0}
label{margin-right:1.6em;font-size:1.25em}</style>
<h2>Which name did you hear? __NAME__</h2>
<p>Each recording is a short Tamil customer-service message that contains one name. Below each recording are two
spellings of the name that differ in one sound (for example क / ग, or क / ख). <b>Pick the one the speaker said.</b> Listen
as often as you need, at normal speed. If you really cannot tell, pick "can't tell". You do not need to follow the Tamil.
Work alone; do not share notes.</p>
<p>Your name: <input id="who"> &nbsp; Languages you speak natively: <input id="native"> &nbsp; Headphones? <input id="phones"></p>
__ITEMS__
<button onclick="save()">Download answers</button>
<script>
const plays={};
document.querySelectorAll('audio').forEach(a=>{a.playbackRate=1;a.addEventListener('ratechange',()=>{a.playbackRate=1});
 a.addEventListener('play',()=>{plays[a.dataset.k]=(plays[a.dataset.k]||0)+1})});
function save(){const out={test:'__NAME__',who:document.getElementById('who').value,native:document.getElementById('native').value,
 phones:document.getElementById('phones').value,exported_at:new Date().toISOString(),answers:[]};
 document.querySelectorAll('div.item').forEach(d=>{const c=d.dataset.code;const ch=d.querySelector('input[type=radio]:checked');
  out.answers.push({code:c,choice:ch?ch.value:null,plays:plays[c]||0})});
 const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});const u=URL.createObjectURL(b);
 const l=document.createElement('a');l.href=u;l.download='answers___NAME__.json';l.click()}
</script>"""

SITEM = """<div class="item" data-code="__CODE__"><div>__N__.</div>
<audio controls preload="none" data-k="__CODE__" src="__CODE__.wav"></audio><p>
<label><input type="radio" name="c__CODE__" value="0"> __O0__</label>
<label><input type="radio" name="c__CODE__" value="1"> __O1__</label>
<label><input type="radio" name="c__CODE__" value="unsure"> can't tell</label></p></div>"""


def tts_id(tid, voice, rep=0):
    """``probe_job.requests``' clip id (the same in every run that synthesises the text)."""
    return hashlib.sha1(f"{tid}|{voice}|{rep}".encode()).hexdigest()[:16]


def cmd_sounds(a):
    """L2 pack (README): per name of ``inputs/listen_l2_items.jsonl``, three clips in the team speaker's voice: `T1` and
    `D_a` from `s2_main`, `D_b` from `l2_tts`; the two Devanagari spellings shown in an order fixed per clip by a hash."""
    import soundfile as sf
    items = [json.loads(l) for l in (Path(__file__).resolve().parent / "inputs" / "listen_l2_items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    voice = "member_k_pvcmix_ta"
    clips = []
    for it in items:
        clips += [(it, "T1", a.s2_run, it["t1_tid"]), (it, "D_a", a.s2_run, it["da_tid"]), (it, "D_b", a.l2_run, it["db_tid"])]
    for _it, _kind, run, tid in clips:
        dest = RUNS / run / "out" / "wav"
        cid = tts_id(tid, voice)
        if a.pull and not (dest / f"{cid}.wav").exists():
            dest.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{REMOTE}/{run}/out/wav/{cid}.wav", str(dest) + "/"], check=True)
    rng = random.Random("4|pack|sounds|ta")
    rng.shuffle(clips)
    folder = PACKS / f"{a.tag}_ta"
    folder.mkdir(parents=True, exist_ok=True)
    key, blocks = [], []
    for k, (it, kind, run, tid) in enumerate(clips, 1):
        y, sr = read_audio(RUNS / run / "out" / "wav" / f"{tts_id(tid, voice)}.wav")
        code = hashlib.sha1(f"sounds|{it['item']}|{kind}".encode()).hexdigest()[:8]
        a_first = int(code, 16) % 2 == 0
        opts = [it["name_a"], it["name_b"]] if a_first else [it["name_b"], it["name_a"]]
        sf.write(str(folder / f"{code}.wav"), level(y, sr), sr)
        blocks.append(SITEM.replace("__CODE__", code).replace("__N__", str(k)).replace("__O0__", html.escape(opts[0]))
                      .replace("__O1__", html.escape(opts[1])))
        idx_a = 0 if a_first else 1
        key.append({"code": code, "item": it["item"], "cls": it["cls"], "kind": kind, "options": opts, "idx_name": idx_a,
                        "idx_written": None if kind == "T1" else (idx_a if kind == "D_a" else 1 - idx_a), "clip": tts_id(tid, voice), "run": run})
    (folder / "index.html").write_text(SPAGE.replace("__NAME__", f"{a.tag}_ta").replace("__ITEMS__", "\n".join(blocks)), encoding="utf-8")
    (PACKS / f"key_{a.tag}_ta.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pack": f"{a.tag}_ta", "clips": len(key), "kinds": {kk: sum(x["kind"] == kk for x in key) for kk in ("T1", "D_a", "D_b")}}))


RPAGE = """<!doctype html><meta charset="utf-8"><title>Spoken Tamil rewrites __NAME__</title>
<style>body{font-family:sans-serif;max-width:980px;margin:2em auto;line-height:1.5}div.item{border:1px solid #ccc;padding:1em;margin:1.2em 0}
p.orig{background:#f3f3f3;padding:.6em}div.rw{border-left:4px solid #90caf9;padding:.4em .8em;margin:.8em 0}
table td{padding:.15em .6em}label{margin-right:1em}</style>
<h2>Spoken Tamil rewrites __NAME__</h2>
<p>Each block shows a <b>formal</b> Tamil message from a customer-service agent and two rewrites, <b>A</b> and <b>B</b>,
meant to sound the way an agent would actually <i>say</i> it on a phone call. For each rewrite answer four questions,
then say which one you would rather hear. Judge the text as if it were spoken to you. Work alone; do not share notes.
(About 20-25 minutes.)</p>
<p>Your name: <input id="who"> &nbsp; Native language(s): <input id="native"></p>
__ITEMS__
<button onclick="save()">Download answers</button>
<script>
function val(n){const c=document.querySelector('input[name="'+n+'"]:checked');return c?c.value:null}
function save(){const out={test:'__NAME__',who:document.getElementById('who').value,native:document.getElementById('native').value,
 exported_at:new Date().toISOString(),answers:[]};
 document.querySelectorAll('div.item').forEach(d=>{const c=d.dataset.code;const r={code:c,prefer:val('p'+c)};
  for(const x of ['A','B'])r[x]={meaning:val('m'+x+c),fact_changed:val('f'+x+c),natural:val('n'+x+c),polite:val('o'+x+c)};
  out.answers.push(r)});
 const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});const u=URL.createObjectURL(b);
 const l=document.createElement('a');l.href=u;l.download='answers___NAME__.json';l.click()}
</script>"""


def _radios(name, opts):
    return " ".join(f'<label><input type="radio" name="{name}" value="{v}"> {html.escape(t)}</label>' for v, t in opts)


def _rw_block(x, code, text):
    return (f'<div class="rw"><b>{x}</b>: {html.escape(text)}<table>'
            f'<tr><td>Same meaning as the original?</td><td>{_radios("m" + x + code, [("yes", "yes"), ("partly", "partly"), ("no", "no")])}</td></tr>'
            f'<tr><td>Did any number, date, amount, name or ID change?</td><td>{_radios("f" + x + code, [("no", "no"), ("yes", "yes")])}</td></tr>'
            f'<tr><td>How natural as spoken Tamil an agent would say? (1 = not at all, 5 = fully)</td><td>{_radios("n" + x + code, [(str(i), str(i)) for i in range(1, 6)])}</td></tr>'
            f'<tr><td>Polite enough for a customer?</td><td>{_radios("o" + x + code, [("yes", "yes"), ("no", "no")])}</td></tr></table></div>')


def cmd_rewrite(a):
    """R5 pack (README): 30 formal agent messages (6 per domain, by a hash order), the student (`lora`) and the teacher
    (`prompted`) rewrites as A / B in an order fixed per message by a hash."""
    out = RUNS / a.run / "out"
    rj = lambda f: {r["id"]: r for r in (json.loads(l) for l in (out / f).read_text(encoding="utf-8").splitlines() if l.strip())}
    test, lora, prom = rj("test_agent.jsonl"), rj("lora_agent.jsonl"), rj("prompted_agent.jsonl")
    h = lambda x: hashlib.sha1(f"r5|{x}".encode()).hexdigest()
    chosen = []
    for dom in sorted({t["domain"] for t in test.values()}):
        ids = sorted((i for i, t in test.items() if t["domain"] == dom and i in lora and i in prom), key=h)
        chosen += ids[:a.per_domain]
    chosen.sort(key=lambda i: h(i + "|order"))
    folder = PACKS / f"{a.tag}_ta"
    folder.mkdir(parents=True, exist_ok=True)
    key, blocks = [], []
    for k, i in enumerate(chosen, 1):
        code = h(i)[:8]
        lora_first = int(h(i + "|ab"), 16) % 2 == 0
        texts = (lora[i]["output"], prom[i]["output"]) if lora_first else (prom[i]["output"], lora[i]["output"])
        blocks.append(f'<div class="item" data-code="{code}"><div>{k}. <i>{html.escape(test[i]["domain"])}</i></div>'
                      f'<p class="orig"><b>Original (formal):</b> {html.escape(test[i]["formal"])}</p>'
                      + _rw_block("A", code, texts[0]) + _rw_block("B", code, texts[1])
                      + f'<p>Which would you rather hear on a call? {_radios("p" + code, [("A", "A"), ("B", "B"), ("same", "no preference")])}</p></div>')
        key.append({"code": code, "id": i, "domain": test[i]["domain"], "A": "lora" if lora_first else "prompted", "B": "prompted" if lora_first else "lora",
                        "facts": test[i]["facts"]})
    (folder / "index.html").write_text(RPAGE.replace("__NAME__", f"{a.tag}_ta").replace("__ITEMS__", "\n".join(blocks)), encoding="utf-8")
    (PACKS / f"key_{a.tag}_ta.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pack": f"{a.tag}_ta", "messages": len(key), "lora_as_A": sum(x["A"] == "lora" for x in key)}))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("edit")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--pull", action="store_true", help="rsync the chosen clips' raw decodes from the cluster")
    e.add_argument("--arm", default="rate", help="the edit arm the packs hear (W1's best length rule, carried into W1c)")
    e.add_argument("--items", default="fixword_w1.jsonl")
    e.add_argument("--tag", default="edit", help="pack name prefix")
    r = sub.add_parser("real")
    r.add_argument("--run", default="w2_main")
    r.add_argument("--spans-run", default="w2_spans")
    r.add_argument("--arm", default="noref")
    r.add_argument("--tag", default="real")
    r.add_argument("--pull", action="store_true")
    e2 = sub.add_parser("edit2")
    e2.add_argument("--set", nargs="+", required=True, help="items_file:run,run,... (W1 sets pooled)")
    e2.add_argument("--exclude", nargs="*", default=[], help="packs whose names are left out")
    e2.add_argument("--arm", default="learned_slot")
    e2.add_argument("--lang", default="hi")
    e2.add_argument("--tag", default="slot2")
    e2.add_argument("--pull", action="store_true")
    rw = sub.add_parser("rewrite")
    rw.add_argument("--run", default="r3c_main")
    rw.add_argument("--per-domain", type=int, default=6)
    rw.add_argument("--tag", default="rewrite")
    so = sub.add_parser("sounds")
    so.add_argument("--s2-run", default="s2_main")
    so.add_argument("--l2-run", default="l2_tts")
    so.add_argument("--tag", default="sounds")
    so.add_argument("--pull", action="store_true")
    a = p.parse_args(argv)
    {"edit": cmd_edit, "real": cmd_real, "edit2": cmd_edit2, "sounds": cmd_sounds, "rewrite": cmd_rewrite}[a.cmd](a)


if __name__ == "__main__":
    main()
