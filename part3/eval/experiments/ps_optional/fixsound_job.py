"""W5 on the cluster: fix a name by its sounds, inside an existing reply (§4.3 x §4.1).

    <Part 2 python> -m eval.experiments.ps_optional.fixsound_job --voices member_k_pvcmix --out {out}
    <Part 2 python> -m eval.experiments.ps_optional.fixsound_job --items .../fixsound_w5b.jsonl --voices member_k_pvcmix --out {out}

W5b (``build.py fixsound --side hi``): the other direction, a Tamil name with ழ inside a Hindi reply, written in Devanagari
with ल (what a Hindi reply writes today); the map's fix is Latin ``zh``; ழ judged as S2 (J2t, J3).

A Tamil reply says a Hindi-origin name written in Tamil script, so its voicing is left to the voice (S2: chance). The
user writes the name's sounds; ``correct.py`` renders them in the form the S1 map chooses for a Tamil reply (inline
Devanagari); only that word is regenerated inside the finished reply (``edit.py``, the learned slot hole of W1d) and
spliced back. Items: ``inputs/fixsound_w5.jsonl`` (``build.py fixsound``).

Stages: ``src`` / ``align`` / ``edit`` are ``fixword_job``'s (the source with the Tamil-script name, the regenerated reply
with the corrected name, the `learned_slot` edit); ``measure`` (here): per clip, the name's frames by MMS (tam) alignment
of the Tamil-script reply; over them, the S1/S2 judges' choice between the name's sounds and each one-property twin
(J1 IPA and J2h MMS-hin; voicing and aspiration twins); Whisper's free transcript (the other words); ECAPA of the name's
region and of the clip; pitch and level jumps at the edit's cuts and at the same places of the source.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
import unicodedata
from pathlib import Path

import numpy as np

from eval.experiments.prosody_research import pitch as PT
from eval.experiments.ps_optional import fixword_job as F
from eval.experiments.ps_optional import inventory as I
from eval.experiments.ps_optional.probe_job import (
    Forced,
    Judges,
    align_words,
    ctc_ll,
    j1_variants,
    window,
)
from eval.experiments.written_form.job import (
    Ledger,
    chars_in,
    log,
    read_jsonl,
    voice_path,
    voices,
)

HERE = Path(__file__).resolve().parent
J1C = "r=r,h=ɦ"


def stage_measure(out, reqs, manifest, items):
    import torch
    import torch.nn.functional as Fn
    from speechbrain.inference.speaker import EncoderClassifier
    tts = Ledger(out / "tts.jsonl").rows
    eds = Ledger(out / "edit.jsonl").rows
    led = Ledger(out / "measure.jsonl")
    todo = [r for r in reqs if (r["id"] in tts or r["id"] in eds) and r["id"] not in led.rows]
    log(stage="measure", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    J, W = Judges(manifest), Forced(manifest)
    cache = Path(os.environ["XDG_CACHE_HOME"]) / "ecapa"
    cache.mkdir(parents=True, exist_ok=True)
    ecapa = EncoderClassifier.from_hparams(source=manifest["models"]["ecapa"], savedir=str(cache),
                                          overrides={"pretrained_path": manifest["models"]["ecapa"]}, run_opts={"device": "cuda"})

    def vec(w):
        w = w / (np.max(np.abs(w)) + 1e-7) * 0.9
        with torch.inference_mode():
            return Fn.normalize(ecapa.encode_batch(torch.tensor(w)[None].to("cuda")).squeeze(), dim=-1)

    V = voices()
    pv = {}
    by_item = {it["item"]: it for it in items}
    cuts = {e["source"]: e for e in eds.values() if e["arm"] == "learned_slot"}
    for n, r in enumerate(todo):
        it = by_item[r["item"]]
        y, sr = F.read_audio(out / "raw" / f"{r['id']}.flac")
        x = F.to16k(y, sr)
        rec = {"id": r["id"], "arm": r["arm"], "item": r["item"], "voice": r["voice"]}
        lang = it["pair"][:2]
        ml = F.MMS_LANG[lang]
        L = J.mms_emit(x, ml)
        spans = align_words(L, J.mms_vocab[ml], it["align_wrong"].split())
        if spans and it["word"] in spans:
            span = spans[it["word"]]
            rec["name_mms"] = list(span)
            res = []
            for t in it["twins"]:
                own, tw = it["sounds"], t["sounds"]
                if t["cls"] == "ZH":
                    # S2's judges for ழ: MMS-tam over the name's frames (Tamil script), Whisper teacher-forced over the
                    # whole carrier with the name in Tamil script (the carrier's language token)
                    et = J.mms_emit(x, "tam")
                    j2t = [ctc_ll(window(et, span), chars_in(I.render(s, "T1"), J.mms_vocab["tam"]), J.mms_vocab["tam"]["<pad>"]) for s in (own, tw)]
                    j3 = W.score(x, lang, [it["template"].format(name=I.render(s, "T1")) for s in (own, tw)])
                    res.append({"cls": "ZH", "j2t": j2t, "j3": j3})
                    continue
                ip, eh = J.ipa_emit(x), J.mms_emit(x, "hin")
                j1 = [ctc_ll(window(ip, span), J.ipa_ids(j1_variants(I.ipa(s))[J1C]) or [], J.ipa_blank) for s in (own, tw)]
                j2 = [ctc_ll(window(eh, span), chars_in(I.render(s, "D"), J.mms_vocab["hin"]), J.mms_vocab["hin"]["<pad>"]) for s in (own, tw)]
                res.append({"cls": t["cls"], "j1": j1, "j2h": j2})
            rec["judges"] = res
            a, b = span
            ra, rb = max(0, int((a * 0.02 - 0.5) * 16000)), min(x.size, int(((b + 1) * 0.02 + 0.5) * 16000))
            if r["voice"] not in pv:
                yv, srv = F.read_audio(voice_path(manifest, V[r["voice"]]))
                pv[r["voice"]] = vec(F.to16k(yv, srv))
            if rb - ra > 8000:
                rec["ecapa_name"] = round(float((vec(x[ra:rb]) * pv[r["voice"]]).sum()), 4)
            rec["ecapa_clip"] = round(float((vec(x) * pv[r["voice"]]).sum()), 4)
        feats = W.proc(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        with torch.inference_mode():
            ids = W.model.generate(input_features=feats, language=it["pair"][:2], task="transcribe", max_new_tokens=200)
        rec["whisper"] = W.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        places = None
        if r["arm"] == "learned_slot" and r["id"] in eds:
            places = [eds[r["id"]]["cut1_s"], eds[r["id"]]["cut2_s"]]
        elif r["arm"] == "src" and r["id"] in cuts:
            hop, rate = tts[r["id"]]["hop"], tts[r["id"]]["rate"]
            b = cuts[r["id"]]["bounds"]
            places = [b["a"] * hop / rate, b["b_src"] * hop / rate]
        if places:
            f0 = PT.track(y, sr)
            rec["seams"] = [dict(t=round(t, 4), **F.jumps(y, sr, t, f0)) for t in places]
        led.add(rec)
        if n % 50 == 0:
            log(stage="measure", done=n, of=len(todo))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items", type=Path, default=HERE / "inputs" / "fixsound_w5.jsonl")
    p.add_argument("--voices", nargs="+", required=True)
    p.add_argument("--stages", default="src,align,edit,measure")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    os.environ["RESEARCH_RUN_CODE"] = str(Path(os.environ["RESEARCH_MANIFEST"]).parent / "code")
    a.out.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(a.items)
    for it in items:
        for k in ("gold", "wrong", "text_gold", "text_wrong", "align_wrong"):
            it[k] = unicodedata.normalize("NFC", it[k])
    reqs = F.requests(items, a.voices, ["learned_slot"])
    (a.out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in reqs), encoding="utf-8")
    log(requests=len(reqs), items=len(items), host=socket.gethostname(), job=os.environ.get("JOB_ID"))
    for st in a.stages.split(","):
        t0 = time.time()
        if st == "src":
            F.stage_src(a.out, reqs, manifest)
        elif st == "align":
            F.stage_align(a.out, reqs, manifest, items, a.out)
        elif st == "edit":
            F.stage_edit(a.out, reqs, manifest, items, ["learned_slot"], a.out)
        elif st == "measure":
            stage_measure(a.out, reqs, manifest, items)
        else:
            raise SystemExit(f"unknown stage {st}")
        log(stage=st, finished=True, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
