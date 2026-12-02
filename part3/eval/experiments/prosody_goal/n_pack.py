"""Listening packs of the next block's probes (README "Next block", Amendment N-1): built on the clips of a finished run, scored by Member A.

    python -m eval.experiments.prosody_goal.n_pack ps  <run out> --probe n1|n4 --lang hi --dest <folder> --key <private key.json> [--clips 20] [--arms A Aqq]
    python -m eval.experiments.prosody_goal.n_pack ab  <run out> --probe n2|n3 --lang ta --dest <folder> --key <private key.json> [--max-items 20]
    python -m eval.experiments.prosody_goal.n_pack score-ps <answers.json> ... <private key.json>
    python -m eval.experiments.prosody_goal.n_pack score-ab <answers.json> <private key.json>

``ps`` is the E5 absolute pack (``e5_pack``'s form: Right language / Same person as the reference / Natural, reason ticks, the fact typed before the text shows; the reference is
the speaker's prompt wav, the enrollment for N4), 20 clips = both versions of 10 replies. N1: the question replies' ``A`` and ``Aqq`` (``--arms``; same arrangement, only
the mark differs), Part 2 speaker. N4: B under ``member_k_pvcmix_<lang>`` and under ``member_k_zeroshot`` (the "arm" in the key is the voice). Replies are chosen by a seeded
hash ranking (``shared.rng.rng_for``, seed 4) among those whose two clips exist.
``ab`` is a blinded A/B page (``p7_pack``'s page: Version 1 / Version 2 / No difference, "Which version sounds more natural?"), one item per (reply, voice) and contrast where the
two clips differ: N2 B against B_dbl and B against B_split (the Part 2 speaker), N3 Pj against Pj_min3 and Pj against Pj_major (the Part 2 speaker, then the slow voice). Items are
drawn by a seeded ranking, alternating between the contrasts, ``--max-items`` (20) in all. Pages hold codes only; the key (code -> case, voice, contrast, which arm is Version 1) is
written to ``--key``, outside ``--dest``.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from eval.experiments.prosody_goal import design_goal
from eval.experiments.prosody_goal import e5_pack as E5
from eval.experiments.prosody_goal import p7_pack as P7
from eval.experiments.prosody_goal import selfcontained as SC
from eval.experiments.prosody_goal.selfcontained import (
    PackError,
    build_absolute,
    inline_html,
    js_json,
)
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import measure as M
from shared.rng import rng_for

AB_QUESTION = "Which version sounds more natural?"
PS_ARMS = {"n1": ("A", "Aqq"), "n4": ("B", "B")}
AB_CONTRASTS = {"n2": (("B", "B_dbl"), ("B", "B_split")), "n3": (("Pj", "Pj_min3"), ("Pj", "Pj_major"))}
QUESTION_KINDS = ("fact",)


def label_of(probe: str, arm: str, voice: str) -> str:
    return voice if probe == "n4" else arm


def ps_voices(probe: str, lang: str) -> tuple[str, ...]:
    return (D.PART2_VOICE[lang], design_goal.N_VOICE_ZEROSHOT) if probe == "n4" else (D.PART2_VOICE[lang],)


def ps_candidates(out: Path, requests: dict, probe: str, lang: str, arms) -> list[dict]:
    """[{case, ids: {label: request id}}] of the replies with both clips of repeat 0 on disk."""
    voices, kinds = ps_voices(probe, lang), {c["id"]: c["kind"] for c in C.load(f"{lang}_{probe}")}
    want = {(a, v): label_of(probe, a, v) for v in voices for a in set(arms) if (probe == "n4" and a == "B") or (probe != "n4" and v == voices[0])}
    by = defaultdict(dict)
    for r in requests.values():
        label = want.get((r["arm"], r["voice"])) if r["kind"] == "reply" and r["rep"] == 0 else None
        if label and not r["case"].endswith("~st"):
            by[r["case"]][label] = r["id"]
    need = set(want.values()) if probe == "n4" else set(arms)
    return [{"case": case, "ids": ids} for case, ids in sorted(by.items())
            if set(ids) >= need and kinds.get(case) in QUESTION_KINDS and all(E5.clip_path(out, requests, ids[k]).is_file() for k in need)]


def build_ps(out: Path, probe: str, lang: str, dest: Path, key_path: Path, clips: int = 20, arms=None, voices_root: Path | None = None) -> dict:
    out, dest, key_path = Path(out), Path(dest), Path(key_path)
    if dest.resolve() in key_path.resolve().parents or key_path.resolve().parent == dest.resolve():
        raise PackError("the private key must live outside the pack folder")
    arms = tuple(arms or PS_ARMS[probe])
    requests = {r["id"]: r for r in M.read_jsonl(out / "requests.jsonl")}
    cases = {c["id"]: c for c in C.load(f"{lang}_{probe}")}
    texts = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    cands = ps_candidates(out, requests, probe, lang, arms)
    labels = list(dict.fromkeys(label_of(probe, a, v) for v in ps_voices(probe, lang) for a in arms))[:2]
    chosen = sorted(cands, key=lambda c: rng_for("n_pack", probe, lang, c["case"]).random())[:clips // len(labels)]
    if not chosen:
        raise PackError(f"no reply of {probe} with both clips (repeat 0) in {out}")
    voice0 = ps_voices(probe, lang)[-1] if probe == "n4" else ps_voices(probe, lang)[0]            # N4: the reference is the enrollment alone
    trials, key = [], {"probe": probe, "lang": lang, "arms": labels, "codes": {}, "items": {}}
    for c in chosen:
        for label in labels:
            rid = c["ids"][label]
            trials.append({"clip_id": rid, "wav_path": E5.clip_path(out, requests, rid), "text": texts[c["case"]]["texts"]["current"], "fact_prompt": E5.fact_prompt(cases[c["case"]])})
            key["items"][rid] = {"case": c["case"], "arm": label, "voice": requests[rid]["voice"], "voice_class": "fast", "kind": cases[c["case"]]["kind"], "pair": c["case"]}
    name = f"n_{probe}_{lang}"
    ref = E5.reference_wav(out, voice0, voices_root)
    dest.mkdir(parents=True, exist_ok=True)
    made = build_absolute(trials, dest / f"{name}.html", name, ref)
    key["codes"] = made["codes"]
    key["pack"] = {"name": name, "html": f"{name}.html", "reference": bool(ref), "clips": len(trials), "reference_voice": voice0}
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"html": dest / f"{name}.html", "clips": len(trials), "replies": len(chosen), "candidates": len(cands), "reference": bool(ref), "key": key_path}


def score_ps(docs: list[dict], key: dict) -> dict:
    """Per label (arm; N4: voice): the share of yes per question with a 95% bootstrap over clips; the second label minus the first, paired over replies."""
    per: dict = defaultdict(lambda: defaultdict(list))
    for doc in docs:
        for row in SC.absolute_rows(doc, key["codes"]):
            for q in E5.QUESTIONS:
                if row[q] is not None:
                    per[row["clip_id"]][q].append(float(row[q]))
    clip = {cid: {q: statistics.fmean(v) for q, v in qs.items()} for cid, qs in per.items()}
    first, second = key["arms"][0], key["arms"][-1]
    out = {"clips_answered": len(clip), "arms": {}, "paired": {}}
    for q in E5.QUESTIONS:
        for label in key["arms"]:
            out["arms"].setdefault(label, {})[q] = M.bootstrap([clip[c][q] for c in clip if q in clip[c] and key["items"][c]["arm"] == label], f"npack|{label}|{q}")
        by = defaultdict(dict)
        for c in clip:  # noqa: PLC0206 - mutates the lists, not the dict
            if q in clip[c]:
                by[key["items"][c]["pair"]][key["items"][c]["arm"]] = clip[c][q]
        out["paired"].setdefault(f"{second} - {first}", {})[q] = M.bootstrap([a[second] - a[first] for a in by.values() if first in a and second in a], f"npack|{second}-{first}|{q}")
    return out


# ------------------------------------------------------------------------------------------------------------------ A/B
def ab_items(requests: dict, probe: str, voices: tuple[str, ...]) -> dict[tuple, list[dict]]:
    """{(base arm, other arm): [{case, voice, ids: {arm: id}}]}: repeat 0, the two clips of a reply and voice, different clips."""
    cell = defaultdict(dict)
    for r in requests.values():
        if r["kind"] == "reply" and r["rep"] == 0 and r["voice"] in voices:
            cell[(r["case"], r["voice"])][r["arm"]] = r
    out = {}
    for base, other in AB_CONTRASTS[probe]:
        out[(base, other)] = [{"case": c, "voice": v, "ids": {base: arms[base]["id"], other: arms[other]["id"]}}
                              for (c, v), arms in sorted(cell.items()) if base in arms and other in arms
                              and (arms[base].get("same_as") or arms[base]["id"]) != (arms[other].get("same_as") or arms[other]["id"])]
    return out


def build_ab(out: Path, probe: str, lang: str, dest: Path, key_path: Path, max_items: int = 20, voices: tuple[str, ...] | None = None) -> dict:
    out, dest, key_path = Path(out), Path(dest), Path(key_path)
    if dest.resolve() in key_path.resolve().parents or key_path.resolve().parent == dest.resolve():
        raise PackError("the private key must live outside the pack folder")
    requests = {r["id"]: r for r in M.read_jsonl(out / "requests.jsonl")}
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    voices = voices or ((D.PART2_VOICE[lang],) if probe == "n2" else (D.PART2_VOICE[lang], D.PROMPT_PILOT[lang][0]))
    found = ab_items(requests, probe, voices)
    ranked = {k: sorted(v, key=lambda it: rng_for("n_pack", "ab", probe, lang, *k, it["case"], it["voice"]).random()) for k, v in found.items()}
    items, k = [], 0
    while len(items) < max_items and any(ranked.values()):
        pair = list(ranked)[k % len(ranked)]
        if ranked[pair]:
            items.append(dict(ranked[pair].pop(0), contrast=pair))
        k += 1
    if not items:
        raise PackError(f"no reply of {probe} where the arms of a contrast differ in {out}")
    name = f"n_{probe}_{lang}"
    files, public, key = {}, [], {}
    for it in items:
        base, other = it["contrast"]
        code = P7.blind(name, it["case"] + "|" + other, it["voice"])
        first = rng_for("n_pack", "ab", "side", it["case"], it["voice"], other).random() < 0.5
        order = (base, other) if first else (other, base)
        for side, arm in zip("ab", order):
            wav = E5.clip_path(out, requests, it["ids"][arm])
            if not wav.is_file():
                raise PackError(f"missing audio: {wav}")
            files[f"audio/{code}_{side}.wav"] = wav.read_bytes()
        public.append({"code": code, "text": cases[it["case"]]["texts"]["current"]})
        key[code] = {"case": it["case"], "voice": it["voice"], "contrast": f"{other} vs {base}", "base": base, "other": other, "a": order[0], "b": order[1], "ids": it["ids"]}
    rng_for("n_pack", "ab", "order", name).shuffle(public)
    page = (P7.PAGE.replace("__NAME_JS__", js_json(name)).replace("__NAME__", html_lib.escape(name)).replace("__TRIALS__", js_json(public))
            .replace("__QUESTION__", js_json(AB_QUESTION)))
    html = inline_html(page, files.get, sorted(files), name)
    dest.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    (dest / f"{name}.html").write_text(html, encoding="utf-8")
    key_path.write_text(json.dumps({"pack": name, "question": AB_QUESTION, "items": key}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"html": dest / f"{name}.html", "items": len(public), "per_contrast": {f"{o} vs {b}": len(v) for (b, o), v in found.items()}, "key": key_path}


def score_ab(answers: dict, key: dict) -> dict:
    """Per contrast: wins of the changed arm, wins of the base arm, no difference, unanswered."""
    out = defaultdict(lambda: {"changed": 0, "base": 0, "same": 0, "unanswered": 0})
    for a in answers["answers"]:
        k = key["items"][a["code"]]
        t = out[k["contrast"]]
        if a["pick"] is None:
            t["unanswered"] += 1
        elif a["pick"] == "same":
            t["same"] += 1
        else:
            t["changed" if k[a["pick"]] == k["other"] else "base"] += 1
    return {c: dict(t, decided=t["changed"] + t["base"]) for c, t in sorted(out.items())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("ps", "ab"):
        b = sub.add_parser(name)
        b.add_argument("out", type=Path)
        b.add_argument("--probe", required=True, choices=("n1", "n4") if name == "ps" else ("n2", "n3"))
        b.add_argument("--lang", required=True, choices=("hi", "ta"))
        b.add_argument("--dest", type=Path, required=True)
        b.add_argument("--key", type=Path, required=True)
        if name == "ps":
            b.add_argument("--clips", type=int, default=20)
            b.add_argument("--arms", nargs=2)
            b.add_argument("--voices-root", type=Path)
        else:
            b.add_argument("--max-items", type=int, default=20)
    for name in ("score-ps", "score-ab"):
        s = sub.add_parser(name)
        s.add_argument("files", nargs="+", type=Path, help="answers.json ... then the private key")
    a = p.parse_args(argv)
    if a.cmd == "ps":
        r = build_ps(a.out, a.probe, a.lang, a.dest, a.key, a.clips, a.arms, a.voices_root)
        print(json.dumps({k: str(v) for k, v in r.items()}))
    elif a.cmd == "ab":
        r = build_ab(a.out, a.probe, a.lang, a.dest, a.key, a.max_items)
        print(json.dumps({k: (str(v) if not isinstance(v, (dict, int)) else v) for k, v in r.items()}))
    else:
        *answers, key = a.files
        docs = [json.loads(x.read_text(encoding="utf-8")) for x in answers]
        key = json.loads(key.read_text(encoding="utf-8"))
        print(json.dumps(score_ps(docs, key) if a.cmd == "score-ps" else score_ab(docs[0], key), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
