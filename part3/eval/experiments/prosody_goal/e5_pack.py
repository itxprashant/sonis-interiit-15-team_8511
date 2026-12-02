"""E5 listening pack of S5 (README "E5. Listening packs", Amendment S5-1): the PS-form absolute pack on the clips of an ``s5_<lang>_v1`` run.

    python -m eval.experiments.prosody_goal.e5_pack build <run out> --lang hi --dest <folder> --key <private key.json> [--clips 40] [--voices-root <dir>]
    python -m eval.experiments.prosody_goal.e5_pack score <answers.json> [<answers.json> ...] <private key.json>

``build`` reads a finished (not necessarily measured) run: ``requests.jsonl``, ``cases.json``, ``wav/``. Clips: arms A, B and C1 of the same replies (kinds fact and
medium = single fact replies and 15-25 s messages), repeat 0, in two voices (the Part 2 speaker and the first of ``HELD_OUT_SLOW[lang]``). A (reply, voice) is taken
whole, its three clips, so the arms are heard on the same words: ``--clips 40`` gives 13 such triples = 39 clips (7 in the Part 2 speaker, 6 in the slow voice), the
closest a multiple of three. Triples are chosen by a seeded hash ranking (``shared.rng.rng_for``, seed 4) among the replies whose three clips exist.
One self-contained HTML per voice (``selfcontained.build_absolute``: Right language / Same person as the reference / Natural, reason ticks, the fact typed before the
text shows, answers exported as JSON): one page cannot carry two reference voices, so a language is two files, ``e5_<lang>_1.html`` and ``_2.html``. The reference is
the voice's own prompt wav (``voices.json`` through the run's manifest, or ``--voices-root``); with no prompt file the pack has no "Same person" question. The pages
hold codes only, never an arm, a voice name or a request id. The private key (code -> arm, voice, case, request id) is written to ``--key``, which must lie outside
``--dest``. ``score`` joins exports with the key: per arm (and per voice class) the share of yes per question with a 95% bootstrap over clips (the raters' answers to a
clip averaged first), and B - A, C1 - A paired over (reply, voice).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from eval.experiments.prosody_goal import design_goal
from eval.experiments.prosody_goal import selfcontained as SC
from eval.experiments.prosody_goal.selfcontained import PackError, build_absolute
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import measure as M
from shared.rng import rng_for

ARMS = ("A", "B", "C1")
KINDS = ("fact", "medium")
REPO = Path(__file__).resolve().parents[3]
FACT_WORDS = {"MONEY": "amount", "DATETIME": "date or time", "ID": "code or ID", "PHONE": "phone number", "RANGE": "range", "NUM": "number", "PCT": "percentage"}
QUESTIONS = {"right_language": "Right language?", "same_person": "Same person as the reference?", "natural": "Natural?"}


def pack_voices(lang: str) -> tuple[str, str]:
    return D.PART2_VOICE[lang], D.HELD_OUT_SLOW[lang][0]


def clip_path(out: Path, requests: dict, rid: str) -> Path:
    return out / "wav" / f"{requests[rid].get('same_as') or rid}.wav"


def fact_prompt(case: dict) -> str:
    words = list(dict.fromkeys(FACT_WORDS.get(f["cls"], "number") for f in case.get("facts") or []))
    return f"Type the {' and '.join(words)} you heard, as you heard it." if words else ""


def reference_wav(out: Path, voice: str, voices_root: Path | None = None) -> Path | None:
    """The voice's prompt wav (the file ``job.voice_file`` reads), or None when it is not there."""
    v = D.voices()[voice]
    if v["root"] == "voices":
        root = voices_root
        manifest = out.parent / "manifest.json"
        if root is None and manifest.is_file():
            root = Path(json.loads(manifest.read_text(encoding="utf-8"))["data"]["voices"])
    else:
        root = REPO
    path = root / v["file"] if root else None
    return path if path and path.is_file() else None


def candidates(out: Path, requests: dict, lang: str, voice: str) -> list[dict]:
    """[{case, kind, ids: {arm: request id}}] of the replies with all three clips of repeat 0 on disk."""
    by, kinds = defaultdict(dict), {c["id"]: c["kind"] for c in C.load(f"{lang}_{design_goal.S5_SET}")}
    for r in requests.values():
        if r["kind"] == "reply" and r["voice"] == voice and r["rep"] == 0 and r["arm"] in ARMS:
            by[r["case"]][r["arm"]] = r["id"]
    return [{"case": case, "kind": kinds[case], "ids": ids} for case, ids in sorted(by.items())
            if set(ids) == set(ARMS) and kinds.get(case) in KINDS and all(clip_path(out, requests, i).is_file() for i in ids.values())]


def choose(cands: list[dict], k: int, lang: str, voice: str) -> list[dict]:
    rank = lambda c: rng_for("e5", "rank", lang, voice, c["case"]).random()
    return sorted(cands, key=rank)[:k]


def build(out: Path, lang: str, dest: Path, key_path: Path, clips: int = 40, voices_root: Path | None = None) -> dict:
    out, dest, key_path = Path(out), Path(dest), Path(key_path)
    if dest.resolve() in key_path.resolve().parents or key_path.resolve().parent == dest.resolve():
        raise PackError("the private key must live outside the pack folder")
    requests = {r["id"]: r for r in M.read_jsonl(out / "requests.jsonl")}
    cases = {c["id"]: c for c in C.load(f"{lang}_{design_goal.S5_SET}")}
    texts = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    triples = clips // len(ARMS)
    voices = pack_voices(lang)
    take = [math.ceil(triples / 2), triples // 2]
    key = {"lang": lang, "packs": {}, "codes": {}, "items": {}}
    for k, (voice, n) in enumerate(zip(voices, take), 1):
        chosen = choose(candidates(out, requests, lang, voice), n, lang, voice)
        if not chosen:
            raise PackError(f"no reply of {voice} with the clips of all three arms (repeat 0) in {out}")
        name = f"e5_{lang}_{k}"
        trials = []
        for c in chosen:
            for arm in ARMS:
                rid = c["ids"][arm]
                trials.append({"clip_id": rid, "wav_path": clip_path(out, requests, rid), "text": texts[c["case"]]["texts"]["current"], "fact_prompt": fact_prompt(cases[c["case"]])})
                key["items"][rid] = {"case": c["case"], "arm": arm, "voice": voice, "voice_class": "fast" if voice.startswith("member_k_pvcmix") else "slow", "kind": c["kind"],
                                         "pair": c["case"] + "|" + voice}
        ref = reference_wav(out, voice, voices_root)
        dest.mkdir(parents=True, exist_ok=True)
        made = build_absolute(trials, dest / f"{name}.html", name, ref)
        key["packs"][name] = {"voice": voice, "html": f"{name}.html", "reference": bool(ref), "clips": len(trials)}
        key["codes"].update(made["codes"])
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"dest": dest, "packs": key["packs"], "clips": sum(p["clips"] for p in key["packs"].values()), "key": key_path}


# ------------------------------------------------------------------------------------------------------------- scoring
def score(docs: list[dict], key: dict) -> dict:
    """Per arm (and per voice class): the share of yes per question over clips, bootstrap over clips; B - A and C1 - A paired over (reply, voice)."""
    per: dict = defaultdict(lambda: defaultdict(list))                  # {(clip_id): {question: [answers]}}
    for doc in docs:
        for row in SC.absolute_rows(doc, key["codes"]):
            for q in QUESTIONS:
                if row[q] is not None:
                    per[row["clip_id"]][q].append(float(row[q]))
    clip = {cid: {q: statistics.fmean(v) for q, v in qs.items()} for cid, qs in per.items()}
    out = {"clips_answered": len(clip), "arms": {}, "by_class": {}, "paired": {}}
    for q in QUESTIONS:
        for arm in ARMS:
            vals = [clip[c][q] for c in clip if q in clip[c] and key["items"][c]["arm"] == arm]
            out["arms"].setdefault(arm, {})[q] = M.bootstrap(vals, f"e5|{arm}|{q}")
            for cls in ("fast", "slow"):
                v = [clip[c][q] for c in clip if q in clip[c] and key["items"][c]["arm"] == arm and key["items"][c]["voice_class"] == cls]
                out["by_class"].setdefault(f"{arm}|{cls}", {})[q] = M.bootstrap(v, f"e5|{arm}|{cls}|{q}")
        by_pair = defaultdict(dict)
        for c in clip:  # noqa: PLC0206 - mutates the lists, not the dict
            if q in clip[c]:
                it = key["items"][c]
                by_pair[it["pair"]][it["arm"]] = clip[c][q]
        for arm in ("B", "C1"):
            d = [a[arm] - a["A"] for a in by_pair.values() if arm in a and "A" in a]
            out["paired"].setdefault(f"{arm} - A", {})[q] = M.bootstrap(d, f"e5|{arm}-A|{q}")
    return out


def render(s: dict) -> str:
    f = lambda x: "-" if not x.get("n") else f"{x['mean']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}] (n={x['n']})"
    qs = list(QUESTIONS)
    lines = [f"E5 pack: {s['clips_answered']} clips answered (share of yes, 95% bootstrap over clips)\n", "| arm | " + " | ".join(QUESTIONS[q] for q in qs) + " |", "|---|" + "---|" * len(qs)]
    for name, rows in {**s["arms"], **s["by_class"]}.items():
        lines.append(f"| {name} | " + " | ".join(f(rows[q]) for q in qs) + " |")
    lines += ["", "Paired over (reply, voice), difference in share of yes:", "", "| contrast | " + " | ".join(QUESTIONS[q] for q in qs) + " |", "|---|" + "---|" * len(qs)]
    for name, rows in s["paired"].items():
        lines.append(f"| {name} | " + " | ".join(f(rows[q]) for q in qs) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out", type=Path)
    b.add_argument("--lang", required=True, choices=("hi", "ta"))
    b.add_argument("--dest", type=Path, required=True)
    b.add_argument("--key", type=Path, required=True)
    b.add_argument("--clips", type=int, default=40)
    b.add_argument("--voices-root", type=Path)
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+", type=Path, help="answers.json ... then the private key")
    a = p.parse_args(argv)
    if a.cmd == "build":
        r = build(a.out, a.lang, a.dest, a.key, a.clips, a.voices_root)
        print(json.dumps({"dest": str(r["dest"]), "clips": r["clips"], "packs": r["packs"], "key": str(r["key"])}))
    else:
        *answers, key = a.files
        if not answers:
            p.error("score needs at least one answers file and the key")
        print(render(score([json.loads(x.read_text(encoding="utf-8")) for x in answers], json.loads(key.read_text(encoding="utf-8")))))


if __name__ == "__main__":
    main()
