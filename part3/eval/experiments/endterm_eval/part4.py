"""Part 4's evaluator on the clips of a bench run (README): ``manifest`` writes judge.py's input, ``report`` the per-system tables.

  python -m eval.experiments.endterm_eval.part4 manifest RUN [--systems spans@e2e+rules@e2e+baseline@e2e+oracle | traced] [--text gold]
  python -m eval.experiments.endterm_eval.part4 report HEADLINE [RUN ...] [--text gold]

--text spoken (default): each clip is judged against the text its voice was given, in <run>/part4/. --text gold: against the
reply's gold spoken text, the same reference for every system, in <run>/part4_gold/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from eval.scoring import appendix_a

CRITERIA = ("naturalness", "pronunciation", "speaker_similarity")
OURS, BASELINE = "spans@e2e", "baseline@e2e"
SYSTEMS = "spans@e2e+rules@e2e+baseline@e2e+oracle"
CI_SEED = 4
LANG = {"hi-en": "hi", "ta-en": "ta"}
ROWS = ("system", "id", "pair", "key")
TEXTS = ("spoken", "gold")


def part_dir(run: Path, text: str = "spoken") -> Path:
    return run / ("part4" if text == "spoken" else "part4_gold")


def spoken_rows(run: Path, systems: list[str]) -> list[dict]:
    """[{system, id, pair, key, text}]: eval.runner.audio.audio_rows for ``run`` (same texts, same keys; a system whose meta says
    voice_guard spoke voice_text of its output, as texts_of gives it), read from the folder here because the bench's config fixes
    its folder at import"""
    from eval.runner.audio import clip_key, tts_text
    from eval.runner.systems import is_baseline
    its = json.loads((run / "items.json").read_text(encoding="utf-8"))["items"]
    out = []
    for s in systems:
        if s == "oracle":
            T = {it["id"]: it["oracle"] for it in its}
        else:
            with open(run / f"trace_{s}.jsonl", encoding="utf-8") as f:
                T = {(x := json.loads(line))["id"]: x.get("output") for line in f if line.strip()}
            meta = run / f"meta_{s}.json"
            guard = meta.is_file() and json.loads(meta.read_text(encoding="utf-8")).get("settings", {}).get("voice_guard")
            if guard and not is_baseline(s):                     # the run's meta: settings.voice_guard (frontend.settings)
                from frontend.common.sanitize import voice_text
                T = {i: voice_text(t) if t else t for i, t in T.items()}
        for it in its:
            raw = T.get(it["id"]) or ""
            t = tts_text(s, raw)
            if raw.strip(): out.append({"system": s, "id": it["id"], "pair": it["pair"], "text": t, "key": clip_key(it["pair"], t)})
    return out


def traced(run: Path) -> list[str]:
    """the systems with a trace in ``run``: an ablation arm spoken with ablate.sh SPEAK=1 traces only the system it speaks"""
    return sorted(f.name[len("trace_"):-len(".jsonl")] for f in run.glob("trace_*.jsonl"))


def manifest(run: Path, systems: list[str], text: str = "spoken") -> None:
    """<run>/part4/manifest.csv (one row per clip, judge.py's columns, by language then clip id) and rows.csv (system, id, pair, key);
    text="gold": the reply's gold spoken text in the text column, in <run>/part4_gold/"""
    if systems == ["traced"]: systems = traced(run)
    gold = {it["id"]: it["oracle"] for it in json.loads((run / "items.json").read_text(encoding="utf-8"))["items"]}
    tts = json.loads((run / "tts.json").read_text(encoding="utf-8"))
    voice = Path(tts["voice"]["dir"])                            # one prompt voice per language, unless a clip names its enrollee (Part 2's voice)
    rows = spoken_rows(run, systems)
    have = [r for r in rows if (run / "wav" / f"{r['key']}.wav").is_file()]
    for s in systems:
        n, k = sum(r["system"] == s for r in rows), sum(r["system"] == s for r in have)
        print(f"{s}: {k}/{n} replies have a clip" + ("" if k == n else "  !!!! missing clips (not spoken in this run?)"))
    clips, clash = {}, 0
    for r in have:
        t = r["text"] if text == "spoken" else gold[r["id"]]
        c = clips.setdefault(r["key"], {"clip_id": r["key"], "audio_path": str(run / "wav" / f"{r['key']}.wav"), "language": LANG[r["pair"]],
                                            "text": t, "reference_audio_path": tts.get("clips", {}).get(r["key"], {}).get("enroll") or str(voice / f"{LANG[r['pair']]}.wav")})
        clash += c["text"] != t                                  # one clip spoken for two replies with different gold texts
    if clash: print(f"!!!! {clash} replies share a clip with another reply of another gold text: judged against the first one's")
    for lang in sorted({c["language"] for c in clips.values()}):
        ref = voice / f"{lang}.wav"
        if not ref.is_file(): raise SystemExit(f"no reference wav {ref}")
    out = part_dir(run, text)
    out.mkdir(exist_ok=True)
    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "audio_path", "language", "text", "reference_audio_path"])
        w.writeheader()
        w.writerows(sorted(clips.values(), key=lambda c: (c["language"], c["clip_id"])))
    with open(out / "rows.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS), extrasaction="ignore")
        w.writeheader()
        w.writerows(have)
    print(f"{run.name}: {len(clips)} clips for {len(have)} replies x systems -> {out}/manifest.csv")


def load(run: Path, text: str = "spoken") -> tuple[dict, dict]:
    """({system: {criterion: {reply id: score}}}, {reply id: pair}) from part4/rows.csv joined with judge.py's scores.csv"""
    sc: dict[str, dict[str, float]] = {}
    with open(part_dir(run, text) / "scores.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = float(r["score"]) if r["score"] not in ("", None) else math.nan
            sc.setdefault(r["clip_id"], {})[r["criterion"]] = v
    out: dict[str, dict[str, dict[str, float]]] = {}
    pair: dict[str, str] = {}
    with open(part_dir(run, text) / "rows.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pair[r["id"]] = r["pair"]
            for c in CRITERIA:
                v = sc.get(r["key"], {}).get(c, math.nan)
                if not math.isnan(v): out.setdefault(r["system"], {}).setdefault(c, {})[r["id"]] = v
    return out, pair


def _ci(x: dict, key: str) -> str:
    if not x: return "-"
    m, lo, hi = appendix_a.ci(CI_SEED, key, x)
    return f"{m:.3f} ({lo:.3f} to {hi:.3f})"


def _paired(a: dict, b: dict, key: str) -> str:
    both = sorted(set(a) & set(b))
    if not both: return "-"
    m, lo, hi = appendix_a.paired_ci(CI_SEED, key, {i: a[i] for i in both}, {i: b[i] for i in both})
    return f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})"


def _mean(x: dict) -> str:
    return f"{sum(x.values()) / len(x):.3f}" if x else "-"


def _setting(run: Path) -> str:
    t = json.loads((run / "tts.json").read_text(encoding="utf-8"))
    st = t.get("settings", {})
    return f"bridge {'on' if t.get('bridge') else 'off'}, voice {Path(t['voice']['dir']).name}, TTS seed {st.get('seed', '?')}"


def table(run: Path, text: str = "spoken") -> list[str]:
    S, pair = load(run, text)
    lines = [f"## {run.name} ({_setting(run)}; judged against the {text} text)", "",
             "| system | replies | " + " | ".join(f"{c} (CI) | {c} hi-en | {c} ta-en" for c in CRITERIA) + " |",
             "|" + "---|" * (2 + 3 * len(CRITERIA))]
    for s, by in S.items():
        cells = []
        for c in CRITERIA:
            x = by.get(c, {})
            cells += [_ci(x, f"part4_{c}/{s}")] + [_mean({i: v for i, v in x.items() if pair[i] == p}) for p in LANG]
        lines.append(f"| {s} | {len(by.get(CRITERIA[0], {}))} | " + " | ".join(cells) + " |")
    if OURS in S and len(S) > 1:
        lines += ["", f"Paired, {OURS} − system (same replies, one set of draws):", "",
                  "| system | " + " | ".join(f"Δ {c} (CI)" for c in CRITERIA) + " |", "|" + "---|" * (1 + len(CRITERIA))]
        for s in S:
            if s == OURS: continue
            lines.append(f"| {s} | " + " | ".join(_paired(S[OURS].get(c, {}), S[s].get(c, {}), f"part4_{c}/{OURS}-{s}") for c in CRITERIA) + " |")
    return lines


def across(head: Path, run: Path, text: str = "spoken") -> list[str]:
    """run − headline per system (another delivery, voice or seed on the same texts; a system the headline lacks against ours
    there), and ours in the headline − the baseline in run"""
    H, _ = load(head, text)
    S, _ = load(run, text)
    lines = ["", f"### {run.name} − {head.name}, per system (paired by reply)", "",
             "| system | " + " | ".join(f"Δ {c} (CI)" for c in CRITERIA) + " |", "|" + "---|" * (1 + len(CRITERIA))]
    for s in S:
        h = s if s in H else OURS                               # an arm's own system (noplan, gold labels) against ours in the headline
        if h not in H: continue
        lines.append(f"| {s if h == s else f'{s} − {h}'} | " + " | ".join(
            _paired(S[s].get(c, {}), H[h].get(c, {}), f"part4_{c}/{s}/{run.name}-{head.name}" + (f"/{h}" if h != s else ""))
            for c in CRITERIA) + " |")
    if OURS in H and BASELINE in S:
        lines += ["", f"{OURS} in {head.name} − {BASELINE} in {run.name}: " + "; ".join(
            f"{c} {_paired(H[OURS].get(c, {}), S[BASELINE].get(c, {}), f'part4_{c}/{OURS}/{head.name}-{BASELINE}/{run.name}')}"
            for c in CRITERIA)]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("run", type=Path)
    m.add_argument("--systems", default=SYSTEMS, help="'+'-joined systems that were spoken in the run, or 'traced' (every system "
                   "with a trace there: an ablation arm's folder)")
    r = sub.add_parser("report")
    r.add_argument("runs", type=Path, nargs="+", help="the headline run first; every other run is also compared with it")
    for x in (m, r):
        x.add_argument("--text", choices=TEXTS, default="spoken", help="judge each clip against the text its voice was given "
                       "(part4/) or against the reply's gold spoken text (part4_gold/)")
    a = ap.parse_args()
    if a.cmd == "manifest":
        manifest(a.run.resolve(), a.systems.split("+"), a.text)
        return
    head, *rest = [p.resolve() for p in a.runs]
    lines = [f"# Part 4 evaluator (judge.py), CI = Appendix A, seed {CI_SEED}, against the {a.text} text", ""]
    for run in [head, *rest]:
        lines += table(run, a.text) + [""]
    for run in rest:
        lines += across(head, run, a.text)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
