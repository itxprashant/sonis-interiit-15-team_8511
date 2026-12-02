"""Secondary checks on a pulled run: what the ASR heard, how glued endings came out, how questions end, long replies.

Used by ``measure``. Every number here is a diagnostic: a transcript and a pitch track are not listeners.
"""
from __future__ import annotations

import statistics

import numpy as np

from eval.experiments.prosody_research import transcript as T

CODES = ("ID", "PHONE")


def facts_of(run, case_id: str) -> list[dict]:
    """A case's facts; a medium or over-length message gets the facts of the single replies it is made of."""
    case = run.cases[case_id]
    if case["facts"] or case["kind"] in ("fact", "control"):
        return case["facts"]
    out = []
    for other in run.cases.values():
        if other["kind"] == "fact" and other["raw"] in case["raw"]:
            out.extend(other["facts"])
    return out


def ending_on_code(case: dict, chars: str) -> bool:
    """Does the text glue a case ending onto this spelled code (``TN 09 BX 4521-க்கு``)? Then its last symbol is
    rightly heard with the ending on it."""
    name = {n: sym for sym, names in T.DIGITS.items() for n in names}
    for g in case.get("groups", []):
        spelled = "".join(name.get(w.lower(), w.lower()) for w in g["words"])
        if spelled == chars.lower() and any(b["glued"] and b["left"] == g["tokens"][-1] for b in case["boundaries"]):
            return True
    return False


def asr_rows(run) -> list[dict]:
    """One row per reply clip with a transcript: facts heard, spelled codes, native words, glued endings."""
    from eval.runner.score import Judge
    judge, rows = Judge(), []
    for rid, req in run.requests.items():
        src = run.source(rid)
        if req["kind"] != "reply" or src not in run.asr:
            continue
        case, heard = run.cases[req["case"]], run.asr[src]["text"]
        facts = facts_of(run, req["case"])
        said = [bool(judge.heard(f, heard) or judge.value(f, heard, digits=True)) for f in facts]
        codes = [T.code_heard(f["value"]["chars"], heard, ending=ending_on_code(case, f["value"]["chars"])) for f in facts if f["cls"] in CODES]
        split = [c["exact"] or T.code_heard(f["value"]["chars"], heard, ending=ending_on_code(case, f["value"]["chars"]), split=True)["exact"]
                 for c, f in zip(codes, [f for f in facts if f["cls"] in CODES])]
        glued = [b["right"] for b in case["boundaries"] if b["glued"]]
        recall = T.native_recall(case["words"], heard)
        content = T.omitted_content(case["words"], glued, recall)
        ends = T.endings(case["words"], glued, heard)
        rows.append({
            "id": rid, "clip": src, "duplicate": src != rid, "case": req["case"], "kind": case["kind"], "arm": req["arm"], "voice": req["voice"], "rep": req["rep"],
            "transcript": heard, "facts": len(facts), "facts_heard": sum(said), "facts_missed": [f["surface"] for f, ok in zip(facts, said) if not ok],
            "codes": len(codes), "codes_exact": sum(c["exact"] for c in codes), "code_distance": sum(c["distance"] for c in codes),
            "codes_split": sum(split), "codes_judged": sum(ok for f, ok in zip(facts, said) if f["cls"] in CODES),
            "native_expected": recall["expected"], "native_found": recall["found"], "dropped_phrases": len(content["runs"]),
            "dropped_phrase_words": sum(len(r) for r in content["runs"]), "dropped_words": len(content["singles"]),
            "repeated_words": len(recall["repeated"]), "dropped": " | ".join(" ".join(r) for r in content["runs"]),
            "endings": len(ends), "endings_fused": sum(e["form"] == "fused" for e in ends), "endings_separate": sum(e["form"] == "separate" for e in ends),
            "endings_absent": sum(e["form"] == "absent" for e in ends),
            "ending_forms": " ".join(f"{e['ending']}:{e['form']}" + (f"({e.get('heard', '')})" if e["form"] != "fused" else "") for e in ends)})
    return rows


def f0_rows(run, variant: str) -> list[dict]:
    """Per clip with a pitch track: pitch of the last voiced 400 ms against the clip median (semitones), and its slope."""
    rows = []
    for rid, req in run.requests.items():
        src = run.source(rid)
        if req["kind"] != "reply" or src not in run.f0 or src not in run.align:
            continue
        track = np.array([np.nan if x is None else x for x in run.f0[src]["f0"]], dtype=float)
        times = run.align[src][variant]["times"]
        if not np.isfinite(track).any() or any(t is None for t in times):
            continue
        hop, median = run.f0[src]["hop_s"], float(np.nanmedian(track))
        st = 12 * np.log2(track / median)
        end = times[-1][1]
        a, b = max(0, int((end - 0.4) / hop)), min(len(st), int(end / hop) + 8)
        tail = st[a:b]
        voiced = np.flatnonzero(np.isfinite(tail))
        if voiced.size < 6:
            continue
        x, y = voiced * hop, tail[voiced]
        slope = float(np.polyfit(x, y, 1)[0])
        third = max(2, voiced.size // 3)
        rows.append({"id": rid, "clip": src, "duplicate": src != rid, "case": req["case"], "final": run.cases[req["case"]]["final"], "arm": req["arm"],
                         "voice": req["voice"], "rep": req["rep"], "median_hz": round(median, 1),
                         "range_st": round(float(np.nanpercentile(st, 95) - np.nanpercentile(st, 5)), 2), "final_st": round(float(y.mean()), 2),
                         "final_end_st": round(float(y[-third:].mean()), 2), "final_slope_st_per_s": round(slope, 1),
                         "last_word": run.cases[req["case"]]["words"][-1]})
    return rows


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.fmean(vals) if vals else float("nan")


def tables(run, asr, f0, clips) -> str:
    """Markdown: facts heard and endings by arm, long replies, question endings."""
    lines = []
    for voice in sorted({r["voice"] for r in asr}):
        lines += [f"## {voice}: what the ASR heard (secondary; all repeats; identical clips counted once)", "",
                  "| arm | clips | facts heard | codes exact | code edit distance | dropped phrases | repeated words | endings fused / separate / absent |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in sorted({r["arm"] for r in asr if r["voice"] == voice}):
            rs = [r for r in asr if r["voice"] == voice and r["arm"] == arm and not r["duplicate"] and r["kind"] in ("fact", "control")]
            if not rs:
                continue
            lines.append(f"| {arm} | {len(rs)} | {sum(r['facts_heard'] for r in rs)}/{sum(r['facts'] for r in rs)} | "
                         f"{sum(r['codes_exact'] for r in rs)}/{sum(r['codes'] for r in rs)} | {sum(r['code_distance'] for r in rs)} | "
                         f"{sum(r['dropped_phrases'] for r in rs)} | {sum(r['repeated_words'] for r in rs)} | "
                         f"{sum(r['endings_fused'] for r in rs)} / {sum(r['endings_separate'] for r in rs)} / {sum(r['endings_absent'] for r in rs)} |")
        long_rows = [r for r in asr if r["voice"] == voice and r["kind"] in ("medium", "long") and not r["duplicate"]]
        if long_rows:
            by_clip = {c["id"]: c for c in clips}
            lines += ["", f"### {voice}: longer replies (per clip)", "",
                      "| reply | arm | repeat | seconds | pieces | facts heard | native words found | dropped phrases | repeated words | what was dropped |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
            for r in sorted(long_rows, key=lambda r: (r["case"], r["arm"], r["rep"])):
                c = by_clip.get(r["id"], {})
                lines.append(f"| {r['case']} | {r['arm']} | {r['rep']} | {c.get('seconds', float('nan')):.1f} | {c.get('pieces', '')} | "
                             f"{r['facts_heard']}/{r['facts']} | {r['native_found']}/{r['native_expected']} | {r['dropped_phrases']} | "
                             f"{r['repeated_words']} | {r['dropped'][:90]} |")
        lines.append("")
    if f0:
        lines += ["## How replies end (pitch of the last voiced 400 ms against the clip median, semitones; arm A, all repeats)", "",
                  "| voice | reply | last word | ending | clips | final pitch | very end | slope (st/s) | whole-clip range (st) |", "|---|---|---|---|---:|---:|---:|---:|---:|"]
        for voice in sorted({r["voice"] for r in f0}):
            for case in sorted({r["case"] for r in f0 if r["voice"] == voice}):
                rs = [r for r in f0 if r["voice"] == voice and r["case"] == case and r["arm"] == "A"]
                if rs:
                    lines.append(f"| {voice} | {case} | {rs[0]['last_word']} | {rs[0]['final']} | {len(rs)} | {mean(rs, 'final_st'):+.1f} | "
                                 f"{mean(rs, 'final_end_st'):+.1f} | {mean(rs, 'final_slope_st_per_s'):+.1f} | {mean(rs, 'range_st'):.1f} |")
        lines.append("")
    return "\n".join(lines) + "\n"
