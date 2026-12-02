"""Released Part 4 inputs -> one pooled manifest for scoring/run_part4.py, our own team's clips left out.

    python -m scoring.pool_manifests --inputs <released>/part4 --own_team <our team id> \\
        --out scratch/part4/manifest.csv [--report scratch/part4/pool_report.json] [--team_id T]

What the problem statement fixes:
  Part 4 is evaluated on "the labeled clips of other teams in Hindi and Tamil" (final evaluation items);
  "Pooled items never include your own contributions"; "The ID of a pooled item is team_id/item_id" (Appendix A).
  Input columns: clip_id, audio_path, language, text, reference_audio_path, target_word, contrast; "All required audio,
  including speaker-reference audio, goes in inputs/".

--inputs, one of:
  - a folder with one folder per team: <inputs>/<team_id>/[part4/][inputs/]manifest.csv (team id = folder name);
  - one team's set (<dir>/[inputs/]manifest.csv) with --team_id T;
  - one table that is already pooled, with a team_id column.
  In a team folder the manifest is the CSV that has clip_id and audio_path columns (inputs/manifest.csv first when there
  are several). Nothing under a folder named answers/ is read. A folder with no such CSV (another part) is skipped.

Output: the PS input columns, clip_id = team_id/clip_id (left as is when it already starts with "team_id/"), audio and
reference paths rewritten relative to the folder of --out (resolved against the team's manifest folder, then its parent),
teams in UTF-8 order of their ids and each team's rows in its own order. A clip whose audio file is missing is KEPT (each
released clip needs one output row; the scorers give it the documented neutral fallback) and listed in the report.
Exit 1 when no clip is left, a pooled clip_id repeats, or a manifest lacks clip_id, audio_path or language.
The report (printed, and --report) lists the teams found, clips per team and language, whether our own team was in the
release and how many of its clips were left out, and every missing file.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

COLUMNS = ["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"]
REQUIRED = ("clip_id", "audio_path", "language")
LANGS = {"hindi", "tamil", "hi", "ta", "हिन्दी", "हिंदी", "தமிழ்"}
SUBDIRS = ("part4", "part_4", "Part4", "Part_4", "part-4")


def utf8_key(s: str) -> bytes:
    return s.encode("utf-8")


def read_table(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        names = [(c or "").strip().lower() for c in (r.fieldnames or [])]
        rows = [{(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if k is not None} for row in r]
    return names, rows


def is_manifest(path: Path) -> bool:
    try:
        names, _ = read_table(path)
    except (OSError, UnicodeDecodeError, csv.Error):
        return False
    return "clip_id" in names and "audio_path" in names


def find_manifest(folder: Path) -> Path | None:
    """The manifest CSV of one team's set (never under answers/)."""
    for sub in ("", *SUBDIRS):
        for name in ("inputs/manifest.csv", "manifest.csv"):
            p = folder / sub / name if sub else folder / name
            if p.is_file() and is_manifest(p):
                return p
    found = sorted((p for p in folder.rglob("*.csv")
                    if "answers" not in {q.lower() for q in p.relative_to(folder).parts[:-1]} and is_manifest(p)),
                   key=lambda p: (len(p.relative_to(folder).parts), str(p)))
    if len(found) > 1:
        raise SystemExit(f"{folder}: several manifest CSVs ({', '.join(str(p.relative_to(folder)) for p in found[:4])}); "
                         "keep one, or pass that team's folder with --team_id")
    return found[0] if found else None


def find_sets(inputs: Path, team_id: str | None) -> list[tuple[str, Path]]:
    if team_id:
        m = inputs if inputs.is_file() else find_manifest(inputs)
        if m is None:
            raise SystemExit(f"{inputs}: no manifest CSV with clip_id and audio_path")
        return [(team_id, m)]
    if find_manifest_top(inputs):
        raise SystemExit(f"{inputs} looks like ONE team's set (it has its own manifest); pass --team_id <that team's id>")
    sets = []
    for d in sorted((p for p in inputs.iterdir() if p.is_dir() and p.name.lower() != "answers"), key=lambda p: utf8_key(p.name)):
        m = find_manifest(d)
        if m is not None:
            sets.append((d.name, m))
    if not sets:
        raise SystemExit(f"{inputs}: no team folder with a Part 4 manifest")
    return sets


def find_manifest_top(folder: Path) -> bool:
    return any((folder / n).is_file() and is_manifest(folder / n) for n in ("manifest.csv", "inputs/manifest.csv"))


def locate(value: str, manifest: Path) -> Path | None:
    if not value:
        return None
    p = Path(value)
    if p.is_absolute():
        return p if p.exists() else None
    for base in (manifest.parent, manifest.parent.parent):
        if (base / p).exists():
            return base / p
    return None


def rel_to(p: Path, folder: Path) -> str:
    return Path(os.path.relpath(p.resolve(), folder.resolve())).as_posix()


def pool(inputs: Path, own_team: str, out: Path, team_id: str | None = None) -> tuple[list[dict], dict]:
    own = str(own_team).strip()
    out_dir = out.parent
    if inputs.is_file() and not team_id:
        names, rows = read_table(inputs)
        if "team_id" not in names:
            raise SystemExit(f"{inputs}: a single table needs a team_id column (or pass --team_id)")
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(r["team_id"], []).append(r)
        sets = [(t, inputs, groups[t]) for t in sorted(groups, key=utf8_key)]
    else:
        sets = [(t, m, read_table(m)[1]) for t, m in find_sets(inputs, team_id)]

    report = {"inputs": rel_to(inputs, out_dir), "own_team": own, "own_team_in_release": False, "own_clips_left_out": 0,
              "teams": {}, "missing_audio": [], "missing_reference": [], "warnings": []}
    pooled, seen = [], set()
    for team, manifest, rows in sets:
        names = set(rows[0]) if rows else set(read_table(manifest)[0])
        lacking = [c for c in REQUIRED if c not in names]
        if lacking:
            raise SystemExit(f"{manifest}: no {', '.join(lacking)} column")
        if team.strip() == own:
            report["own_team_in_release"] = True
            report["own_clips_left_out"] += len(rows)
            continue
        info = report["teams"].setdefault(team, {"manifest": rel_to(manifest, out_dir), "clips": 0, "by_language": {}})
        for r in rows:
            cid = r.get("clip_id", "")
            if not cid:
                raise SystemExit(f"{manifest}: a row without clip_id")
            pid = cid if cid.startswith(f"{team}/") else f"{team}/{cid}"
            if pid in seen:
                raise SystemExit(f"pooled clip_id {pid} appears twice")
            seen.add(pid)
            row = {c: r.get(c, "") for c in COLUMNS}
            row["clip_id"] = pid
            audio = locate(row["audio_path"], manifest)
            if audio is None:
                report["missing_audio"].append(pid)
                audio = manifest.parent / row["audio_path"] if row["audio_path"] else None
            row["audio_path"] = rel_to(audio, out_dir) if audio is not None else ""
            if row["reference_audio_path"]:
                ref = locate(row["reference_audio_path"], manifest)
                if ref is None:
                    report["missing_reference"].append(pid)
                    ref = manifest.parent / row["reference_audio_path"]
                row["reference_audio_path"] = rel_to(ref, out_dir)
            lang = row["language"]
            if lang.lower() not in LANGS:
                report["warnings"].append(f"{pid}: language {lang!r} is neither Hindi nor Tamil")
            info["clips"] += 1
            info["by_language"][lang] = info["by_language"].get(lang, 0) + 1
            pooled.append(row)
    if not pooled:
        raise SystemExit("no clip left after leaving out our own team")
    report["clips"] = len(pooled)
    return pooled, report


def write_manifest(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, required=True, help="released Part 4 inputs (see above)")
    ap.add_argument("--own_team", required=True, help="our team id, as the released folders spell it: its clips are left out")
    ap.add_argument("--out", type=Path, required=True, help="the pooled manifest to write")
    ap.add_argument("--team_id", default=None, help="--inputs is ONE team's set: its team id")
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args(argv)
    rows, report = pool(a.inputs, a.own_team, a.out, a.team_id)
    write_manifest(rows, a.out)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"[pool_manifests] {len(rows)} clips of {len(report['teams'])} teams -> {a.out}"
          + (f"; our team {report['own_team']}: {report['own_clips_left_out']} clips left out" if report["own_team_in_release"]
             else f"; our team {report['own_team']} is not in the release (check the spelling of the team ids above)"))
    for k in ("missing_audio", "missing_reference"):
        if report[k]:
            print(f"WARNING: {len(report[k])} clips with {k.replace('_', ' ')} (kept; they get the neutral fallback): "
                  + ", ".join(report[k][:5]) + (" ..." if len(report[k]) > 5 else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
