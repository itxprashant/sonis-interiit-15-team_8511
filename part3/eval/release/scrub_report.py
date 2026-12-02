"""Count banned terms in the code.zip subset, per term and per file.

    python -m eval.release.scrub_report [--ref HEAD] [--top 30] [--all]

Reads docs/release/banned_terms.txt (local, gitignored) and eval/release/subset.txt; --all scans every tracked file at
the ref instead of the subset. A path hit counts as line 0.
"""
from __future__ import annotations

import argparse
import subprocess
from collections import Counter

from eval.release.build_code_zip import ROOT, files_at
from eval.release.tests.test_scrub import BANNED, banned_terms, scrub_hits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--top", type=int, default=30, help="files to show")
    ap.add_argument("--all", action="store_true", help="every tracked file at the ref, not only the zip subset")
    a = ap.parse_args(argv)
    if not BANNED.exists():
        raise SystemExit(f"no term list at {BANNED.relative_to(ROOT)} (gitignored: keep a local copy)")
    if a.all:
        out = subprocess.run(["git", "ls-tree", "-r", "--name-only", a.ref], cwd=ROOT, capture_output=True, text=True, check=True)
        files = [f for f in out.stdout.splitlines() if (ROOT / f).is_file()]
    else:
        files = files_at(a.ref)
    hits = scrub_hits(files, banned_terms())
    by_term = Counter(t for _, _, t in hits)
    by_file = Counter(f for f, _, _ in hits)
    print(f"{len(files)} files, {len(hits)} hits in {len(by_file)} files")
    print("\nper term")
    for t, n in by_term.most_common():
        print(f"{n:7d}  {t}")
    print("\nper file")
    for f, n in by_file.most_common(a.top):
        print(f"{n:7d}  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
