"""The "code:" line of pronunciation/freeze.txt and of its generator (no models, no network). Judges see only the team
repository, so the record points to the commit named at the top of the team freeze.txt and keeps the development commit
as provenance; freeze --check reads the checkpoint hashes only."""
import re
from pathlib import Path

from pronunciation import freeze

PREFIX = ("code: the commit named at the top of the team freeze.txt (part4/ is exported from the Part 4 development "
          "repository; pronunciation code unchanged since development commit ")
RECORD = Path(freeze.__file__).resolve().parent / "freeze.txt"


def test_record_names_the_team_freeze():
    line = RECORD.read_text(encoding="utf-8").splitlines()[1]
    assert re.fullmatch(re.escape(PREFIX) + r"[0-9a-f]{40}\)", line)


def test_generator_writes_the_same_wording():
    line = freeze.code_line()
    assert line.startswith(PREFIX)
    assert re.fullmatch(r"([0-9a-f]{40}|unknown \(no git repository found\))\)( \(\+ uncommitted changes to the "
                        r"pronunciation code at freeze time\))?", line[len(PREFIX):])
