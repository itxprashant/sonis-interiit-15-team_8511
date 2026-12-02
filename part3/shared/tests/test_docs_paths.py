"""Every repo path named in backticks in the current docs must exist, so the docs cannot drift from the layout. Current docs are
`docs/*.md`, `docs/components/`, `docs/cluster/` and the READMEs in CURRENT. History (LOGBOOK, `docs/archive/`, reports, plans,
research, reference) is not checked: it describes the layout of its day."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOP = ("shared", "tagger", "frontend", "eval", "dataset_generation", "docs")
GENERATED = ("dataset_generation/data/tagging_pool", "dataset_generation/data/retrieval_research/out", "dataset_generation/data/gemma_labels/out", "eval/out", "tagger/experiments/tagger_bakeoff/exp.")
CURRENT = ["AGENTS.md", "README.md", "eval/RUNBOOK.md", "eval/data/README.md", "eval/runner/README.md", "eval/generator/README.md",
           "frontend/README.md", "tagger/README.md", "shared/README.md", "dataset_generation/README.md"]
HISTORY = {"LOGBOOK.md"}
BRANCHES = {"docs/audit"}       # git branch names the docs cite (where removed code lives), not paths
LOCAL = {"docs/release/banned_terms.txt"}   # gitignored on purpose, kept on each machine (it names what the scrub hides)
CURRENT_DIRS = ("docs", "docs/components", "docs/cluster")


def docs():
    out = [ROOT / p for p in CURRENT]
    out += [p for d in CURRENT_DIRS for p in sorted((ROOT / d).glob("*.md")) if p.name not in HISTORY]
    return [p for p in out if p.exists()]


def named_paths(text):
    for span in re.findall(r"`([^`\n]+)`", text):
        for tok in span.split():
            tok = tok.strip(",.;:()[]\"'").rstrip("/")
            if re.match(rf"^({'|'.join(TOP)})/[\w./-]+$", tok) and not re.search(r"[*<>{}|$=]|\.\.\.", tok): yield tok


def test_paths_named_in_current_docs_exist():
    missing = []
    for doc in docs():
        for tok in set(named_paths(doc.read_text(encoding="utf-8"))):
            if tok.startswith(GENERATED) or tok in BRANCHES or tok in LOCAL: continue
            if tok.startswith("docs/reference") and not (ROOT / "docs/reference").exists(): continue   # code.zip leaves the organisers' documents out
            if not (ROOT / tok).exists(): missing.append(f"{doc.relative_to(ROOT)}: {tok}")
    assert not missing, "\n".join(sorted(missing))


OLD_NAMES = (r"frontend_pipeline", r"\beval_set\b(?!\.v13|\.jsonl)", r"\bnormaliser[/.]", r"\beval_v2\b", r"scorer_val", r"text_e2e", r"audio_bench", r"\bp3lib/")


def test_current_docs_do_not_use_removed_names():
    """docs/archive/README.md maps old names to new ones; nothing else current should still say them"""
    hits = [f"{d.relative_to(ROOT)}: {n}" for d in docs() for n in OLD_NAMES if re.search(n, d.read_text(encoding="utf-8"))]
    assert not hits, "\n".join(hits)
