"""Import direction (docs/architecture.md): shared <- tagger, frontend, dataset_generation <- eval. Runtime code only: tests/ and
experiments/ folders may import anything (experiments are never imported back by a component: checked here too)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOPS = ("shared", "tagger", "frontend", "dataset_generation", "eval")
ALLOWED = {"shared": set(), "tagger": {"shared"}, "frontend": {"shared", "tagger"}, "dataset_generation": {"shared", "frontend"},
           "eval": {"shared", "frontend", "tagger", "dataset_generation"}}
DATA_SCRIPTS = {"tagger": {"frontend"}}            # scripts under <component>/data/ may use frontend.common.reading to build data


def runtime_files():
    for top in TOPS:
        for p in (ROOT / top).rglob("*.py"):
            rel = p.relative_to(ROOT).parts
            if "experiments" in rel or "tests" in rel or p.name.startswith("test_") or "__pycache__" in rel or "third_party" in rel: continue
            yield top, p


def imports(path):
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            for a in n.names: yield a.name
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module: yield n.module


def test_components_import_only_downwards():
    bad = []
    for top, p in runtime_files():
        allowed = ALLOWED[top] | (DATA_SCRIPTS.get(top, set()) if "data" in p.relative_to(ROOT).parts else set())
        for m in imports(p):
            root = m.split(".")[0]
            if root in TOPS and root != top and root not in allowed: bad.append(f"{p.relative_to(ROOT)} imports {m}")
    assert not bad, "\n".join(bad)


def test_nothing_imports_an_experiments_folder():
    bad = [f"{p.relative_to(ROOT)} imports {m}" for _, p in runtime_files() for m in imports(p) if ".experiments" in m]
    assert not bad, "\n".join(bad)


def test_regex_package_name_does_not_shadow_pypi_regex():
    """never name a folder after a PyPI package: a folder named regex would shadow the package transformers needs"""
    import pytest
    regex = pytest.importorskip("regex")                 # present wherever transformers is
    assert "site-packages" in regex.__file__ or "dist-packages" in regex.__file__
    assert not (ROOT / "frontend" / "regex").exists()


def test_span_frontend_does_not_load_the_legacy_rulebook():
    """the span frontend (pipeline, render) reads the renderer's rule book only: importing it loads neither the legacy
    languages registry (which builds the whole legacy Starlark rulebook at import) nor the legacy rulebook package. A fresh
    interpreter, since other tests import both."""
    import os
    import subprocess
    import sys
    code = ("import sys, frontend.renderer.pipeline, frontend.renderer.render; "
            "print(sorted(m for m in sys.modules if m.startswith(('frontend.common.reading.languages', 'frontend.common.reading.rulebook'))))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_frontend_common_does_not_import_the_layers_above_it():
    """frontend/common is the bottom of the frontend: the renderer, the planner and the fallback build on it, never the
    reverse. The language lookups of frontend.common.scripts read the renderer's rule book through the provider that
    frontend/__init__.py sets, not by import."""
    above = ("renderer", "planner", "fallback")
    bad = []
    for _, p in runtime_files():
        if p.relative_to(ROOT).parts[:2] != ("frontend", "common"): continue
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                names = [n.module] + [f"{n.module}.{a.name}" for a in n.names]
            else:
                continue
            bad += [f"{p.relative_to(ROOT)} imports {m}" for m in names if m.split(".")[:2] in (["frontend", a] for a in above)]
    assert not bad, "\n".join(bad)


def test_frontend_common_reads_the_rule_book_through_the_provider():
    """frontend/__init__.py hands frontend.common.scripts the renderer's rule book lazily: importing scripts loads no renderer
    module; the first rule-book lookup does. A fresh interpreter, since other tests import the renderer."""
    import os
    import subprocess
    import sys
    code = ("import sys; from frontend.common import scripts; "
            "before = sorted(m for m in sys.modules if m.startswith('frontend.renderer')); marks = scripts.sentence_marks(); "
            "print(before, '.' in marks, 'frontend.renderer.engine' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert out.stdout.strip() == "[] True True", out.stdout + out.stderr
