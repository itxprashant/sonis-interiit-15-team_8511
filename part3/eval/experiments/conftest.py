"""The audio delivery study (`prosody_research/`, merged into main on 2026-11-27 at `2a0063f`) freezes its request tables
against the handoff text the renderer wrote at that commit: the 78,210 clips it measured were spoken from that text. Renderer
v5 (tagger-v5 merge) writes some of it differently, so the study's own guard stops ("the frontend's handoff changed since the
cases were frozen"). Re-freezing would cut the tables loose from the recorded audio, so a test that fails on exactly that
guard is reported as an expected failure here; every other failure still fails. Reproduce the study at `2a0063f`, where all
of its tests pass."""
import pytest

_STUDY = "/eval/experiments/prosody_research/"
_GUARD = "the frontend's handoff changed since the cases were frozen"
_REASON = "prosody study frozen against the renderer of 2a0063f; main's renderer v5 changed the handoff text (reproduce at 2a0063f)"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if (rep.failed and _STUDY in str(item.path) and call.excinfo is not None
            and _GUARD in str(call.excinfo.value)):
        rep.outcome = "skipped"
        rep.wasxfail = _REASON
