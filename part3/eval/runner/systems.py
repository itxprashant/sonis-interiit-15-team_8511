"""The bench's systems, declared once. A system is a frontend under test: its name, its levels, whether it goes through TTS -> ASR by
default, its report group and whether it is the PS baseline. `frontends.py` binds each class to one of these; `config.AUDIO`,
`audio.py`, `report.py` and `results_csv.py` read the declarations instead of keeping lists of names.

    uses_tags  True: it reads the tags, so it has a "decode" level (gold tags) and an "e2e" level (the tagger's tags); False: it
               reads raw text (an LLM): "e2e" only
    audio      its e2e text is in the default AUDIO (TTS -> ASR)
    group      "final" (the system we ship: the report's first comparisons and the results CSV's `current` row),
               "baseline" (the PS baseline: the other side of those comparisons, the CSV's `baseline` row), "variant" (an ablation)
    baseline   raw text in, never sanitised or voice-guarded (Appendix C): the PS baseline's own handling
    tags       where its e2e labels come from: "tagger" (labels_tagger.json, the trained tagger; the system also has the "decode"
               level) or "rules" (labels_rules.json, tagger/rule_tagger.py; "e2e" only, its decode level would be spans@decode)

Name rules: lowercase, no "@" (the level is appended as "<name>@<level>") and no "+" (it joins stages in STAGES and systems in AUDIO).
Adding one: declare it here, bind it to a class in `frontends.py`, add it to `FRONTENDS`.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class System:
    name: str
    uses_tags: bool = True
    audio: bool = False
    group: str = "variant"
    baseline: bool = False
    tags: str = "tagger"

    def levels(self):
        return ("decode", "e2e") if self.uses_tags and self.tags == "tagger" else ("e2e",)


SPANS = System("spans", audio=True, group="final")
SPANS_NOPLAN = System("spans_noplan")
RULES = System("rules", tags="rules")                                   # the rules-only control (A5): rule tags -> the same frontend
BASELINE = System("baseline", uses_tags=False, audio=True, group="baseline", baseline=True)   # Appendix C exact: the completion unchanged
BASELINE_CLEAN = System("baseline_clean", uses_tags=False, baseline=True)                     # the same completions, talk around the reply cut

SYSTEMS = (SPANS, SPANS_NOPLAN, RULES, BASELINE, BASELINE_CLEAN)
BY_NAME = {s.name: s for s in SYSTEMS}
FINAL = next(s for s in SYSTEMS if s.group == "final")
PS_BASELINE = next(s for s in SYSTEMS if s.group == "baseline")
FINAL_E2E, FINAL_DECODE, BASELINE_E2E = f"{FINAL.name}@e2e", f"{FINAL.name}@decode", f"{PS_BASELINE.name}@e2e"
RESULTS_ROWS = {BASELINE_E2E: "baseline", FINAL_E2E: "current", FINAL_DECODE: "control_gold_tags", "oracle": "control_gold_text"}   # results CSV: system -> its row label


def default_audio():
    """the texts that go to TTS by default: each audio system at e2e, then the gold text (`oracle`, the TTS + ASR error alone)"""
    return [f"{s.name}@e2e" for s in SYSTEMS if s.audio] + ["oracle"]


def is_baseline(system):
    """'<name>@<level>' (or a control such as 'oracle') is the PS baseline: its text goes to the voice unchanged"""
    s = BY_NAME.get(system.split("@")[0])
    return bool(s and s.baseline)
