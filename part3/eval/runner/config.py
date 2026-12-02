"""Every knob of the holy bench, read once from the environment. Paths of models and envs live in jobs/holy.sh."""
from __future__ import annotations

import os
from pathlib import Path

from shared.paths import outputs_for

from .systems import default_audio

OUT = Path(os.environ.get("OUT_DIR") or outputs_for("holy") / "run")      # one run = one folder; stages resume inside it
WAV = OUT / "wav"
SET = os.environ.get("SET", "clean")                  # eval/data/<SET>/final.jsonl: clean | handwritten
SPLIT = os.environ.get("SPLIT", "test")               # test | validation | all (handwritten has no split)
N_ITEMS = int(os.environ.get("N_ITEMS", "0"))         # smoke: first N replies per pair x slice (0 = all)
SANITIZE = os.environ.get("SANITIZE", "1") == "1"     # default ON (29 Nov): the tagger and every e2e frontend read frontend.common.sanitize(text); SANITIZE=0 for the ablation row. The baseline and decode keep the raw reply (Appendix C; eval/experiments/input_robustness)
VOICE_GUARD = os.environ.get("VOICE_GUARD") == "1"    # our systems' texts lose format residue (emoji, list marks) before TTS: frontend.common.sanitize.voice_text; never the baseline
FAKE = os.environ.get("FAKE") == "1"                  # no models: gold tags, identity xlit, echo LLM, silent TTS, ASR = text
TTS_VOICE = os.environ.get("TTS_VOICE", "part2_frozen")   # part2_frozen (default) = Part 2's submitted inference (part2/scripts/run_inference.sh --system final, P2_REPO; the end-term outputs' voice; audio._tts_part2_frozen; speakers: Part 2's dev enrollees when P2C is set, else the shipped reference voices REF_DIR); part2 = Part 2's final system from its development folder (P2C, P2_PY, P2_W: not shipped; their long_generate, our bridge off); omnivoice = base OmniVoice with VOICE_DIR / REF_DIR and our bridge
P2_SYSTEM = os.environ.get("P2_SYSTEM", "P_G_beta075_g_lf")   # TTS_VOICE=part2: the system in Part 2's train/pilots/systems_pilot.json (their final one)
BRIDGE = TTS_VOICE == "omnivoice" and os.environ.get("RIME_BRIDGE", "1").strip().lower() not in ("0", "off", "false", "no", "")   # TTS_VOICE=omnivoice: through frontend.bridge.speak (RIME_BRIDGE=0 = one plain generate per clip); always off with Part 2's system, whose long_generate cuts long texts itself; a run keeps one setting, so use another OUT_DIR
STRICT = os.environ.get("STRICT") == "1"              # any failed clip / transcript / render is fatal
JUDGE_VERSION = os.environ.get("JUDGE_VERSION", "v1")  # the LLM judge's prompts: v1 (default, unchanged) | v2 (eval/scoring/llm_judge.py _V2_EDITS)
REVIEWED = os.environ.get("REVIEWED") == "1"          # score with the reading conventions plus the readings found by hand (eval/experiments/scorer_audit)
GOLD = os.environ.get("GOLD", "v14")                      # the decode level's gold tags: v14 (eval set tags + gold spans, data.gold_labels) | v7 (eval/data/labels_v7, as the final tagger gives them) | v7n (eval/data/labels_v7n: v7 + NAME = any proper noun); a run keeps one setting
TAGGER_DIR = os.environ.get("TAGGER_DIR", "")         # the tagger: a final_v7 checkpoint or its export (the jobs' default: the shipped weights/tagger_lora_large/tagger_lora_large.pt); an m_ind run folder or an ensemble .json: research options, weights not shipped
ENCODER = os.environ.get("ENCODER") or None           # the tagger's MuRIL encoder folder
MLM = os.environ.get("MLM") or os.environ.get("MURIL_DIR") or ENCODER   # the reranker's MLM: MuRIL-base (MURIL_DIR), not the tagger's MuRIL-large encoder
FB_LLM = os.environ.get("FB_LLM", "")                 # the fallback LLM folder (Gemma 4 E4B): `run` stages with RIME_FALLBACK on read it

# Levels (README "Nomenclature"): decode = the frontend gets the gold tags; e2e = it gets the tagger's tags.
# The audio level "<frontend>@oracle" is the e2e text through TTS -> ASR; "oracle" alone is the gold text through it.
AUDIO = os.environ.get("AUDIO", "+".join(default_audio())).split("+")   # texts that go to TTS
ASRS = {"core": ["native"], "flex": ["native", "mixed"], "whisper": ["text"], "whisper_v3": ["text"]}          # ASR name -> its output modes
PRIMARY_ASR = os.environ.get("PRIMARY_ASR", "core_native")                             # the view the summary reports
SKIP = [x for x in os.environ.get("SKIP", "").split(",") if x]      # frontends left out of the score tables (their code and traces stay); SKIP= to report all
LANG = {"hi-en": "hi", "ta-en": "ta"}
FACT_CLASSES = ("MONEY", "DATETIME", "PHONE", "ID", "EMAIL", "RANGE")
OTHER_KINDS = ("CARDINAL", "ORDINAL", "FRACTION", "MEASURE", "LETTERS", "ABBREVIATION", "ID", "PLAIN")

BASELINE_MODEL = os.environ.get("LLM_MODEL", "sarvam-m")   # vLLM --served-model-name; part of the LLM cache key
LLM_URL = os.environ.get("LLM_URL", "")
LLM_WORKERS = int(os.environ.get("LLM_WORKERS", "32"))
TTS_SEED = int(os.environ.get("TTS_SEED", "4"))       # the seed behind every clip's torch seed (_clip_seed); another value = the TTS seed-spread run (own OUT_DIR)
VOICE_DIR = os.environ.get("VOICE_DIR", "")           # TTS_VOICE=omnivoice: a ready voice prompt: hi.wav hi.txt ta.wav ta.txt (default: REF_DIR/ref_<lang>.{wav,txt}); a run keeps one voice
VOICE_ENROLL = os.environ.get("VOICE_ENROLL", "")     # TTS_VOICE=omnivoice: real recordings {hi,ta}.wav of the speaker, what stage sv compares against (default: the prompt wav; with Part 2's system: each clip's enrollee)
CI_SEED = int(os.environ.get("CI_SEED", "4"))         # the seed of every Appendix A bootstrap CI (4 on dev runs; the published one on the locked outputs)


def need(name: str, value: str) -> str:
    """``value`` of the required setting ``name`` (empty is an error unless FAKE)"""
    if not value and not FAKE:
        raise SystemExit(f"set {name} (see eval/RUNBOOK.md)")
    return value


def env_path(name: str) -> str:
    return need(name, os.environ.get(name, ""))
