"""Every environment switch of the frontend, in one frozen record.

    from frontend import settings
    cfg = settings.current()           # RenderConfig of the environment as it is now
    cfg.attrs, cfg.fallback, ...
    cfg.as_meta()                      # {"attrs": True, ...}: what the bench writes into a run's meta

``current()`` parses the variables once and again only when one of them changed (``monkeypatch.setenv`` in a test, an
experiment that sets an arm); a constructor argument (``SpanFrontend(attrs=...)``, ``build_frontend(fallback=...)``) still wins
over the environment.

| field | env | default | meaning |
|---|---|---|---|
| attrs | `RIME_ATTRS` | on | the tagger's context values (attributes) reach the renderer; `0` drops them |
| plain_short | `RIME_PLAIN_SHORT` | on | a short form the tagger left plain is expanded; `0` = off |
| source_reader | `RIME_SOURCE_READER` | off | `1`: a MONEY span with native words is read literally (opt-in) |
| bridge | `RIME_BRIDGE` | on | the voice bridge; `frontend/bridge` reads this variable itself (its merge contract), the field only reports it |
| fallback | `RIME_FALLBACK` | on | `on` / `off`: the parse-only E4B fallback |
| xlit | `RIME_XLIT` | rerank | `rerank`: IndicXlit candidates reranked by MuRIL; `top1`: IndicXlit's first candidate, no MuRIL loaded; `none`: no transliteration model, Hindi / Tamil words and names stay Roman; `head` (2 Dec; a research option, weights not shipped: set `$SPELL_HEAD` yourself): IndicXlit candidates ranked by the spelling adapter on a view of the shared MuRIL-large (`frontend/common/spell_head.py`); `freq` (2 Dec; the jobs' setting): IndicXlit top-16 -> frequency sort top-6 -> LoRA r16 + 8-feature frequency MLP on the shared MuRIL-large (`frontend/common/spell_freq.py`, weights `$SPELL_FREQ`, shipped as `weights/spell_freq`; table `$SPELL_FREQ_TABLE`) |
| xlit_fallback | `RIME_XLIT_FALLBACK` | off | `on` / `off`: when `RIME_XLIT=freq`, words that trip the ranker's uncertainty gate (`prob < 0.8` or `count == 0`) go to the same fast Gemma 4 E4B engine (cached xlit KV prefix, zero-compile native-script NFA, speculative draft verification) |
| fb_retrieval | `RIME_FB_RETRIEVAL` | off | `fuzzy` (or `on`, `1`): solidified fast inverted-index fuzzy bank retrieval (`frontend/fallback/retrieve.py`, zero GPU VRAM, no E5) prepended to the E4B fallback's last user turn (prefix cache unchanged); `off` / `0` = no retrieval |
| sanitize | `RIME_SANITIZE` | on | `SpanFrontend` puts each reply through `frontend.common.sanitize` first; `0` = the ablation (the bench's own stage switch is `SANITIZE`, `eval/runner/config.py`, also on) |
| voice_guard | `VOICE_GUARD` | off | the bench's format-residue guard before the TTS |
| sense | `RIME_SENSE` | lora | a tagged short form with several meanings (Dr, St, Sec ...), in `build_frontend` and the bench's `spans` stage. `lora` (or `on`, `1`): LoRA adapters on one MuRIL (`frontend/planner/sense_pair.py`, weights `$SENSE_LORA`; shipped as `weights/sense_lora_large_2`, two of L12's adapters on the shared MuRIL-large), over the rules' meaning only when sure (system L12 of `frontend/experiments/short_sense_pair`, `docs/components/frontend.md`); `pair`: six fully fine-tuned MuRIL scorers, the same reader (system B, the 1 Dec afternoon default; a research option, weights not shipped: set `$SENSE_PAIR` yourself); `l2r`: MuRIL's masked-LM score where the rules left the form as written (`frontend/planner/sense_mlm.py`, the 1 Dec morning default); `0` / `off` = the rules alone |
| shape_repairs | `RIME_SHAPE_REPAIRS` | on | the planner's label repairs D19-D27 for shapes the tagger gets wrong (`frontend/planner/plan.py` `repair_shapes`, `_run_time`); `0` = off. `plan.py` reads this variable itself, the field only reports it |
| codes | `RIME_CODES` | en | `en`: codes and phone numbers in English digit words (30 Nov, chosen on dev-R hold by ear); `native`: a Hindi or Tamil reply says them with its own digit words (the rule book's `reads_codes`, the 29 Nov reading; the ablation) |
| e4b_engine | `RIME_E4B_ENGINE` | auto | `auto`: use the Triton/CUDA-graph Gemma 4 E4B engine on CUDA (`frontend/fallback/gemma4_engine.py`); `fast`: force it; `hf`: force the legacy HuggingFace + `torch.compile` + xgrammar path |
| names | `RIME_NAMES` | reader | how a NAME word is spelled in the reply's script. `reader` (2 Dec): `frontend/common/name_reader.py`, the names table, hand words, titles, English function words and short forms, then the gazetteer lexicon (`frontend/data/name_lexicon.tsv`, Wikidata / Wikipedia spellings), then IndicXlit with a letter-spelling guard; LiveXlit also keys a glued name's stem and reads runs of NAME words (gazetteer phrases `name_phrases.tsv`, St / Rd by place, Gate No. 4); an English name's company ending is expanded (Ltd -> Limited). `table`: the names table, then IndicXlit top-1 (the reading before 2 Dec; the ablation) |
| e4b_ple_int8 | `RIME_E4B_PLE_INT8` | auto | `auto`: INT8 Per-Layer Embeddings on <=20 GB GPUs (~13 GB VRAM, 100% BF16 linears), pure BF16 on larger GPUs; `1` / `0`: force on or off |

Not fields of this table (read where they are used): `RIME_SHARED_ENCODER` (a folder) replaces the base of every shared-encoder view
(`shared/encoder_base.py`: the LoRA tagger, the spelling rankers) except L12's, which always opens the base its manifest names (the
shipped reader: `../muril-large-cased`, the shared MuRIL-large; the MuRIL-base L12: its own `base/`);
`SPELL_HEAD` names the spelling head for `RIME_XLIT=head` (a research option, weights not shipped; `frontend/common/spell_head.py`).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

_OFF = ("0", "off", "false", "no", "")
_ON = ("1", "on", "true", "yes")
XLIT_MODES = ("rerank", "top1", "none", "head", "freq")
CODES_MODES = ("native", "en")
SENSE_MODES = ("lora", "pair", "l2r", "off")
E4B_ENGINE_MODES = ("auto", "fast", "hf")
E4B_PLE_MODES = ("auto", "0", "1")
NAMES_MODES = ("reader", "table")
FB_RETRIEVAL_MODES = ("off", "fuzzy")


def _word_switch(name: str, default: str = "on") -> bool:
    """on unless ``0``, ``off``, ``false``, ``no`` or empty (as ``frontend.bridge.is_enabled``)"""
    return os.environ.get(name, default).strip().lower() not in _OFF


def _fb_retrieval_mode() -> str:
    """``RIME_FB_RETRIEVAL``: ``off`` (default) or ``fuzzy`` (also ``on`` / ``1`` / ``true`` / ``yes``)."""
    v = os.environ.get("RIME_FB_RETRIEVAL", "off").strip().lower()
    if v in _OFF:
        return "off"
    v = "fuzzy" if v in _ON else v
    if v not in FB_RETRIEVAL_MODES:
        raise ValueError(f"RIME_FB_RETRIEVAL={v!r}: use one of {', '.join(FB_RETRIEVAL_MODES)}")
    return v


def _sense_mode() -> str:
    """``RIME_SENSE``: ``lora`` (default; also ``on`` / ``1`` / ``true`` / ``yes``), ``pair``, ``l2r``, or off (the ``_OFF``
    words)"""
    v = os.environ.get("RIME_SENSE", "lora").strip().lower()
    if v in _OFF:
        return "off"
    v = "lora" if v in _ON else v
    if v not in SENSE_MODES:
        raise ValueError(f"RIME_SENSE={v!r}: use one of lora, pair, l2r, 0")
    return v


def _ple_mode(raw: str) -> str:
    v = raw.strip().lower()
    if v in ("", "auto"):
        return "auto"
    if v in _ON:
        return "1"
    if v in _OFF:
        return "0"
    raise ValueError(f"RIME_E4B_PLE_INT8={raw!r}: use one of auto, 0, 1")


@dataclass(frozen=True)
class RenderConfig:
    attrs: bool = True
    plain_short: bool = True
    source_reader: bool = False
    bridge: bool = True
    fallback: bool = True
    xlit: str = "rerank"
    xlit_fallback: bool = False
    fb_retrieval: str = "off"
    sanitize: bool = True
    voice_guard: bool = False
    codes: str = "en"
    sense: str = "lora"
    shape_repairs: bool = True
    e4b_engine: str = "auto"
    e4b_ple_int8: str = "auto"
    names: str = "reader"

    @classmethod
    def from_env(cls) -> RenderConfig:
        xlit = os.environ.get("RIME_XLIT", "rerank").strip().lower()
        if xlit not in XLIT_MODES:
            raise ValueError(f"RIME_XLIT={xlit!r}: use one of {', '.join(XLIT_MODES)}")
        codes = os.environ.get("RIME_CODES", "en").strip().lower()
        if codes not in CODES_MODES:
            raise ValueError(f"RIME_CODES={codes!r}: use one of {', '.join(CODES_MODES)}")
        e4b_engine = os.environ.get("RIME_E4B_ENGINE", "auto").strip().lower()
        if e4b_engine not in E4B_ENGINE_MODES:
            raise ValueError(f"RIME_E4B_ENGINE={e4b_engine!r}: use one of {', '.join(E4B_ENGINE_MODES)}")
        e4b_ple_int8 = _ple_mode(os.environ.get("RIME_E4B_PLE_INT8", "auto"))
        names = os.environ.get("RIME_NAMES", "reader").strip().lower()
        if names not in NAMES_MODES:
            raise ValueError(f"RIME_NAMES={names!r}: use one of {', '.join(NAMES_MODES)}")
        env = os.environ.get
        return cls(attrs=env("RIME_ATTRS", "1") == "1", plain_short=env("RIME_PLAIN_SHORT", "1") != "0",
                   source_reader=env("RIME_SOURCE_READER") == "1",
                   bridge=_word_switch("RIME_BRIDGE"), fallback=_word_switch("RIME_FALLBACK"), xlit=xlit,
                   xlit_fallback=_word_switch("RIME_XLIT_FALLBACK", "off"), fb_retrieval=_fb_retrieval_mode(),
                   sanitize=env("RIME_SANITIZE", "1") == "1", voice_guard=env("VOICE_GUARD") == "1", codes=codes,
                   sense=_sense_mode(), e4b_engine=e4b_engine, e4b_ple_int8=e4b_ple_int8, names=names,
                   shape_repairs=env("RIME_SHAPE_REPAIRS", "1") != "0")

    def as_meta(self) -> dict:
        """The settings as plain JSON values, for a run's meta."""
        return asdict(self)


_NAMES = ("RIME_ATTRS", "RIME_PLAIN_SHORT", "RIME_SOURCE_READER", "RIME_BRIDGE", "RIME_FALLBACK", "RIME_XLIT",
          "RIME_XLIT_FALLBACK", "RIME_FB_RETRIEVAL", "RIME_SANITIZE", "VOICE_GUARD", "RIME_CODES", "RIME_SENSE",
          "RIME_E4B_ENGINE", "RIME_E4B_PLE_INT8", "RIME_SHAPE_REPAIRS", "RIME_NAMES")
_cache: tuple[tuple, RenderConfig] | None = None


def current() -> RenderConfig:
    """The config of the environment as it is now."""
    global _cache
    key = tuple(os.environ.get(n) for n in _NAMES)
    if _cache is None or _cache[0] != key:
        _cache = (key, RenderConfig.from_env())
    return _cache[1]
