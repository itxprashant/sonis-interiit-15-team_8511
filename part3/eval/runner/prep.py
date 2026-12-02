"""What the tag-driven frontends share: the tagger's labels (the e2e level) and the transliteration of the words the
labels mark as Hindi / Tamil plus the names (once per level, reused by every frontend so they differ only in how they
read spans)."""
from __future__ import annotations

import time

from frontend import settings

from .config import ENCODER, FAKE, GOLD, MLM, TAGGER_DIR, env_path, need
from .data import items, labels_for, tag_file, xlit_file
from .store import jdump, log


def stage_tag(source="tagger"):
    """The tagger over every reply -> labels_tagger.json. TAGGER_DIR is the final tagger, a final_v7 ``ckpt_<step>.pt``
    (tagger/v7.py; the jobs' default: weights/tagger_lora_large/tagger_lora_large.pt, the shipped LoRA adapter), or an m_ind run
    (tagger/mind.py, the reference) or an ensemble .json (research options, weights not shipped), opened by ``tagger.load`` and read through
    its ``decode`` (the frontend's tag seam). Labels per whitespace word (v16);
    attrs (each span's context value, or None) and attr_p for v7 / m_ind; each label's confidence for v7.

    ``tag rules``: the rules-only tagger (tagger/rule_tagger.py, no model, also under FAKE) -> labels_rules.json, same keys;
    attrs and attr_p are None per word (the renderer's own rules decide), conf 1.0."""
    its = items("e2e")
    attrs = attr_p = confs = None
    extra = {}
    out_name = tag_file(source)
    if FAKE and source != "rules":
        labs, confs, dt = [it["gold_labels"] for it in its], [[1.0] * len(it["words"]) for it in its], 0.0
    else:
        import tagger
        try:
            tg = tagger.load("rules" if source == "rules" else need("TAGGER_DIR", TAGGER_DIR), encoder=ENCODER)
        except ValueError as e:
            raise SystemExit(f"TAGGER_DIR: {e}") from None
        t0 = time.time(); got = tg.decode([it["words"] for it in its], [it["pair"] for it in its]); dt = time.time() - t0
        labs, attrs, attr_p = [g["labels"] for g in got], [g["attrs"] for g in got], [g["attr_p"] for g in got]
        confs = [g["conf"] for g in got] if all(g["conf"] is not None for g in got) else None     # m_ind has no marginals
        extra = {"variant": tg.variant}
    model = "tagger/rule_tagger.py" if source == "rules" else TAGGER_DIR or "FAKE"
    out = dict(labels={it["id"]: l for it, l in zip(its, labs)}, seconds=dt, ms_per_reply=1000 * dt / max(len(its), 1),
               model=model, fake=FAKE, **extra)
    if confs is not None: out["conf"] = {it["id"]: c for it, c in zip(its, confs)}
    if attrs is not None:
        out["attrs"] = {it["id"]: a for it, a in zip(its, attrs)}; out["attr_p"] = {it["id"]: a for it, a in zip(its, attr_p)}
    jdump(out, out_name)
    log(f"tag {source}: {len(its)} replies in {dt:.1f}s")


class _Identity:
    def reply(self, words, need): return [None] * len(words)
    def name(self, text, lang): return text


def transliterator(mode=None):
    """the transliterator of ``mode`` (default RIME_XLIT): rerank = IndicXlit + MuRIL, top1 = IndicXlit alone, head = IndicXlit +
    the spelling adapter (frontend/common/spell_head.py; a research option, weights not shipped), freq = IndicXlit top-16 + shared
    MuRIL-large LoRA freq ranker (frontend/common/spell_freq.py; the jobs' setting, weights/spell_freq) + optional E4B transliteration fallback (RIME_XLIT_FALLBACK=on), none = None"""
    from frontend.renderer.pipeline import xlit_args
    cfg = settings.current()
    mode = mode or cfg.xlit
    if FAKE: return None if mode == "none" else _Identity()
    xlit_dir, mlm = xlit_args(env_path("XLIT_DIR"), MLM, mode)
    if xlit_dir is None: return None
    from frontend.common.xlit_rerank import K as DEFAULT_K
    from frontend.common.xlit_rerank import Transliterator
    tl = Transliterator(xlit_dir, mlm=mlm, k=16 if mode == "freq" else DEFAULT_K)
    if mode == "head":                                           # the spelling adapter on the shared base ($SPELL_HEAD; no tagger here)
        from frontend.common.spell_head import SpellHead
        tl.head = SpellHead.load()
    elif mode == "freq":
        from frontend.common.spell_freq import FreqSpellHead
        tl.head = FreqSpellHead.load(base_enc=ENCODER)
        if cfg.xlit_fallback:
            from frontend.fallback.reader import build_reader
            reader = build_reader(retrieval="off", xlit_fallback=True, span_prefixes=False)
            tl.xlit_fallback = reader.transliterate
            tl._xlit_reader = reader
    return tl


def xlit_for(its, L, tl):
    """{id: native form per word or None, short-form expansions, name transliterations} for the words labels L mark:
    the frontend's xlit seam (``frontend.renderer.pipeline.LiveXlit.for_batch``). ``tl`` None (RIME_XLIT=none): nothing is
    transliterated or expanded and names stay as written"""
    if tl is None:
        return {it["id"]: {"words": [None] * len(it["words"]), "expanded": [None] * len(it["words"]), "names": {}} for it in its}
    from frontend.renderer.pipeline import LiveXlit
    got = LiveXlit(tl).for_batch([it["words"] for it in its], [L[it["id"]] for it in its], [it["pair"] for it in its], [it["id"] for it in its])
    return {it["id"]: x for it, x in zip(its, got)}


def stage_xlit(level, source="tagger"):
    """IndicXlit (+ MuRIL rerank / SpellHead / FreqSpellHead + optional E4B translit fallback) for the words the level's
    labels mark -> xlit_<level>.json. RIME_XLIT picks rerank | top1 | none | head | freq; the file records the mode (and
    xlit_fallback, and gold at decode), and `run` refuses a file made under another setting."""
    cfg = settings.current()
    mode, its, t0 = cfg.xlit, items(level), time.time()
    tl = transliterator(mode)
    out = xlit_for(its, labels_for(level, source), tl)
    dt = time.time() - t0
    meta = {"xlit": out, "mode": mode, "xlit_fallback": bool(cfg.xlit_fallback and mode == "freq"),
            "gold": GOLD if level == "decode" else None, "seconds": dt, "ms_per_reply": 1000 * dt / max(len(its), 1),
            "fake": FAKE}
    if tl is not None and hasattr(getattr(tl, "head", None), "rank"):
        meta["freq_stats"] = dict(tl.freq_stats)
        xr = getattr(tl, "_xlit_reader", None)
        if xr is not None:
            meta["xlit_fallback_stats"] = xr.summary()
    jdump(meta, xlit_file(level, source))
    log(f"xlit {level} {source} ({mode}{'+e4b' if meta['xlit_fallback'] else ''}): {len(its)} replies in {dt:.1f}s")
