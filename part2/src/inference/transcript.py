"""The enrollment transcript. It is never an input: the system transcribes the enrollment itself.

Hindi and Tamil: bodhan-ai/indic-transcribe-flex (include.models.IndicASR: 10 beams, native-script prompt, <= 512 new
tokens, the candidate with the highest raw log-probability; the decoding of the evaluation's main ASR). English:
whisper-large-v3 (include.models.Words, language forced), its words joined. If indic-transcribe refuses the clip
(longer than 30 s) or returns nothing, Whisper's words are the transcript; the row records which ASR gave it.

The final system transcribes the PROCESSED enrollment (steps 0-1); the zero-shot baseline the ORIGINAL one. The text
is the prompt text of an enrollment part that is not cut (<= 7.5 s); a longer part is cut (prompt.cut_point: Whisper
word timestamps place the cut) and the CUT audio is transcribed again here with the same rule (kind "cut").

Cache: <P2_WORK_DIR>/inference/transcripts/<kind>_<enrollment id>_<lang>.json = {text, asr, lang, audio}, where the
enrollment id is the first 16 hex digits of the SHA-256 of the ORIGINAL enrollment file (as every intermediate file)
and kind is "processed", "cut" (the enrollment part of the prompt) or "original". The indic model is loaded only if a hi / ta transcript is missing and freed
(GPU memory, torch thread count restored) before the caller loads anything else.
"""
import gc
import json
import os
from pathlib import Path

from include import config as C
from include.audio import load24
from src.inference.prompt import join_words


def asr_label(name):
    """'<model folder>@<first 8 digits of its pinned revision>'."""
    return f'{name}@{C.HF[name][1][:8]}'


def cache_path(kind, enroll_id, lang, root=None):
    return Path(root or C.WORK_DIR / 'inference' / 'transcripts') / f'{kind}_{enroll_id}_{lang}.json'


def _write_json(path, obj):
    """Atomic write (temp file + rename): parallel slices may write the same enrollment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def _release():
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def transcribe(entries, indic_factory, words_factory):
    """entries: dicts audio (wav path), lang (hi / ta / en), cache (json path). -> one dict per entry (same order):
    text, asr, lang, audio. Cached entries are read back; missing ones are transcribed and cached.

    indic_factory() -> asr(audio path, lang) -> text   (called at most once, only if a hi / ta entry is missing)
    words_factory() -> words(wav24, lang) -> [(text, start, end)]   (called only if Whisper is needed)."""
    out, todo, first = {}, [], {}
    for i, e in enumerate(entries):
        if first.setdefault(str(e['cache']), i) != i:          # the same enrollment again: transcribed once
            continue
        if e['lang'] not in C.ENROLL_ASR:
            raise SystemExit(f"enrollment language must be one of {sorted(C.ENROLL_ASR)}, got {e['lang']!r}")
        if Path(e['cache']).exists():
            out[i] = json.loads(Path(e['cache']).read_text(encoding='utf-8'))
        else:
            todo.append(i)
    whisper = []
    indic = [i for i in todo if C.ENROLL_ASR[entries[i]['lang']] != 'whisper-large-v3']
    if indic:
        import torch
        threads = torch.get_num_threads()
        asr = indic_factory()
        try:
            for i in indic:
                e = entries[i]
                try:
                    text = asr(e['audio'], e['lang'])
                except ValueError as err:                     # indic-transcribe refuses clips > 30 s
                    whisper.append((i, f'whisper-large-v3 fallback: {err}'))
                    continue
                if not text.strip():
                    whisper.append((i, 'whisper-large-v3 fallback: empty indic transcript'))
                    continue
                out[i] = {'text': text, 'asr': asr_label(C.ENROLL_ASR[e['lang']]), 'lang': e['lang'],
                          'audio': str(e['audio'])}
                _write_json(e['cache'], out[i])
        finally:
            asr = None                                        # free the indic model before anything else loads
            _release()
            torch.set_num_threads(threads)                    # IndicASR sets its own thread count
    whisper += [(i, None) for i in todo if C.ENROLL_ASR[entries[i]['lang']] == 'whisper-large-v3']
    if whisper:
        words = words_factory()
        for i, why in sorted(whisper):
            e = entries[i]
            label = asr_label('whisper-large-v3') + (f' ({why})' if why else '')
            out[i] = {'text': join_words(words(load24(e['audio']), e['lang'])), 'asr': label, 'lang': e['lang'],
                      'audio': str(e['audio'])}
            _write_json(e['cache'], out[i])
    return [out[first[str(e['cache'])]] for e in entries]


def indic_factory():
    """The production indic ASR: indic-transcribe-flex with the inference constants (include/config.py)."""
    def make():
        from include.models import IndicASR
        return IndicASR(C.MODEL['indic-transcribe-flex'])
    return make
