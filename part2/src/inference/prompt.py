"""Step 4: the joined OmniVoice prompt = enrollment part + 0.3 s + converted-donor part, each part <= 7.5 s.

Prompt-text rule (fix of 2026-12-01): the text of every part is a transcript of exactly the audio of that part, by the
best ASR of its language; Whisper only places cuts and never supplies Hindi / Tamil text.

- Enrollment part. An enrollment <= 7.5 s stays whole with the system's own transcript (transcript.py:
  indic-transcribe-flex for hi / ta, whisper-large-v3 for en). A longer one is cut (cut_point): at the last
  whisper-large-v3 word that ends <= 7.5 s, half-way into the following pause; if no word ends within 7.5 s, at the
  quietest 20 ms frame between 3.75 and 7.5 s, so no half-heard word is kept on the strength of its start time. The
  CUT audio is then transcribed again with the same ASR rule (pipeline.py, cache kind "cut").
- Donor part. Whole converted donor clips, in bank order, while the part (clips + 0.3 s gaps) stays <= 7.5 s; its text
  is the bank transcripts of exactly those clips. A donor clip is never cut and never transcribed. If not even the
  first clip fits, there is no donor part.
- Sanity guard (part_ok). A part whose text has fewer than CPS_MIN or more than CPS_MAX[lang] characters (whitespace
  excluded) per second of audio is not used: a bad donor part is dropped (the enrollment part alone is the prompt); a
  bad enrollment part is replaced by the whole processed enrollment with its full transcript, alone.

The prompt text and every decision are written next to the prompt WAV: prompts/<vid>.txt and prompts/<vid>.json.
"""
import json
from pathlib import Path

import numpy as np

from include import config as C
from include.audio import GAP, concat_with_gaps, load24, write_pcm16


def join_words(ws):
    """The text of Whisper word chunks [(text, start, end)] (each chunk carries its own leading space)."""
    return ''.join(w[0] for w in ws).strip()


def _quietest(wav, lo_s, hi_s, frame_s=0.02):
    """Start time (s) of the 20 ms frame with the lowest RMS between lo_s and hi_s."""
    f = int(frame_s * C.SR)
    lo, hi = int(lo_s * C.SR), min(int(hi_s * C.SR), len(wav)) - f
    if hi <= lo:
        return hi_s
    starts = np.arange(lo, hi, f // 2)
    rms = [float(np.sqrt(np.mean(wav[s:s + f] ** 2))) for s in starts]
    return float(starts[int(np.argmin(rms))] + f // 2) / C.SR


def cut_point(wav, lang, words):
    """-> (cut time in s, or None when the part is <= PART_MAX_S and stays whole; info). words(wav, lang) ->
    [(text, start, end)] (whisper-large-v3 word timestamps), used only to place the cut."""
    sec = len(wav) / C.SR
    if sec <= C.PART_MAX_S:
        return None, {'cut': False, 'sec': round(sec, 2)}
    ws = words(wav, lang)
    keep = [w for w in ws if w[2] is not None and w[2] <= C.PART_MAX_S]
    if not keep:                                     # no word ends within the cap: cut in the quietest frame
        t = _quietest(wav, C.PART_MAX_S / 2, C.PART_MAX_S)
        return t, {'cut': True, 'sec': round(t, 2), 'fallback': 'quietest_frame', 'words_total': len(ws)}
    end = keep[-1][2]
    nxt = ws[len(keep)][1] if len(keep) < len(ws) and ws[len(keep)][1] is not None else end
    t = min(C.PART_MAX_S, (end + max(nxt, end)) / 2)
    return t, {'cut': True, 'sec': round(t, 2), 'words_kept': len(keep), 'words_total': len(ws)}


def donor_text(texts):
    return ' '.join(t.strip() for t in texts)


def donor_part(converted_paths, texts):
    """Whole converted clips while clips + gaps <= PART_MAX_S -> (wav or None, text, info)."""
    wavs, kept, total = [], [], 0.0
    for p, t in zip(converted_paths, texts):
        w = load24(p)
        add = len(w) / C.SR + (C.GAP_S if wavs else 0.0)
        if total + add > C.PART_MAX_S:
            break
        wavs.append(w)
        kept.append(t)
        total += add
    info = {'clips_kept': len(wavs), 'clips_total': len(converted_paths), 'sec': round(total, 2)}
    if not wavs:
        return None, '', info
    return concat_with_gaps(wavs), donor_text(kept), info


def cps(text, wav):
    """Characters (whitespace excluded) per second of audio."""
    return len(''.join(text.split())) / max(len(wav) / C.SR, 1e-3)


def part_ok(text, wav, lang):
    v = cps(text, wav)
    return C.CPS_MIN <= v <= C.CPS_MAX[lang], round(v, 2)


def write_anchor(converted_paths, out):
    """The converted donor clips (each load24) joined with 0.3 s gaps, written PCM16 at 24 kHz (kept for tools)."""
    write_pcm16(out, concat_with_gaps([load24(p) for p in converted_paths]))
    return out


def build_joined_prompt(enroll, converted_paths, texts, enroll_lang, tgt, out):
    """Write the prompt WAV (PCM16, 24 kHz) and prompts/<vid>.txt / .json next to it -> the prompt text.

    enroll: dict part_wav, part_text (the enrollment part and the transcript of exactly that audio), part_info,
    full_wav, full_text (the whole processed enrollment and its transcript: the guard's fallback)."""
    e_wav, e_text = enroll['part_wav'], enroll['part_text']
    e_ok, e_cps = part_ok(e_text, e_wav, enroll_lang)
    n_wav, n_text, n_info = donor_part(converted_paths, texts)
    n_ok, n_cps = (part_ok(n_text, n_wav, tgt) if n_wav is not None else (False, None))
    rec = {'enroll_lang': enroll_lang, 'tgt': tgt, 'enroll_part': {**enroll['part_info'], 'cps': e_cps, 'ok': e_ok,
                                                                    'text': e_text, 'asr': enroll.get('part_asr')},
           'donor_part': {**n_info, 'cps': n_cps, 'ok': n_ok, 'text': n_text}}
    if not e_ok:                                     # guard: the whole enrollment with its full transcript, alone
        wav, text, rec['used'] = enroll['full_wav'], enroll['full_text'], 'full_enrollment_only'
        rec['full_enrollment_cps'] = round(cps(text, wav), 2)
    elif not n_ok:                                   # guard / no clip fits: the enrollment part alone
        wav, text, rec['used'] = e_wav, e_text, 'enrollment_part_only'
    else:
        wav, text, rec['used'] = np.concatenate([e_wav, GAP, n_wav]), f'{e_text} {n_text}', 'joined'
    rec['text'], rec['sec'] = text, round(len(wav) / C.SR, 2)
    out = Path(out)
    write_pcm16(out, wav)
    out.with_suffix('.txt').write_text(text + '\n', encoding='utf-8')
    out.with_suffix('.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
    return text
