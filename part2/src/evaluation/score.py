"""Scoring of generated audio (slice J of NJ), two stages because they need different models:

    python -m src.evaluation.score ps   --system S [--evalset v4b] [--part J --parts NJ]
    python -m src.evaluation.score main --system S [--evalset v4b] [--part J --parts NJ]

ps:   whisper-large-v3 CER (PS tool; language forced to the item's language, Bhojpuri forced to "hi" and scored against
      the all-Devanagari text_alt = cer, and against the romanized text = cer_rom), WavLM-SV cosine to the ORIGINAL
      enrollment (PS tool) = sim, ECAPA cosine = ecapa, UTMOSv2 = utmos (predicted MOS), duration. Extra, beside the PS
      columns (never instead): the same two cosines to the DENOISED enrollment = sim_den, ecapa_den, when
      P2_EVAL_DENOISED_DIR holds it (separates a lost recording channel from a lost voice).
main: per-language main ASR: indic-transcribe-flex (hi, ta), indic-transcribe-core (bho; reference text_alt); English
      uses Whisper (cer_main = cer). Columns main_hyp, cer_main.
Every ASR input longer than 28 s is cut at silences (src.evaluation.segment). CER = include.cer.cer (PS normalisation:
NFC, lowercase, strip punctuation, collapse whitespace). -> EVAL_DIR/<evalset>/parts/<stage>_<system>_<J>of<NJ>.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from include import config as C  # noqa: E402
from include.cer import cer  # noqa: E402
from include.seeding import add_seed_argument, seed_everything  # noqa: E402
from include.text import safe  # noqa: E402
from src.evaluation import settings as S  # noqa: E402
from src.evaluation.generate import gen_dir, items_of  # noqa: E402
from src.evaluation.segment import seg_asr  # noqa: E402


def reference(it):
    """CER reference: Bhojpuri items are scored against the all-Devanagari form (Whisper and indic-transcribe-core
    write Devanagari)."""
    return (it.get('text_alt') or it['text']) if it['tgt'] == 'bho' else it['text']


def denoised_enrollment(enroll):
    """The denoised version (inference step 0, DeepFilterNet 3) of an ORIGINAL enrollment, if P2_EVAL_DENOISED_DIR
    holds it as <first 16 hex digits of the SHA-256 of the original file>.wav (the inference's own naming); else None."""
    if S.DENOISED_DIR is None:
        return None
    import hashlib
    p = S.DENOISED_DIR / f'{hashlib.sha256(Path(enroll).read_bytes()).hexdigest()[:16]}.wav'
    return p if p.exists() else None


def part_path(evalset, stage, system, part, parts):
    return S.EVAL_DIR / evalset / 'parts' / f'{stage}_{system}_{part}of{parts}.csv'


def stage_ps(its, system, evalset, tmp):
    import soundfile as sf
    import torch
    from include.models import Speaker, Whisper
    from src.evaluation.asr import UTMOS
    rows = []
    asr = Whisper()
    for it in its:
        p = gen_dir(system, evalset) / f"{safe(it['key'])}.wav"
        hyp = seg_asr(lambda q: asr(q, C.WHISPER_LANG[it['tgt']]), p, tmp)
        rows.append({'system': system, 'key': it['key'], 'speaker': it['speaker'], 'src': it['src'], 'tgt': it['tgt'],
                     'dgroup': it.get('dgroup', f"{it['src']}→{it['tgt']}"), 'hyp': hyp, 'cer': cer(reference(it), hyp),
                     'cer_rom': cer(it['text'], hyp) if it['tgt'] == 'bho' else np.nan,
                     'dur': sf.info(str(p)).duration, 'path': str(p), 'enroll': it['enroll']})
    del asr
    torch.cuda.empty_cache()
    spk = Speaker()
    for r in rows:
        r['ecapa'], r['sim'] = spk.sim(r['path'], r['enroll'])
        den = denoised_enrollment(r['enroll'])
        if den is not None:                        # extra columns beside the PS ones (channel vs voice), never instead
            r['ecapa_den'], r['sim_den'] = spk.sim(r['path'], str(den))
    del spk
    torch.cuda.empty_cache()
    seed_everything(S.UTMOS_SEED)
    ut = UTMOS()
    for r in rows:
        r['utmos'] = ut(r['path'])
    return rows


def stage_main(its, system, evalset, tmp):
    import torch
    from src.evaluation.asr import IndicASR
    rows = []
    for model in sorted({S.MAIN_ASR[it['tgt']][0] for it in its if it['tgt'] in S.MAIN_ASR}):
        sel = [it for it in its if it['tgt'] in S.MAIN_ASR and S.MAIN_ASR[it['tgt']][0] == model]
        asr = IndicASR(C.MODELS_DIR / model)
        for it in sel:
            p = gen_dir(system, evalset) / f"{safe(it['key'])}.wav"
            h = seg_asr(lambda q: asr(q, S.MAIN_ASR[it['tgt']][1]), p, tmp)
            rows.append({'system': system, 'key': it['key'], 'main_asr': model, 'main_hyp': h,
                         'cer_main': cer(reference(it), h)})
        del asr
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['ps', 'main'])
    ap.add_argument('--system', required=True)
    ap.add_argument('--evalset', default='v4b')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    add_seed_argument(ap)
    a = ap.parse_args()
    seed_everything(a.seed)
    its = items_of(a.evalset)[a.part::a.parts]
    tmp = S.EVAL_DIR / 'tmp_asr' / f'{a.system}_{a.part}'
    rows = (stage_ps if a.stage == 'ps' else stage_main)(its, a.system, a.evalset, tmp)
    out = part_path(a.evalset, a.stage, a.system, a.part, a.parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'{a.stage} {a.system} part {a.part}/{a.parts}: {len(rows)} rows -> {out}')


if __name__ == '__main__':
    main()
