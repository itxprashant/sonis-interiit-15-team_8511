"""The Part 2 inference pipeline end to end (steps 0-6), for one item or a batch.

Items: dicts with enrollment (wav path), enroll_lang (hi / ta / en), text (synthesised as given), lang
(hi / ta / en / bho), key (item id: sets the generation seed seed_for(key)) and out (wav path). No gender input: the donor is the nearest
bank speaker of the target language over both genders (see donor.py).

Intermediate files go to <P2_WORK_DIR>/inference/<system>/ and are reused when present (an enrollment is identified
by the SHA-256 of its file): denoised/, processed/ (steps 0-1, shared by both systems), conv/ (step 3), anchors/ and
prompts/ (step 4), picks.csv (step 2, with the enrollment transcript and its ASR). No enrollment transcript is an
input: the system transcribes the processed enrollment itself (transcript.py; cached in inference/transcripts/). Steps 0 and 3 run in their own environments (subprocesses); the rest in this
process.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from include import config as C
from include.audio import load24, pcm16, write_pcm16
from include.text import safe, seed_for
from src.inference import donor as DN

PICK_FIELDS = ['enrollment', 'enroll_lang', 'lang', 'donor', 'donor_gender', 'score', 'n_candidates',
               'clips', 'texts', 'enroll_text', 'enroll_text_asr']


def file_id(path):
    """First 16 hex digits of the file's SHA-256: names every intermediate file of an enrollment."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]


def system_paths(system):
    if system not in C.SYSTEMS:
        raise SystemExit(f'unknown system {system!r}; choose from {sorted(C.SYSTEMS)}')
    return C.SYSTEMS[system]


def preprocess(enrollments, seed=C.SEED, failed=None):
    """Steps 0-1 for every distinct enrollment -> {enrollment path: processed path}. failed: optional dict; when
    given, an enrollment whose loudness stage raises (e.g. an almost silent recording) is left out of the result and
    recorded there as {enrollment path: reason} instead of stopping the batch."""
    from src.inference.denoise import run_denoise
    from src.inference.loudness.run import process_file
    root = C.WORK_DIR / 'inference'
    ids = {str(e): file_id(e) for e in dict.fromkeys(map(str, enrollments))}
    jobs = [{'src': e, 'out': str(root / 'denoised' / f'{i}.wav')} for e, i in ids.items()]
    try:
        run_denoise(jobs, seed=seed)
    except (Exception, SystemExit):                  # noqa: BLE001
        if failed is None:
            raise
        # Fallback (only after an error): denoise one enrollment at a time, so one bad recording does not stop the
        # batch; an enrollment that still fails goes to the loudness stage without denoising. If every enrollment
        # fails, the setup is broken (e.g. no DeepFilterNet environment): stop instead of degrading every item.
        ok = 0
        for j in jobs:
            try:
                run_denoise([j], seed=seed)
                ok += 1
            except (Exception, SystemExit) as err:   # noqa: BLE001
                print(f'  FALLBACK {safe(j["src"])}: step 0 (denoise) failed ({err}); its loudness stage uses the '
                      'original enrollment', flush=True)
        if ok == 0 and len(jobs) > 1:
            raise
    out = {}
    for e, i in ids.items():
        p = root / 'processed' / f'{i}.wav'
        if not p.exists():
            d = root / 'denoised' / f'{i}.wav'
            try:
                process_file(d if d.exists() else Path(e), e, p)
            except Exception as err:                 # noqa: BLE001 -- reported per enrollment, batch continues
                if failed is None:
                    raise
                # Fallback (only after an error): the original enrollment at 24 kHz, peak-normalised
                p = root / 'processed_raw' / f'{i}.wav'
                try:
                    if not p.exists():
                        write_pcm16(p, load24(e))
                    print(f'  FALLBACK {safe(e)}: step 1 (loudness stage) failed ({type(err).__name__}: {err}); '
                          'the original enrollment is used', flush=True)
                except Exception as err2:            # noqa: BLE001
                    failed[e] = (f'step 1 (loudness stage) failed ({type(err).__name__}: {err}); the original '
                                 f'enrollment could not be read either ({type(err2).__name__}: {err2})')
                    continue
        out[e] = str(p)
    return out


def select_donors(rows, bank, speaker=None):
    """Step 2. rows: dicts processed (wav), enroll_lang, lang -> one pick dict per row (same
    order; columns PICK_FIELDS + row, processed)."""
    from include.models import Speaker
    spk = speaker or Speaker(wavlm=False, ecapa=True)
    picks = []
    for r in rows:
        p = DN.pick(bank, spk(r['processed'])[0], r['enroll_lang'], r['lang'])
        picks.append({'enrollment': r.get('enrollment', r['processed']), 'processed': r['processed'],
                      'enroll_lang': r['enroll_lang'], 'lang': r['lang'],
                      'donor': p['speaker'], 'donor_gender': p['gender'], 'score': p['score'], 'n_candidates': p['n_candidates'], 'row': p['row'],
                      'clips': p['clips'], 'texts': p['texts']})
    return picks


def write_picks(picks, path):
    """picks.csv: one row per (enrollment, enroll_lang, lang). Parallel slices of one batch share the work folder, so
    the rows are merged with those already there (a later row replaces one with the same key), under a lock, and the
    file is replaced atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:                                  # not POSIX: no lock (one slice at a time)
        fcntl = None
    with open(path.with_name(path.name + '.lock'), 'w') as lk:
        if fcntl:
            fcntl.flock(lk, fcntl.LOCK_EX)
        rows = {}
        if path.exists():
            with open(path, newline='', encoding='utf-8') as fh:
                for r in csv.DictReader(fh):
                    rows[(r['enrollment'], r['enroll_lang'], r['lang'])] = r
        for p in picks:
            rows[(str(p['enrollment']), str(p['enroll_lang']), str(p['lang']))] = {
                **p, 'score': f"{p['score']:.6f}", 'clips': json.dumps(p['clips']),
                'texts': json.dumps(p['texts'], ensure_ascii=False)}
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        with open(tmp, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, PICK_FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows.values())
        os.replace(tmp, path)


def run(items, system='final', seed=C.SEED, device='cuda', speed=C.SPEED):
    """Steps 0-6 for every item; writes each item's 24 kHz PCM16 WAV to item["out"] (existing outputs are kept).
    speed: OmniVoice speaking-speed factor (pace control; default C.SPEED = 1.0, the evaluated system)."""
    import torch
    from src.inference import align as AL
    from src.inference import join as JN
    from src.inference.convert import run_conversions
    from src.inference.prompt import build_joined_prompt, cut_point
    from src.inference.synthesize import generate_long, load_model
    from src.inference.vad import vad_segments
    from include.models import Speaker, Words
    sp = system_paths(system)
    work = C.WORK_DIR / 'inference' / system
    todo = [it for it in items if not Path(it['out']).exists()]
    print(f'{system}: {len(todo)} of {len(items)} items to generate', flush=True)
    if not todo:
        return
    # A failure that belongs to one enrollment, voice or item (e.g. an almost silent enrollment) marks only the items
    # it affects (SKIPPED line); every other item is written normally, and the marked items then get the deterministic
    # fallback() output (FALLBACK lines, <work>/fallbacks.json), so every input has exactly one output.
    skipped = {}                                                                        # item key -> reason
    bad_enroll, bad_voice = {}, {}                                                      # enrollment / voice -> reason
    proc = preprocess([it['enrollment'] for it in todo], seed=seed, failed=bad_enroll)  # steps 0-1
    for it in todo:
        if str(it['enrollment']) in bad_enroll:
            skipped[it['key']] = bad_enroll[str(it['enrollment'])]
    live = [it for it in todo if it['key'] not in skipped]
    bank = DN.Bank.load(sp['bank'])                                                     # step 2
    voices = {}
    for it in live:
        voices.setdefault((proc[str(it['enrollment'])], it['lang']), it)
    vrows_all = [{'enrollment': str(it['enrollment']), 'processed': p, 'enroll_lang': it['enroll_lang'], 'lang': tgt}
                 for (p, tgt), it in voices.items()]
    spk = Speaker(wavlm=False, ecapa=True) if vrows_all else None
    vrows, picks = [], []
    for r in vrows_all:
        try:
            picks.append(select_donors([r], bank, spk)[0])
            vrows.append(r)
        except Exception as err:                     # noqa: BLE001
            bad_voice[(r['processed'], r['lang'])] = f'step 2 (donor retrieval) failed ({type(err).__name__}: {err})'
    write_picks(picks, work / 'picks.csv')
    torch.cuda.empty_cache()
    vjobs, plan = {}, {}
    for r, p in zip(vrows, picks):                                                      # step 3
        vid = f"{Path(r['processed']).stem}_{r['lang']}"
        conv = [str(work / 'conv' / f'{vid}_{j}.wav') for j in range(len(p['clips']))]
        vjobs[(r['processed'], r['lang'])] = [{'src': str(bank.clip_path(c)), 'ref': r['processed'], 'out': o}
                                              for c, o in zip(p['clips'], conv)]
        plan[(r['processed'], r['lang'])] = {'vid': vid, 'converted': conv, 'texts': p['texts']}
    missing = [j['src'] for js in vjobs.values() for j in js if not Path(j['src']).exists()]
    if missing:
        raise SystemExit(f'{len(missing)} donor clips missing under {bank.root / "clips"} (first: {missing[0]}); '
                         'the donor bank is incomplete (fetch_large_files.py --check)')
    try:
        run_conversions([j for js in vjobs.values() for j in js], sp['seedvc'], seed=seed)
    except (Exception, SystemExit):                  # noqa: BLE001
        # Fallback (only after an error): convert one voice at a time; a voice whose conversion still fails gets the
        # per-item fallback below. If every voice fails, the setup is broken: stop.
        ok = 0
        for vk, js in vjobs.items():
            try:
                run_conversions(js, sp['seedvc'], seed=seed)
                ok += 1
            except (Exception, SystemExit) as err:   # noqa: BLE001
                bad_voice[vk] = f'step 3 (Seed-VC) failed ({err})'
        if ok == 0 and len(vjobs) > 1:
            raise
    from src.inference.transcript import cache_path, indic_factory, transcribe
    box = {}

    def get_words():
        if 'w' not in box:
            box['w'] = Words(device=device)
        return box['w']
    ents = [{'audio': r['processed'], 'lang': r['enroll_lang'],
             'cache': cache_path('processed', Path(r['processed']).stem, r['enroll_lang'])} for r in vrows]
    trs = transcribe_each(ents, indic_factory(), get_words)                             # enrollment transcripts
    for p, tr in zip(picks, trs):
        p['enroll_text'], p['enroll_text_asr'] = tr['text'], tr['asr']
    write_picks(picks, work / 'picks.csv')
    etext = {(r['processed'], r['enroll_lang']): tr['text'] for r, tr in zip(vrows, trs)}
    words = get_words()                                                                 # steps 4-6
    # enrollment parts: Whisper word timestamps place the cut; the cut audio is transcribed again (same ASR rule)
    eparts, cut_ents, cut_keys = {}, [], []
    for (pp, el), full_text in etext.items():
        wav = load24(pp)
        try:
            t, info = cut_point(wav, el, words)
        except Exception as err:                     # noqa: BLE001
            for (p2, tgt) in voices:
                if p2 == pp:
                    bad_voice[(p2, tgt)] = f'step 4 (enrollment cut) failed ({type(err).__name__}: {err})'
            continue
        part = wav if t is None else wav[: int(t * C.SR)]
        eparts[(pp, el)] = {'part_wav': part, 'part_text': full_text, 'part_info': info, 'part_asr': 'full transcript',
                            'full_wav': wav, 'full_text': full_text}
        if t is not None:
            cp = C.WORK_DIR / 'inference' / 'enroll_cut' / f'{Path(pp).stem}.wav'
            cp.parent.mkdir(parents=True, exist_ok=True)
            write_pcm16(cp, part)
            cut_ents.append({'audio': str(cp), 'lang': el, 'cache': cache_path('cut', Path(pp).stem, el)})
            cut_keys.append((pp, el))
    if cut_ents:
        for k, tr in zip(cut_keys, transcribe_each(cut_ents, indic_factory(), get_words)):
            eparts[k]['part_text'], eparts[k]['part_asr'] = tr['text'], tr['asr']
    model = load_model(sp['omnivoice'], C.ADAPTER_BETA, device=device) if plan else None
    vcp = {}
    for (pp, tgt), it in voices.items():
        if (pp, tgt) in bad_voice or (pp, tgt) not in plan:
            continue
        v = plan[(pp, tgt)]
        jp = work / 'prompts' / f"{v['vid']}.wav"
        jp.parent.mkdir(parents=True, exist_ok=True)
        try:
            text = build_joined_prompt(eparts[(pp, it['enroll_lang'])], v['converted'], v['texts'], it['enroll_lang'],
                                       tgt, jp)
            if not text.strip():
                raise ValueError('the enrollment transcript is empty (is the enrollment almost silent?)')
            print(f"  prompt {v['vid']}: {text}", flush=True)
            vcp[(pp, tgt)] = model.create_voice_clone_prompt(ref_audio=str(jp), ref_text=text)
        except Exception as err:                     # noqa: BLE001
            bad_voice[(pp, tgt)] = f'step 4 (prompt) failed ({type(err).__name__}: {err})'
    for it in live:
        vk = (proc[str(it['enrollment'])], it['lang'])
        if vk not in vcp:
            skipped[it['key']] = bad_voice.get(vk, 'no voice prompt was built')
    for n, it in enumerate(live, 1):
        if it['key'] in skipped:
            print(f'  {n}/{len(live)} SKIPPED {safe(it["key"])}: {skipped[it["key"]]}', flush=True)
            continue
        try:
            s = seed_for(it['key'])
            x, _ = generate_long(model, it['text'], it['lang'], vcp[(proc[str(it['enrollment'])], it['lang'])], s,
                                 speed=speed)
            x = pcm16(x)
            x = pcm16(AL.align_clip(x, C.SR, it['text'])[0])
            y, _ = JN.postjoin(x, C.SR, it['text'], it['lang'], words, vad_segments, seed=s)
            Path(it['out']).parent.mkdir(parents=True, exist_ok=True)
            write_pcm16(it['out'], np.asarray(y, dtype=np.float32))
            print(f'  {n}/{len(live)} {safe(it["key"])}', flush=True)
        except Exception as err:                     # noqa: BLE001
            skipped[it['key']] = f'steps 5-6 (synthesis / join) failed ({type(err).__name__}: {err})'
            print(f'  {n}/{len(live)} SKIPPED {safe(it["key"])}: {skipped[it["key"]]}', flush=True)
    if skipped:
        fallback(system, [it for it in todo if it['key'] in skipped], skipped, proc, sp, model, get_words, speed, work,
                 bank, device)


def transcribe_each(ents, indic_factory, words_factory):
    """transcribe() for a list, but one entry that fails (e.g. an unreadable or almost silent recording) gets an empty
    transcript instead of stopping the batch; the items that need it then take the fallback() path."""
    from src.inference.transcript import transcribe
    try:
        return transcribe(ents, indic_factory, words_factory)
    except Exception:                                # noqa: BLE001
        out = []
        for e in ents:
            try:
                out.append(transcribe([e], indic_factory, words_factory)[0])
            except Exception as err:                 # noqa: BLE001
                print(f'  transcription failed for {safe(e["audio"])} ({type(err).__name__}: {err})', flush=True)
                out.append({'text': '', 'asr': f'failed ({type(err).__name__})', 'lang': e['lang'], 'audio': e['audio']})
        return out


def silence_for(text):
    """The last-resort output: silence of a length that follows the text (0.07 s per character, 1-30 s)."""
    return np.zeros(int(C.SR * min(30.0, max(1.0, 0.07 * len(text)))), dtype=np.float32)


def fallback(system, items, reasons, proc, sp, model, get_words, speed, work, bank=None, device='cuda'):
    """Every input gets exactly one output (a part with a missing output scores 0). Runs only for items whose normal
    path raised an error, deterministically (same seed per item), so it never picks between generations:
      F1  the same adapter, prompted with the enrollment alone (processed, or the original if steps 0-1 failed) and its
          automatic transcript, then the alignment and join steps (skipped if they fail);
      F2  if F1 fails too (e.g. an unreadable or silent enrollment): the same adapter prompted with a fixed donor clip of
          the target language (the bank row with the smallest speaker id, its first clip and transcript);
      F3  if that fails too: silence of a length that follows the text.
    Each case is printed as a FALLBACK line and listed in <work>/fallbacks.json."""
    from src.inference import align as AL
    from src.inference import join as JN
    from src.inference.synthesize import generate_long, load_model
    from src.inference.transcript import cache_path, indic_factory, transcribe
    from src.inference.vad import vad_segments
    log = []
    prompts = {}

    def donor_prompt(lang):                          # F2: a fixed donor voice of the target language
        if ('donor', lang) not in prompts:
            tb = bank.table
            r = tb[tb['lang'] == lang].sort_values('speaker').iloc[0]
            prompts[('donor', lang)] = model.create_voice_clone_prompt(ref_audio=str(bank.clip_path(r['clips'][0])),
                                                                       ref_text=str(r['texts'][0]))
        return prompts[('donor', lang)]

    def finish(y, it, s):
        y = pcm16(y)
        try:
            y = pcm16(AL.align_clip(y, C.SR, it['text'])[0])
            y, _ = JN.postjoin(y, C.SR, it['text'], it['lang'], get_words(), vad_segments, seed=s)
        except Exception:                            # noqa: BLE001 -- keep the generation without these steps
            pass
        return y
    for it in items:
        how, s = 'F3 silence', seed_for(it['key'])
        try:
            audio = proc.get(str(it['enrollment'])) or str(it['enrollment'])
            pk = (audio, it['enroll_lang'])
            if pk not in prompts:
                tr = transcribe([{'audio': audio, 'lang': it['enroll_lang'],
                                  'cache': cache_path('fallback', Path(audio).stem, it['enroll_lang'])}],
                                indic_factory(), get_words)[0]
                if not tr['text'].strip():
                    raise ValueError('the enrollment transcript is empty')
                if model is None:
                    model = load_model(sp['omnivoice'], C.ADAPTER_BETA, device=device)
                prompts[pk] = model.create_voice_clone_prompt(ref_audio=audio, ref_text=tr['text'])
            y = finish(generate_long(model, it['text'], it['lang'], prompts[pk], s, speed=speed)[0], it, s)
            how = 'F1 enrollment-only prompt'
        except Exception as err:                     # noqa: BLE001
            print(f'  F1 failed for {safe(it["key"])} ({type(err).__name__}: {err})', flush=True)
            try:
                if model is None:
                    model = load_model(sp['omnivoice'], C.ADAPTER_BETA, device=device)
                y = finish(generate_long(model, it['text'], it['lang'], donor_prompt(it['lang']), s, speed=speed)[0],
                           it, s)
                how = 'F2 fixed donor voice'
            except Exception as err2:                # noqa: BLE001
                print(f'  F2 failed for {safe(it["key"])} ({type(err2).__name__}: {err2})', flush=True)
                y = silence_for(it['text'])
        Path(it['out']).parent.mkdir(parents=True, exist_ok=True)
        write_pcm16(it['out'], np.asarray(y, dtype=np.float32))
        print(f'  FALLBACK {safe(it["key"])}: {how} (normal path: {reasons[it["key"]]})', flush=True)
        log.append({'key': it['key'], 'fallback': how, 'reason': reasons[it['key']]})
    work.mkdir(parents=True, exist_ok=True)
    (work / 'fallbacks.json').write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print(f'{system}: {len(log)} of the items used the fallback (listed in {work / "fallbacks.json"}); every item '
          'has an output', flush=True)
