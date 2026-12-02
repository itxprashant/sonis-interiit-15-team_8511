"""Stage 2 -- ASR on every clip of the pool, before any filter.

Two back-ends (config.LANGUAGES picks one per language):

* canary   indic-transcribe-core / -flex (Canary architecture). Beam search with 10 beams; all 10 candidates are
           returned with their raw log-probability (sum of the normalised token log-probabilities, end token included)
           and the hypothesis with the HIGHEST RAW LOG-PROBABILITY is selected (ties: the better beam rank).
           Confidence = that raw log-probability / its number of generated tokens. Native script, language fixed.
           The decoding code is the 490 h pipeline's IndicCoreASR.transcribe_candidates, unchanged.
* sravaani SraVaani-1.0 (FastConformer TDT). Its own greedy decoding, unchanged, which additionally records the
           log-probability of every emitted token; confidence = their mean. The text is identical to the model's
           own transcribe() (checked on sample clips when the decoder was written).

Input audio: the amplitude-processed WAV, or the prepared WAV for the few clips the amplitude step removed (so every
clip has a transcript). Clips longer than 30 s are recorded as errors (Vaani Part 1 pools have none).

    python -m src.asr.asr --language Bhojpuri --k 3 --n 160     # one worker: clips k, k+n, ... of audio.csv
    python -m src.asr.asr --language Bhojpuri --merge           # -> work/bhojpuri/asr.csv

Each worker appends to work/<lang>/asr/worker_<k>of<n>.jsonl, so a killed job resumes where it stopped.
"""
import argparse
import json
import math
import sys
from pathlib import Path

from include import config as C
from include.fileio import Journal, read_csv, require, shard, write_csv, write_json

ASR_FIELDS = ['idx', 'asr_status', 'asr_error', 'hypothesis', 'rank1_hypothesis', 'selected_rank', 'raw_logprob',
              'n_tokens', 'mean_logprob']


def audio_for_asr(row):
    return row['amp_path'] if row['amp_status'] == 'kept' else row['prepared_path']


class CanaryBeamASR:
    """indic-transcribe-core / -flex with scored beam candidates (the 490 h pipeline's adapter)."""

    def __init__(self, model_dir, threads=2, beams=C.ASR_BEAMS):
        import inspect
        import torch
        torch.set_num_threads(threads)
        self.torch, self.beams = torch, beams
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sys.path.insert(0, str(model_dir))
        from indic_transcribe import IndicTranscribe
        params = inspect.signature(IndicTranscribe.from_pretrained).parameters
        kwargs = {'device': self.device} if 'device' in params else {}
        if 'max_seconds' in params:
            kwargs['max_seconds'] = C.ASR_MAX_SECONDS
        self.asr = IndicTranscribe.from_pretrained(str(model_dir), **kwargs)
        modules = [self.asr] if isinstance(self.asr, torch.nn.Module) else [
            v for v in vars(self.asr).values() if isinstance(v, torch.nn.Module)]
        for module in modules:
            module.to(self.device).eval()
        if hasattr(self.asr, 'device'):
            self.asr.device = self.device
        if hasattr(self.asr, 'max_seconds'):
            self.asr.max_seconds = C.ASR_MAX_SECONDS

    def candidates(self, audio, language):
        import soundfile as sf
        if sf.info(audio).duration > C.ASR_MAX_SECONDS:
            raise ValueError(f'clip longer than {C.ASR_MAX_SECONDS} s')
        with self.torch.inference_mode():
            wav = self.asr._load(str(audio))
            feats, mask = self.asr._features(wav)
            prompt = self.asr.tokenizer.encode_prompt(language, itn=False, romanized=False)   # native script
            ids = self.torch.tensor([prompt], device=self.device)
            gen = self.asr.model.generate(
                input_features=feats, attention_mask=mask, decoder_input_ids=ids,
                max_new_tokens=C.ASR_MAX_NEW_TOKENS, num_beams=self.beams, num_return_sequences=self.beams,
                do_sample=False, return_dict_in_generate=True, output_scores=True)
        token_lp = self.asr.model.compute_transition_scores(gen.sequences, gen.scores, gen.beam_indices,
                                                            normalize_logits=True)
        raw = token_lp.sum(dim=1)
        counts = token_lp.ne(0).sum(dim=1)        # HF pads finished beams with 0; count scored tokens incl. EOS
        out = []
        for rank, (seq, score, lp, n) in enumerate(zip(gen.sequences, gen.sequences_scores, raw, counts), 1):
            text = self.asr.tokenizer.decode(self.asr.tokenizer.strip_prompt_and_trim(seq.tolist(), prompt)).strip()
            out.append({'rank': rank, 'hypothesis': text, 'score': float(score),
                        'raw_log_probability': float(lp), 'generated_token_count': int(n)})
        return out

    def transcribe(self, audio, language):
        cands = self.candidates(audio, language)
        best = max(cands, key=lambda c: (c['raw_log_probability'], -c['rank']))
        n = best['generated_token_count']
        return {'hypothesis': best['hypothesis'], 'rank1_hypothesis': cands[0]['hypothesis'],
                'selected_rank': best['rank'], 'raw_logprob': best['raw_log_probability'], 'n_tokens': n,
                'mean_logprob': best['raw_log_probability'] / n if n else float('nan'),
                'candidates': cands}


class SraVaaniGreedyASR:
    """SraVaani-1.0 greedy TDT decoding (the model's own loop) that also records each emitted token's log-prob."""

    def __init__(self, model_dir):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True,
                                               local_files_only=True).to(self.device).eval()
        self.model._ensure_loaded()
        self.code = sys.modules[type(self.model).__module__]      # its _read_audio / _resample helpers
        self.sp = self.model._get_tokenizer()

    def _greedy(self, enc_out, T):
        """modeling_sravaani.SraVaaniTDTModel._greedy_one, plus log p(token) for every emitted token."""
        torch, m = self.torch, self.model
        cfg, dev = m.config, m._anchor.device
        nd, blank, durs = cfg.num_durations, cfg.blank_id, cfg.durations
        h = torch.zeros(cfg.pred_rnn_layers, 1, cfg.pred_hidden, device=dev, dtype=m._io_dtype)
        c = torch.zeros(cfg.pred_rnn_layers, 1, cfg.pred_hidden, device=dev, dtype=m._io_dtype)
        last, toks, lps = blank, [], []
        tlen = torch.ones(1, dtype=torch.int32, device=dev)
        t = 0
        while t < T:
            f = enc_out.narrow(2, t, 1)
            added, need = 0, True
            while need and added < cfg.max_symbols:
                tgt = torch.tensor([[last]], dtype=torch.int32, device=dev)
                logits, _, h2, c2 = m.decoder_joint(f, tgt, tlen, h, c)
                logits = logits[0, 0, 0]
                token_logits = logits[:-nd]
                k = int(token_logits.argmax().item())
                skip = durs[int(logits[-nd:].argmax().item())]
                if k != blank:
                    toks.append(k)
                    lps.append(float(torch.log_softmax(token_logits.float(), dim=-1)[k].item()))
                    h, c, last = h2, c2, k
                added += 1
                t += skip
                need = (skip == 0)
            if added == cfg.max_symbols:
                t += 1
        return toks, lps

    def transcribe(self, audio, language=None):
        torch, m = self.torch, self.model
        wav, sr = self.code._read_audio(str(audio))
        if wav.shape[0] / sr > C.ASR_MAX_SECONDS:
            raise ValueError(f'clip longer than {C.ASR_MAX_SECONDS} s')
        if sr != int(m.config.sample_rate):
            wav = self.code._resample(wav, sr, int(m.config.sample_rate))
        with torch.no_grad():
            feats, lens = m.extract_features(wav.unsqueeze(0), torch.tensor([wav.shape[0]]))
            out = m.forward(feats, lens)
            toks, lps = self._greedy(out.last_hidden_state[0:1], int(out.encoder_lengths[0].item()))
        text = self.sp.decode(toks)
        n = len(lps)
        return {'hypothesis': text, 'rank1_hypothesis': text, 'selected_rank': 1, 'raw_logprob': sum(lps),
                'n_tokens': n, 'mean_logprob': sum(lps) / n if n else float('nan'), 'candidates': None}


def load_backend(language):
    backend, model, _ = C.LANGUAGES[language]['asr']
    folder = C.MODELS[model][0]
    require(folder, hint='download the models first (python tools/download.py models; README, "Models and data")')
    return CanaryBeamASR(folder) if backend == 'canary' else SraVaaniGreedyASR(folder)


def run_worker(language, k, n, limit=None):
    out = C.lang_dir(language)
    _, rows = read_csv(out / 'audio.csv')
    rows = shard(rows, k, n)[:limit]
    journal = Journal(out / 'asr' / f'worker_{k:04d}of{n:04d}.jsonl')
    todo = [r for r in rows if r['idx'] not in journal.done]
    print(f'{language} ASR worker {k}/{n}: {len(rows)} clips, {len(todo)} to do', flush=True)
    if not todo:
        return
    code = C.LANGUAGES[language]['asr'][2]
    asr = load_backend(language)
    for i, row in enumerate(todo, 1):
        rec = {'idx': row['idx'], 'asr_status': 'ok', 'asr_error': ''}
        try:
            rec.update(asr.transcribe(Path(audio_for_asr(row)), code))
        except Exception as e:                     # recorded, and reported again at merge time
            rec.update(asr_status='error', asr_error=f'{type(e).__name__}: {e}')
            if asr.torch.cuda.is_available():
                asr.torch.cuda.empty_cache()
        journal.add(rec)
        if i % 100 == 0:
            print(f'  {i}/{len(todo)}', flush=True)
    journal.close()


def median_of(values, n):
    """The summary's 'mean_logprob_median', unchanged from the production runs: element n // 2 (n = all clips) of the
    sorted non-NaN values. When empty hypotheses leave fewer than n // 2 + 1 values, NaN instead of an IndexError."""
    v = sorted(x for x in values if not math.isnan(x))
    return v[n // 2] if n // 2 < len(v) else float('nan')


def merge(language):
    out = C.lang_dir(language)
    _, audio = read_csv(out / 'audio.csv')
    done = {}
    for path in sorted((out / 'asr').glob('worker_*.jsonl')):
        done.update(Journal(path).done)
    missing = [r['idx'] for r in audio if r['idx'] not in done]
    failed = [i for i, rec in done.items() if rec['asr_status'] != 'ok']
    if missing or failed:
        raise SystemExit(f'ASR incomplete: {len(missing)} clips missing, {len(failed)} failed '
                         f'(e.g. {(missing or failed)[:3]}); resubmit the workers')
    rows = [done[r['idx']] for r in audio]
    if not rows:
        raise SystemExit(f'{language}: audio.csv has no clips; nothing to merge')
    write_csv(out / 'asr.csv', ASR_FIELDS, rows)
    write_json(out / 'asr_summary.json', {
        'clips': len(rows), 'model': C.LANGUAGES[language]['asr'],
        'empty_hypotheses': sum(not r['hypothesis'].strip() for r in rows),
        'mean_logprob_median': median_of((float(r['mean_logprob']) for r in rows), len(rows))})
    print(f'{language}: {len(rows)} transcripts -> {out / "asr.csv"}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n', type=int, default=1)
    p.add_argument('--limit', type=int, help='first clips of the slice only (smoke test)')
    p.add_argument('--merge', action='store_true')
    a = p.parse_args()
    if not 0 <= a.k < a.n:
        p.error(f'need 0 <= --k < --n, got --k {a.k} --n {a.n}')
    merge(a.language) if a.merge else run_worker(a.language, a.k, a.n, a.limit)


if __name__ == '__main__':
    main()
