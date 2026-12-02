"""IndicTranscribe model adapter and resumable per-worker beam inference."""
import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path

from .checkpoint import atomic_json, resume_rows

DEFAULT_MODEL = 'bodhan-ai/indic-transcribe-core'
OUTPUT_COLUMNS = ['hypothesis', 'asr_language', 'asr_status', 'asr_error']

class IndicCoreASR:
    def __init__(self, model=DEFAULT_MODEL, device='auto', local_files_only=False,
                 max_seconds=30., max_new_tokens=512, threads=2, num_beams=1,
                 top_h=None, seed=42, num_candidates=1):
        import torch
        from huggingface_hub import snapshot_download

        if threads < 1 or max_seconds <= 0 or max_new_tokens < 1 or num_beams < 1:
            raise ValueError('threads, max_seconds, max_new_tokens and num_beams must be positive')
        if top_h is not None and not (0 < top_h <= 1):
            raise ValueError('top_h must be in (0, 1]')
        if top_h is not None and num_beams != 1:
            raise ValueError('top_h sampling requires num_beams=1')
        if not 1 <= num_candidates <= num_beams:
            raise ValueError('num_candidates must be between 1 and num_beams')
        torch.set_num_threads(threads)
        self.torch = torch
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        path = Path(model).expanduser()
        self.model_dir = path.resolve() if path.is_dir() else Path(snapshot_download(
            model, local_files_only=local_files_only))
        sys.path.insert(0, str(self.model_dir))
        from indic_transcribe import IndicTranscribe
        params = inspect.signature(IndicTranscribe.from_pretrained).parameters
        kwargs = {'device': self.device} if 'device' in params else {}
        if 'max_seconds' in params:
            kwargs['max_seconds'] = max_seconds
        self.asr = IndicTranscribe.from_pretrained(str(self.model_dir), **kwargs)
        # Older wrappers may not accept device in from_pretrained.
        modules = [self.asr] if isinstance(self.asr, torch.nn.Module) else [
            v for v in vars(self.asr).values() if isinstance(v, torch.nn.Module)]
        if not modules:
            raise RuntimeError('Cannot verify ASR model device: no torch module exposed')
        for module in modules:
            module.to(self.device).eval()
        if hasattr(self.asr, 'device'):
            self.asr.device = self.device
        if hasattr(self.asr, 'max_seconds'):
            self.asr.max_seconds = max_seconds
        self.max_seconds, self.max_new_tokens = max_seconds, max_new_tokens
        self.num_beams, self.top_h, self.seed = num_beams, top_h, seed
        self.num_candidates = num_candidates

    def transcribe(self, audio, language):
        import soundfile as sf
        info = sf.info(audio)
        if info.duration > self.max_seconds:
            raise ValueError(f'Clip is {info.duration:.2f}s; --max-seconds is {self.max_seconds}. '
                             'Long audio needs explicit segmentation before ASR.')
        with self.torch.inference_mode():
            # The model wrapper passes these through to Transformers generate().
            # Beam search preserves alternative token paths; top_h samples from
            # a distribution trimmed by its entropy budget.
            options = {'max_new_tokens': self.max_new_tokens, 'num_beams': self.num_beams,
                       'do_sample': self.top_h is not None}
            if self.top_h is not None:
                options['top_h'] = self.top_h
                self.torch.manual_seed(self.seed)
            text = self.asr(str(audio), lang=language, **options)
        if isinstance(text, (list, tuple)):
            text = text[0]
        if not isinstance(text, str):
            raise TypeError('Recognizer returned a non-string transcript')
        return text.strip()

    def transcribe_candidates(self, audio, language):
        """Return beams with length-adjusted scores and raw joint log-probabilities.

        Raw log-probability sums normalized generated-token transition scores.
        It conditions on the audio and fixed language prompt, and includes the
        generated stop token when present. It is available only for returned beams.
        """
        if self.num_candidates == 1:
            return [{'rank': 1, 'hypothesis': self.transcribe(audio, language), 'score': None}]
        import soundfile as sf
        info = sf.info(audio)
        if info.duration > self.max_seconds:
            raise ValueError(f'Clip is {info.duration:.2f}s; --max-seconds is {self.max_seconds}')
        with self.torch.inference_mode():
            wav = self.asr._load(str(audio))
            feats, mask = self.asr._features(wav)
            prompt = self.asr.tokenizer.encode_prompt(language, itn=False, romanized=False)
            ids = self.torch.tensor([prompt], device=self.device)
            generated = self.asr.model.generate(
                input_features=feats, attention_mask=mask, decoder_input_ids=ids,
                max_new_tokens=self.max_new_tokens, num_beams=self.num_beams,
                num_return_sequences=self.num_candidates, do_sample=False,
                return_dict_in_generate=True, output_scores=True)
        sequences = generated.sequences
        scores = generated.sequences_scores
        if len(sequences) != self.num_candidates or scores is None or len(scores) != len(sequences):
            raise RuntimeError('Model did not return the requested beam candidates and scores')
        if generated.beam_indices is None or not generated.scores:
            raise RuntimeError('Model did not expose the token scores needed for raw probabilities')
        token_log_probabilities = self.asr.model.compute_transition_scores(
            sequences, generated.scores, generated.beam_indices, normalize_logits=True)
        raw_log_probabilities = token_log_probabilities.sum(dim=1)
        # Hugging Face pads transition scores beyond each beam's generated end
        # with zero. Count only scored generated tokens, including EOS.
        generated_token_counts = token_log_probabilities.ne(0).sum(dim=1)
        candidates = []
        for rank, (sequence, score, raw_log_probability, token_count) in enumerate(
                zip(sequences, scores, raw_log_probabilities, generated_token_counts), 1):
            text = self.asr.tokenizer.decode(
                self.asr.tokenizer.strip_prompt_and_trim(sequence.tolist(), prompt)).strip()
            candidates.append({'rank': rank, 'hypothesis': text, 'score': float(score),
                               'raw_log_probability': float(raw_log_probability),
                               'generated_token_count': int(token_count)})
        return candidates


def language_for(row, language='from-lid', fallback='bho'):
    value = (row.get('language') or fallback) if language == 'from-lid' else language
    return {'hindi': 'hi', 'bhojpuri': 'bho'}.get(value.lower(), value.lower())


def write_results(path, fields, rows):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(records, output, recognizer, language='from-lid', fallback_language='bho',
        resume=False, model_settings=None, num_candidates=1, checkpoint_every=1):
    output = Path(output).resolve()
    config = output.with_suffix(output.suffix + '.config.json')
    if any(set(r) & set(OUTPUT_COLUMNS) for r in records):
        raise ValueError('Input contains reserved ASR output columns')
    if num_candidates < 1:
        raise ValueError('num_candidates must be positive')
    if checkpoint_every < 1:
        raise ValueError('checkpoint_every must be positive')
    fields = list(dict.fromkeys(k for row in records for k in row)) + OUTPUT_COLUMNS
    if num_candidates > 1:
        fields.append('beam_candidates_json')
    serialized = json.dumps(records, sort_keys=True, ensure_ascii=False).encode()
    settings = {'input_records_sha256': hashlib.sha256(serialized).hexdigest(),
                'audio_file_stats': {r['audio_path']: [Path(r['audio_path']).stat().st_size,
                                                       Path(r['audio_path']).stat().st_mtime_ns]
                                     for r in records if Path(r['audio_path']).is_file()},
                'language': language, 'fallback_language': fallback_language,
                'model_settings': model_settings or {}}
    journal = output.with_suffix('.jsonl')
    if (output.exists() or journal.exists()) and not resume:
        raise FileExistsError(f'{output} checkpoint exists; use --resume')
    if (output.exists() or journal.exists()) and not config.exists():
        raise ValueError('ASR checkpoint lacks run settings')
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError('Resume input, audio files or ASR settings changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(config, settings)
    previous = {}
    if output.exists() and not journal.exists():
        with output.open(encoding='utf-8-sig', newline='') as stream:
            previous = {(r['split'], r['idx']): r for r in csv.DictReader(stream)}
    def process(row):
        old = previous.get((row['split'], row['idx']))
        if old and old['asr_status'] == 'ok':
            return old
        lang = language_for(row, language, fallback_language)
        result = {**row, 'asr_language': lang, 'hypothesis': '', 'asr_status': 'error', 'asr_error': ''}
        try:
            if num_candidates > 1:
                candidates = recognizer.transcribe_candidates(Path(row['audio_path']), lang)
                if len(candidates) != num_candidates:
                    raise ValueError('Recognizer returned the wrong candidate count')
                result['hypothesis'] = candidates[0]['hypothesis']
                result['beam_candidates_json'] = json.dumps(candidates, ensure_ascii=False)
            else:
                result['hypothesis'] = recognizer.transcribe(Path(row['audio_path']), lang)
            result['asr_status'] = 'ok'
        except Exception as error:
            result['asr_error'] = f'{type(error).__name__}: {error}'
            if hasattr(recognizer, 'torch') and recognizer.torch.cuda.is_available():
                recognizer.torch.cuda.empty_cache()
        return result
    results = list(resume_rows(records, journal, settings, process, status_field='asr_status'))
    write_results(output, fields, results)
    if num_candidates > 1:
        nbest_rows = [
            {'split': r['split'], 'idx': r['idx'], 'file': r['file'],
             'rank': c['rank'], 'hypothesis': c['hypothesis'], 'score': c['score']}
            for r in results if r.get('asr_status') == 'ok'
            for c in json.loads(r['beam_candidates_json'])]
        write_results(output.with_name('nbest.csv'),
                      ['split', 'idx', 'file', 'rank', 'hypothesis', 'score'], nbest_rows)
    return results
