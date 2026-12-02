"""Apply frozen spelling rules and ByT5, then retain a confidence-ranked fraction."""
import argparse
import csv
import hashlib
from collections import Counter
import json
import math
from pathlib import Path

from .checkpoint import atomic_json

from .post_asr_core import ByT5Corrector, Conventions, char_dist, gate, validate_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / 'model_final/byt5/byt5_best'
DEFAULT_WORK = ROOT / 'model_final/byt5/artifacts'


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], list(reader)


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


POST_ASR_FIELDS = ['postasr_3a', 'postasr_byt5', 'postasr_final', 'processed_hypothesis',
                   'postasr_status', 'byt5_status', 'byt5_change_fraction', 'byt5_accepted',
                   'postprocess_position_1based', 'postprocess_applied']


def run_byt5(source, out_dir, model, work=DEFAULT_WORK, chunk_size=64, batch=4,
        maxlen=768, device='auto', postprocess_mode='odd'):
    if postprocess_mode not in ('all', 'odd'):
        raise ValueError('postprocess-mode must be all or odd')
    if chunk_size < 1 or batch < 1 or maxlen < 2:
        raise ValueError('chunk-size and batch must be positive; maxlen >= 2')
    source, out, work = Path(source).resolve(), Path(out_dir).resolve(), Path(work).resolve()
    model = validate_model(model)
    fields, rows = read_csv(source)
    if not rows or not {'split', 'idx', 'hypothesis', 'asr_status'} <= set(fields):
        raise ValueError('Expected selected ASR CSV with split, idx, hypothesis and status')
    if set(fields) & set(POST_ASR_FIELDS):
        raise ValueError('Input already has post-ASR output fields')
    ids = [(r['split'], r['idx']) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate split/idx identifiers')
    if any(r['asr_status'] != 'ok' for r in rows):
        raise ValueError('ASR input contains failed rows')
    conventions_path, cap_path = work / 'conv3a.json', work / 'cap.json'
    conventions = Conventions.load(conventions_path)
    tau = json.loads(cap_path.read_text())['tau']
    if tau is None or not 0 <= tau <= 1:
        raise ValueError('A valid ByT5 change cap is required')
    weight = next(iter(sorted(model.glob('*.safetensors'))), None)
    if weight is None:
        weight = next(iter(sorted(model.glob('pytorch_model*.bin'))))
    config = {'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'input_rows': len(rows), 'model': str(model),
              'model_weights_size_mtime_ns': [weight.stat().st_size, weight.stat().st_mtime_ns],
              'conventions_sha256': hashlib.sha256(conventions_path.read_bytes()).hexdigest(),
              'cap_sha256': hashlib.sha256(cap_path.read_bytes()).hexdigest(),
              'chunk_size': chunk_size, 'batch': batch, 'maxlen': maxlen, 'tau': tau,
              'postprocess_mode': postprocess_mode, 'position_basis': 'one_based_ASR_input_order'}
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Input, checkpoint or settings changed; use a new output directory')
    atomic_json(config_path, config)
    chunk_dir = out / 'chunks'
    chunk_dir.mkdir(exist_ok=True)
    output_fields = fields + POST_ASR_FIELDS
    corrector = None
    all_rows = []
    for start in range(0, len(rows), chunk_size):
        part = rows[start:start + chunk_size]
        chunk_path = chunk_dir / f'chunk_{start // chunk_size:05d}.csv'
        if chunk_path.exists():
            existing_fields, done = read_csv(chunk_path)
            if existing_fields != output_fields or len(done) != len(part) or [
                (r['split'], r['idx']) for r in done] != [
                (r['split'], r['idx']) for r in part]:
                raise ValueError(f'Invalid saved chunk: {chunk_path}')
        else:
            indices = [i for i in range(len(part)) if postprocess_mode == 'all' or (start + i + 1) % 2 == 1]
            if indices and corrector is None:
                corrector = ByT5Corrector(model, device=device, batch=batch, maxlen=maxlen)
                print(f'loaded ByT5 on {corrector.device}', flush=True)
            inputs = [conventions.apply(part[i]['hypothesis']) for i in indices]
            candidates = corrector.correct(inputs) if indices else []
            corrections = dict(zip(indices, zip(inputs, candidates)))
            done = []
            for i, row in enumerate(part):
                position = start + i + 1
                if i not in corrections:
                    done.append({**row, 'postasr_3a': row['hypothesis'], 'postasr_byt5': '',
                                 'postasr_final': row['hypothesis'], 'processed_hypothesis': row['hypothesis'],
                                 'postasr_status': 'skipped_even_position', 'byt5_status': 'skipped_even_position',
                                 'byt5_change_fraction': 0.0, 'byt5_accepted': False,
                                 'postprocess_position_1based': position, 'postprocess_applied': False})
                    continue
                inp, (candidate, status) = corrections[i]
                fraction = char_dist(inp, candidate)
                accepted = status == 'generated' and bool(candidate) and fraction <= tau
                final = gate(inp, candidate, tau) if accepted else inp
                done.append({**row, 'postasr_3a': inp, 'postasr_byt5': candidate,
                             'postasr_final': final, 'processed_hypothesis': final,
                             'postasr_status': 'ok', 'byt5_status': status,
                             'byt5_change_fraction': fraction,
                             'byt5_accepted': accepted, 'postprocess_position_1based': position,
                             'postprocess_applied': True})
            write_csv(chunk_path, output_fields, done)
        all_rows.extend(done)
        print(f'post-ASR {len(all_rows)}/{len(rows)}', flush=True)
    output = out / 'results.csv'
    write_csv(output, output_fields, all_rows)
    summary = {'rows': len(all_rows), 'model': str(model), 'cap': tau,
               'postprocess_mode': postprocess_mode,
               'postprocessed_rows': sum(r['postprocess_applied'] in (True, 'True') for r in all_rows),
               'device': corrector.device if corrector is not None else 'resumed_complete',
               'byt5_statuses': dict(Counter(r['byt5_status'] for r in all_rows)),
               'byt5_accepted': sum(r['byt5_accepted'] in (True, 'True') for r in all_rows),
               'changed_from_asr': sum(r['hypothesis'] != r['postasr_final'] for r in all_rows),
               'references_used_for_inference': False,
               'output_csv': str(output)}
    atomic_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary



def retain_top(processed_csv, initial_manifest, output_csv, fraction):
    """Keep ceil(fraction * original input count), bounded by survivors.

    Ranking uses mean generated-token log probability of the selected ASR beam.
    The selected beam itself was chosen by highest *raw* joint log probability.
    """
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('--top-fraction must be in (0, 1]')
    _, original = read_csv(initial_manifest)
    fields, rows = read_csv(processed_csv)
    required = {'split', 'idx', 'selected_raw_log_probability',
                'selected_generated_token_count', 'processed_hypothesis'}
    if not required <= set(fields):
        raise ValueError(f'Post-ASR CSV lacks {sorted(required - set(fields))}; rerun ASR with token counts')
    original_ids = {(r['split'], r['idx']) for r in original}
    if len(original_ids) != len(original) or len({(r['split'], r['idx']) for r in rows}) != len(rows):
        raise ValueError('Duplicate original clip IDs')
    if any((r['split'], r['idx']) not in original_ids for r in rows):
        raise ValueError('Post-ASR rows include clips absent from the initial dataset')
    if not original:
        raise ValueError('Initial input manifest is empty')
    for row in rows:
        count = int(row['selected_generated_token_count'])
        if count < 1:
            raise ValueError(f'Invalid generated token count for {row["split"]}/{row["idx"]}')
        score = float(row['selected_raw_log_probability']) / count
        if not math.isfinite(score):
            raise ValueError('Nonfinite normalized log probability')
        row['mean_log_probability_per_token'] = score
    target = math.ceil(fraction * len(original))
    ranked = sorted(enumerate(rows), key=lambda item: (-item[1]['mean_log_probability_per_token'],
                                                       item[0]))
    selected = [row for _, row in ranked[:target]]
    write_csv(output_csv, fields + ['mean_log_probability_per_token'], selected)
    summary = {'initial_input_clips': len(original),
               'initial_transcribed_clips': sum(bool(r.get('reference', '').strip()) for r in original),
               'surviving_post_asr_clips': len(rows),
               'target_fraction': fraction, 'target_count': target, 'output_count': len(selected),
               'shortfall_from_target': max(0, target - len(selected)),
               'rank': 'selected_raw_log_probability / selected_generated_token_count',
               'output_csv': str(Path(output_csv).resolve())}
    Path(output_csv).with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def run(asr_csv, initial_manifest, out_dir, fraction=0.8, model=DEFAULT_MODEL,
        work=DEFAULT_WORK, chunk_size=64, batch=4, maxlen=768, device='auto', postprocess_mode='odd'):
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('--top-fraction must be in (0, 1]')
    fields, rows = read_csv(asr_csv)
    if not {'selected_raw_log_probability', 'selected_generated_token_count'} <= set(fields):
        raise ValueError('ASR selection lacks token counts; rerun beam inference with the updated ASR code')
    if any(not row['selected_generated_token_count'] for row in rows):
        raise ValueError('ASR selection contains a beam without a generated token count')
    out_dir = Path(out_dir).resolve()
    run_byt5(asr_csv, out_dir, model, work, chunk_size, batch, maxlen, device, postprocess_mode)
    return retain_top(out_dir / 'results.csv', initial_manifest,
                      out_dir / 'selected.csv', fraction)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('asr_csv', type=Path)
    p.add_argument('--initial-manifest', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--top-fraction', type=float, default=0.8)
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    p.add_argument('--work', type=Path, default=DEFAULT_WORK)
    p.add_argument('--chunk-size', type=int, default=64)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--maxlen', type=int, default=768)
    p.add_argument('--device', default='auto')
    p.add_argument('--postprocess-mode', choices=['odd', 'all'], default='odd')
    a = p.parse_args(argv)
    print(json.dumps(run(a.asr_csv, a.initial_manifest, a.out_dir,
                         a.top_fraction, a.model, a.work, a.chunk_size,
                         a.batch, a.maxlen, a.device, a.postprocess_mode), indent=2))


if __name__ == '__main__':
    main()
