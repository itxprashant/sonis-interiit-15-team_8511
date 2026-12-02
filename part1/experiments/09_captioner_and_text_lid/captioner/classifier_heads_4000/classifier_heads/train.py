"""Cache frozen IndicTranscribe encoder features and fit three linear heads.

Labels are captioner pseudo-labels, not human ground truth. Unknown labels are
excluded independently per task. Missing training classes disable that head.
Speaker-grouped train/validation/test ratios target 70/15/15; achieved ratios
are reported because indivisible speaker groups may prevent exact counts.
"""
import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

from .common import LABELS, atomic_json, configuration, digest, read_csv, read_jsonl


def make_split(rows, seed):
    names = sorted({r['speaker_key'] for r in rows})
    if len(names) < 3:
        raise ValueError('Need at least three speaker groups for a speaker-disjoint split')
    group_index = {name: i for i, name in enumerate(names)}
    group = np.array([group_index[r['speaker_key']] for r in rows])
    counts = np.bincount(group, minlength=len(names))
    features = np.zeros((len(names), sum(map(len, LABELS.values()))))
    column = 0
    for task, classes in LABELS.items():
        for label in classes:
            np.add.at(features[:, column], group, [r.get(task) == label for r in rows])
            column += 1
    total = features.sum(0)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(2000):
        order = rng.permutation(len(names))
        cumulative = np.cumsum(counts[order])
        a = int(np.argmin(abs(cumulative[:-2] - .7 * len(rows)))) + 1
        b = a + int(np.argmin(abs(cumulative[a:-1] - .85 * len(rows)))) + 1
        boundaries = (order[:a], order[a:b], order[b:])
        sizes = np.array([counts[x].sum() for x in boundaries]) / len(rows)
        per_class = np.array([features[x].sum(0) for x in boundaries])
        fractions = per_class / np.maximum(total, 1)
        score = 10 * abs(sizes - [.7, .15, .15]).sum()
        score += abs(fractions[:, total > 0] - np.array([.7, .15, .15])[:, None]).mean()
        score += 20 * ((per_class[0] == 0) & (total > 0)).sum()
        if best is None or score < best[0]:
            assignment = np.empty(len(names), dtype=int)
            for i, boundary in enumerate(boundaries):
                assignment[boundary] = i
            best = score, assignment[group]
    return best[1]


def extract_features(rows, model_path, output):
    import inspect
    import torch
    config = {'rows': [[r['idx'], r['audio_path'], Path(r['audio_path']).stat().st_size,
                        Path(r['audio_path']).stat().st_mtime_ns] for r in rows],
              'model': str(model_path.resolve()), 'config_sha256': digest(model_path / 'config.json'),
              'weights': [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(model_path.glob('*.safetensors'))],
              'pooling': 'valid_encoder_frames_mean_std_unbiased_false', 'dimension': 2048}
    configuration(output / 'features_config.json', config)
    folder = output / 'features'
    folder.mkdir(exist_ok=True)
    recognizer = None
    vectors = []
    for i, row in enumerate(rows):
        target = folder / f'{int(row["idx"]):06d}.npy'
        if target.exists():
            vector = np.load(target, allow_pickle=False)
        else:
            if recognizer is None:
                sys.path.insert(0, str(model_path.resolve()))
                from indic_transcribe import IndicTranscribe
                kwargs = {'device': 'cuda'} if 'device' in inspect.signature(IndicTranscribe.from_pretrained).parameters else {}
                recognizer = IndicTranscribe.from_pretrained(str(model_path), **kwargs)
                recognizer.model.to('cuda').eval().requires_grad_(False)
                if isinstance(recognizer.fe, torch.nn.Module):
                    recognizer.fe.to('cuda').eval().requires_grad_(False)
                recognizer.device = 'cuda'
            with torch.inference_mode():
                wav = recognizer._load(row['audio_path'])
                feats, mask = recognizer._features(wav)
                encoded = recognizer.model.get_encoder()(input_features=feats, attention_mask=mask)
                valid = encoded.last_hidden_state[0, :int(encoded.lengths[0])].float()
                vector = torch.cat([valid.mean(0), valid.std(0, unbiased=False)]).cpu().numpy()
            temporary = target.with_suffix('.npy.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, vector, allow_pickle=False)
            temporary.replace(target)
        if vector.shape != (2048,) or not np.isfinite(vector).all():
            raise ValueError(f'Invalid encoder features: {target}')
        vectors.append(vector)
        if i == 0 or (i + 1) % 100 == 0:
            print(f'encoder {i + 1}/{len(rows)}', flush=True)
    del recognizer
    torch.cuda.empty_cache()
    return np.stack(vectors)


def main():
    import torch
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    p.add_argument('--labels', type=Path, default=Path('labels.jsonl'))
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('training'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=200)
    a = p.parse_args()
    if a.epochs < 1:
        p.error('epochs must be positive')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError('Run feature extraction inside a GPU allocation')
    rows, labels = read_csv(a.manifest), read_jsonl(a.labels)
    if len(rows) != len(labels) or not rows:
        raise ValueError('Captioning must finish before training')
    for row, label in zip(rows, labels):
        if (row['idx'], row['audio_path']) != (label['idx'], label['audio_path']):
            raise ValueError('Label/manifest mismatch')
        row.update({task: label.get(task, 'unclear') for task in LABELS})
    a.out.mkdir(parents=True, exist_ok=True)
    configuration(a.out / 'run_config.json', {'manifest_sha256': digest(a.manifest), 'labels_sha256': digest(a.labels),
                  'seed': a.seed, 'epochs': a.epochs, 'heads': LABELS, 'split': 'speaker_grouped_70_15_15',
                  'learning_rate': 0.001, 'weight_decay': 0.01, 'batch_size': 128})
    split = make_split(rows, a.seed)
    split_names = ['train', 'validation', 'test']
    with (a.out / 'split.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]) + ['experiment_split'])
        writer.writeheader()
        writer.writerows({**r, 'experiment_split': split_names[int(s)]} for r, s in zip(rows, split))
    features = extract_features(rows, a.model, a.out)
    mean = features[split == 0].mean(0)
    std = np.maximum(features[split == 0].std(0), 1e-6)
    x = torch.tensor((features - mean) / std, dtype=torch.float32, device='cuda')
    summary = {'clips': len(rows), 'evaluation_target': 'captioner_pseudo_labels_not_human_ground_truth',
               'split_counts': {name: int((split == i).sum()) for i, name in enumerate(split_names)},
               'split_fractions': {name: float((split == i).mean()) for i, name in enumerate(split_names)},
               'architecture': 'frozen_encoder_masked_mean_std_2048_to_linear_heads', 'tasks': {}}
    weights = {}
    for task_id, (task, classes) in enumerate(LABELS.items()):
        torch.manual_seed(a.seed + task_id)
        torch.cuda.manual_seed_all(a.seed + task_id)
        np.random.seed(a.seed + task_id)
        y = np.array([classes.index(r[task]) if r[task] in classes else -1 for r in rows])
        indices = [np.flatnonzero((split == i) & (y >= 0)) for i in range(3)]
        report = {'classes': classes, 'all_label_counts': dict(collections.Counter(r[task] for r in rows)),
                  'split_label_counts': {name: dict(collections.Counter(rows[j][task] for j in ids))
                                         for name, ids in zip(split_names, indices)}}
        counts = np.bincount(y[indices[0]], minlength=len(classes))
        if np.any(counts == 0) or len(indices[1]) == 0:
            report.update(status='skipped_insufficient_classes_or_validation',
                          missing_train_classes=[c for c, n in zip(classes, counts) if n == 0])
            summary['tasks'][task] = report
            atomic_json(a.out / 'metrics.json', summary)
            continue
        target = torch.tensor(y, device='cuda')
        head = torch.nn.Linear(2048, len(classes)).cuda()
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(indices[0]) / (len(classes) * counts),
                                                                dtype=torch.float32, device='cuda'))
        best_score, stale, best = -1.0, 0, None
        for epoch in range(a.epochs):
            head.train()
            order = np.random.permutation(indices[0])
            for start in range(0, len(order), 128):
                batch = torch.tensor(order[start:start + 128], device='cuda')
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(head(x[batch]), target[batch])
                loss.backward()
                optimizer.step()
            head.eval()
            with torch.inference_mode():
                prediction = head(x[indices[1]]).argmax(-1).cpu().numpy()
            score = f1_score(y[indices[1]], prediction, labels=list(range(len(classes))), average='macro', zero_division=0)
            if score > best_score:
                best_score, stale = float(score), 0
                best = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                report['best_epoch'] = epoch + 1
            else:
                stale += 1
            if stale >= 20:
                break
        head.load_state_dict(best)
        weights[task] = best
        report.update(status='trained', validation_macro_f1=best_score)
        majority = int(counts.argmax())
        for split_name, ids in zip(split_names[1:], indices[1:]):
            if not len(ids):
                report[split_name] = {'status': 'no_known_labels'}
                continue
            with torch.inference_mode():
                probabilities = head(x[ids]).softmax(-1).cpu().numpy()
            predicted = probabilities.argmax(-1)
            report[split_name] = {'accuracy': accuracy_score(y[ids], predicted),
                'balanced_accuracy': balanced_accuracy_score(y[ids], predicted),
                'macro_f1': f1_score(y[ids], predicted, labels=list(range(len(classes))), average='macro', zero_division=0),
                'majority_baseline_accuracy': float(np.mean(y[ids] == majority)),
                'classification_report': classification_report(y[ids], predicted, labels=list(range(len(classes))),
                                target_names=classes, output_dict=True, zero_division=0),
                'confusion_matrix': confusion_matrix(y[ids], predicted, labels=list(range(len(classes)))).tolist()}
            with (a.out / f'{task}_{split_name}_predictions.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['idx', 'file', 'captioner_label', 'predicted_label', 'probabilities'])
                writer.writerows([rows[j]['idx'], rows[j]['file'], classes[y[j]], classes[k], json.dumps(prob.tolist())]
                                 for j, k, prob in zip(ids, predicted, probabilities))
        summary['tasks'][task] = report
        atomic_json(a.out / 'metrics.json', summary)
    checkpoint = {'heads': weights, 'labels': LABELS, 'feature_mean': torch.from_numpy(mean),
                  'feature_std': torch.from_numpy(std),
                  'encoder_path': str(a.model.resolve()), 'seed': a.seed}
    temporary = a.out / 'linear_heads.pt.tmp'
    torch.save(checkpoint, temporary)
    temporary.replace(a.out / 'linear_heads.pt')
    atomic_json(a.out / 'metrics.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
