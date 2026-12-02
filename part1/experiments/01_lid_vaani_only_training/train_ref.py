"""Train the Hindi-vs-Bhojpuri audio LID on labels derived from Vaani's HUMAN reference transcripts (grammar markers,
ref_labels.py), using only clips of the transcribed Vaani Bhojpuri pool (both classes from the same districts and
recording setup). PS-compliant: Vaani audio + Vaani text only.

Model: identical to train.py -- frozen CLSRIL-23 pooled features (cached, merge.py 'asrset') -> StandardScaler (train)
-> Linear(1536->2). Class-weighted cross-entropy (weights n/(2*count), for the ~1:5 Hindi:Bhojpuri ratio).
AdamW lr 1e-3, wd 1e-2, batch 256, <= 200 epochs, early stop after 20 epochs without a new best validation balanced
accuracy. Checkpoints: best.pt = best validation BALANCED accuracy (plain accuracy is dominated by the 5x larger
Bhojpuri class); best_acc.pt = best validation accuracy, also reported. Speaker-disjoint 70/15/15 with both classes
spread in proportion (speaker IDs read from the Vaani parquet). Test scored once, after training, and compared on the
same test clips with the Jharkhand-trained model (vaani_jh_v1) and the old filter.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LABELS = ['bhojpuri', 'hindi']
V = Path('<data>/vaani/audio/Bhojpuri')
LID_REPORT = Path('<earlier_run>/vaani_490h/runs/full_1gpu8/lid/lid_report.csv')
RATIOS = np.array([0.70, 0.15, 0.15])
SPLITS = ['train', 'valid', 'test']


def speakers_for(idx):
    rep = pd.read_csv(LID_REPORT, usecols=['idx', 'source_shard', 'source_row']).set_index('idx')
    need = rep.loc[idx]
    spk = {}
    for shard, g in need.groupby('source_shard'):
        ids = pq.read_table(V / shard, columns=['speakerID']).column('speakerID').to_pylist()
        for i, r in zip(g.index, g['source_row']):
            spk[i] = str(ids[int(r)])
    return pd.Series(spk).loc[idx].to_numpy()


def split_speakers(df, seed):
    """Greedy speaker assignment keeping each class near 70/15/15."""
    rng = np.random.default_rng(seed)
    per = df.groupby('speaker')['y'].agg(hi='sum', n='size')
    per['bho'] = per['n'] - per['hi']
    order = per.index.to_numpy()
    rng.shuffle(order)
    totals = np.array([per['bho'].sum(), per['hi'].sum()], dtype=float)
    target = RATIOS[:, None] * totals[None, :]
    cur = np.zeros_like(target)
    assign = {}
    for s in order:
        c = np.array([per.at[s, 'bho'], per.at[s, 'hi']], dtype=float)
        deficit = ((target - cur) / np.maximum(target, 1) * c[None, :]).sum(1)
        k = int(np.argmax(deficit))
        assign[s] = k
        cur[k] += c
    return df['speaker'].map(assign).to_numpy()


def report(y, p):
    acc = float((y == p).mean())
    rec = {c: float(((y == i) & (p == i)).sum() / max((y == i).sum(), 1)) for i, c in enumerate(LABELS)}
    prec = {c: float(((y == i) & (p == i)).sum() / max((p == i).sum(), 1)) for i, c in enumerate(LABELS)}
    po = acc
    pe = sum((y == i).mean() * (p == i).mean() for i in range(2))
    return {'clips': int(len(y)), 'accuracy': acc, 'balanced_accuracy': (rec['bhojpuri'] + rec['hindi']) / 2,
            'cohen_kappa': float((po - pe) / (1 - pe)) if pe < 1 else None,
            'hindi_recall': rec['hindi'], 'hindi_precision': prec['hindi'],
            'bhojpuri_recall': rec['bhojpuri'], 'bhojpuri_precision': prec['bhojpuri'],
            'confusion_rows_true_cols_pred[bhojpuri,hindi]': [[int(((y == i) & (p == j)).sum()) for j in range(2)] for i in range(2)]}


def main():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels', type=Path, required=True, help='ref_labels.csv (ref_labels.py output)')
    p.add_argument('--features', type=Path, required=True, help='folder with asrset.npy + asrset.csv (merge.py)')
    p.add_argument('--encoder', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--scheme', choices=['clear', 'hindi_else_bhojpuri'], default='clear')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    feats = np.load(a.features / 'asrset.npy')
    fidx = pd.read_csv(a.features / 'asrset.csv', usecols=['idx'])['idx'].to_numpy()
    row_of = {int(i): k for k, i in enumerate(fidx)}
    lab = pd.read_csv(a.labels)
    lab['orig_label'] = lab['ref_label']
    if a.scheme == 'clear':
        lab = lab[lab['ref_label'].isin(LABELS)].reset_index(drop=True)
    else:   # 'hindi_else_bhojpuri' (user, 2026-11-25): clear-Hindi transcripts -> hindi, everything else -> bhojpuri
        lab['ref_label'] = np.where(lab['ref_label'] == 'hindi', 'hindi', 'bhojpuri')
    lab['y'] = lab['ref_label'].map({l: i for i, l in enumerate(LABELS)})
    X_all = feats[[row_of[int(i)] for i in lab['idx']]]
    lab['speaker'] = speakers_for(lab['idx'].to_numpy())
    lab['split'] = np.array(SPLITS)[split_speakers(lab, a.seed)]
    spk = lab.groupby('split')['speaker'].apply(set)
    assert not (spk['train'] & spk['valid'] or spk['train'] & spk['test'] or spk['valid'] & spk['test']), 'speaker leak'
    lab.drop(columns=[c for c in lab.columns if c in ('caption',)]).to_csv(a.out / 'split.csv', index=False)

    m = {s: (lab['split'] == s).to_numpy() for s in SPLITS}
    mean, std = X_all[m['train']].mean(0), X_all[m['train']].std(0)
    std = np.where(std < 1e-6, 1.0, std)
    Z = {s: torch.tensor((X_all[m[s]] - mean) / std, dtype=torch.float32) for s in SPLITS}
    Y = {s: torch.tensor(lab.loc[m[s], 'y'].to_numpy()) for s in SPLITS}
    cnt = np.bincount(Y['train'].numpy(), minlength=2)
    weights = torch.tensor(len(Y['train']) / (2 * cnt), dtype=torch.float32)
    head = torch.nn.Linear(1536, 2)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    lossf = torch.nn.CrossEntropyLoss(weight=weights)

    def evaluate(s):
        head.eval()
        with torch.no_grad():
            out = head(Z[s])
            pred = out.argmax(1).numpy()
        y = Y[s].numpy()
        rec = [((y == i) & (pred == i)).sum() / max((y == i).sum(), 1) for i in range(2)]
        return float(lossf(out, Y[s])), float((pred == y).mean()), float(np.mean(rec))

    hist, best, best_acc, stale = [], None, None, 0
    ckpt = lambda ep, vb, va: {'state_dict': {k: v.clone() for k, v in head.state_dict().items()}, 'feature_mean': mean,
                               'feature_std': std, 'labels': LABELS, 'epoch': ep, 'valid_balanced_acc': vb,
                               'valid_acc': va, 'args': {k: str(v) for k, v in vars(a).items()}}
    for ep in range(1, a.epochs + 1):
        head.train()
        perm = torch.randperm(len(Y['train']))
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            loss = lossf(head(Z['train'][b]), Y['train'][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        tl, ta, tb = evaluate('train')
        vl, va, vb = evaluate('valid')
        hist.append({'epoch': ep, 'train_loss': tl, 'train_acc': ta, 'train_balanced_acc': tb,
                     'valid_loss': vl, 'valid_acc': va, 'valid_balanced_acc': vb})
        if best is None or vb > best['valid_balanced_acc']:
            best, stale = hist[-1], 0
            torch.save(ckpt(ep, vb, va), a.out / 'best.pt')
        else:
            stale += 1
        if best_acc is None or va > best_acc['valid_acc']:
            best_acc = hist[-1]
            torch.save(ckpt(ep, vb, va), a.out / 'best_acc.pt')
        if ep == 1 or ep % 10 == 0:
            print(json.dumps(hist[-1]), flush=True)
        if stale >= a.patience:
            break
    torch.save(ckpt(hist[-1]['epoch'], hist[-1]['valid_balanced_acc'], hist[-1]['valid_acc']), a.out / 'last.pt')
    h = pd.DataFrame(hist)
    h.to_csv(a.out / 'history.csv', index=False)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for col, axis, title in (('loss', 0, 'Loss (class-weighted CE)'), ('acc', 1, 'Accuracy'),
                             ('balanced_acc', 2, 'Balanced accuracy')):
        ax[axis].plot(h['epoch'], h[f'train_{col}'], label='train')
        ax[axis].plot(h['epoch'], h[f'valid_{col}'], label='validation')
        ax[axis].set(xlabel='epoch', title=title)
    ax[2].axvline(best['epoch'], color='k', ls='--', lw=1, label=f'best.pt (epoch {best["epoch"]})')
    ax[1].axvline(best_acc['epoch'], color='grey', ls=':', lw=1, label=f'best_acc.pt (epoch {best_acc["epoch"]})')
    for x in ax:
        x.legend(); x.grid(alpha=.3)
    fig.suptitle('CLSRIL-23 + linear, Vaani Bhojpuri pool, labels from human-transcript grammar markers')
    fig.tight_layout(); fig.savefig(a.out / 'training_curves.png', dpi=140)

    res = {'labels_file': str(a.labels), 'class_weights': weights.tolist(),
           'hyperparameters': {k: getattr(a, k) for k in ('lr', 'weight_decay', 'batch', 'epochs', 'patience', 'seed')},
           'splits': {s: {'clips': int(m[s].sum()), 'hindi': int(lab.loc[m[s], 'y'].sum()),
                          'speakers': int(lab.loc[m[s], 'speaker'].nunique())} for s in SPLITS},
           'best_epoch_balanced': best['epoch'], 'best_epoch_acc': best_acc['epoch'], 'epochs_run': len(hist)}
    test = lab[m['test']].copy()
    for name in ('best', 'best_acc'):
        ck = torch.load(a.out / f'{name}.pt', weights_only=False)
        head.load_state_dict(ck['state_dict']); head.eval()
        with torch.no_grad():
            prob = head(Z['test']).softmax(1)[:, 1].numpy()
        test[f'{name}_p_hindi'] = prob
        res[f'test_{name}'] = report(test['y'].to_numpy(), (prob > 0.5).astype(int))
        res[f'test_{name}_by_threshold'] = {str(t): report(test['y'].to_numpy(), (prob > t).astype(int))
                                            for t in (0.3, 0.5, 0.7, 0.9)}
    for name, col in (('jharkhand_model_vaani_jh_v1', 'new_label'), ('old_filter', 'language')):
        res[f'test_{name}_same_clips'] = report(test['y'].to_numpy(), (test[col] == 'hindi').astype(int).to_numpy())
    # Drop rate (P(hindi) > t) on held-out speakers, by the ORIGINAL transcript-marker label
    # (clear bhojpuri / clear hindi / unclear), for best.pt, the Jharkhand model and the old filter.
    res['test_drop_rate_by_original_label'] = {
        g: {'clips': int(len(x)), **{f'best_at_{t}': float((x['best_p_hindi'] > t).mean()) for t in (0.5, 0.7, 0.9)},
            'jharkhand_model': float((x['new_label'] == 'hindi').mean()), 'old_filter': float((x['language'] == 'hindi').mean())}
        for g, x in test.groupby('orig_label')}
    test.to_csv(a.out / 'test_predictions.csv', index=False)

    # Drop-in artifact for src_pipeline_final/lid.py, from best.pt (binary logistic form of the 2-way head).
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from train import encoder_sha
    ck = torch.load(a.out / 'best.pt', weights_only=False)
    W = ck['state_dict']['weight'].numpy().astype(np.float64)
    b = ck['state_dict']['bias'].numpy().astype(np.float64)
    scaler = StandardScaler().fit(X_all[m['train']])
    scaler.mean_, scaler.scale_ = mean.astype(np.float64), std.astype(np.float64)
    lr = LogisticRegression()
    lr.coef_, lr.intercept_, lr.classes_ = (W[1] - W[0])[None], np.array([b[1] - b[0]]), np.array(LABELS)
    pipe = make_pipeline(scaler, lr)
    agree = float((pipe.predict_proba(X_all[m['test']])[:, 1] > 0.5).astype(int).tolist() ==
                  (test['best_p_hindi'] > 0.5).astype(int).tolist())
    assert agree == 1.0, 'exported artifact disagrees with best.pt'
    joblib.dump({'format_version': 1, 'task': 'whole_clip_hindi_bhojpuri', 'classifier': pipe,
                 'encoder': str(a.encoder), 'encoder_sha256': encoder_sha(a.encoder), 'normalize': True,
                 'pooling': 'mean_and_population_std_unpadded_last_hidden_state', 'dimension': 1536, 'labels': LABELS,
                 'training_data': 'Vaani Bhojpuri pool, transcript grammar-marker labels'}, a.out / 'classifier.joblib')
    (a.out / 'metrics.json').write_text(json.dumps(res, indent=2, default=float) + '\n')
    print(json.dumps(res, indent=2, default=float))


if __name__ == '__main__':
    main()
