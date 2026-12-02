"""Train the Hindi-vs-Bhojpuri linear classifier on frozen CLSRIL-23 pooled features (Vaani-only data).

Same model as the old filter: StandardScaler (fit on train) + a linear classifier on 1,536 pooled features.
Trained with PyTorch so there are epochs, curves and a best checkpoint:
  Linear(1536 -> 2), cross-entropy, AdamW lr 1e-3, weight decay 1e-2, batch 256, <= 200 epochs,
  early stop after 20 epochs without a new best validation accuracy; best.pt = epoch with best validation accuracy
  (ties -> lower validation loss). Test split is scored once, with best.pt, after training.
Cross-check: the old recipe (sklearn LogisticRegression, C in {0.001,0.01,0.1,1,10}, chosen on validation macro-F1).
Also exports classifier.joblib in the format src_pipeline_final/lid.py loads (drop-in replacement for the old filter).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ['bhojpuri', 'hindi']        # index 1 = hindi, matching the old artifact's classes_ order


def encoder_sha(path):
    h = hashlib.sha256()
    for name in ('config.json', 'pytorch_model.bin'):
        with open(Path(path) / name, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
    return h.hexdigest()


def metrics(y, p):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
    n, acc = len(y), float(accuracy_score(y, p))
    z = 1.959963984540054
    c = (acc + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {'clips': n, 'accuracy': acc, 'accuracy_95ci_wilson': [c - h, c + h],
            'balanced_accuracy': float(balanced_accuracy_score(y, p)),
            'macro_f1': float(f1_score(y, p, average='macro')),
            'confusion_rows_true_cols_pred[bhojpuri,hindi]': confusion_matrix(y, p, labels=[0, 1]).tolist()}


def main():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', type=Path, required=True, help='folder with {train,valid,test}.npy + .csv')
    p.add_argument('--encoder', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    X, y, meta = {}, {}, {}
    for s in ('train', 'valid', 'test'):
        X[s] = np.load(a.features / f'{s}.npy')
        meta[s] = pd.read_csv(a.features / f'{s}.csv')
        y[s] = meta[s]['label'].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    mean, std = X['train'].mean(0), X['train'].std(0)
    std = np.where(std < 1e-6, 1.0, std)
    Z = {s: torch.tensor((X[s] - mean) / std, dtype=torch.float32) for s in X}
    Y = {s: torch.tensor(y[s]) for s in y}
    head = torch.nn.Linear(1536, 2)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    lossf = torch.nn.CrossEntropyLoss()
    hist, best, stale = [], None, 0
    for ep in range(1, a.epochs + 1):
        head.train()
        perm = torch.randperm(len(Y['train']))
        tl, tc = 0.0, 0
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            out = head(Z['train'][b])
            loss = lossf(out, Y['train'][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += float(loss) * len(b)
            tc += int((out.argmax(1) == Y['train'][b]).sum())
        head.eval()
        with torch.no_grad():
            vo = head(Z['valid'])
            vl, vacc = float(lossf(vo, Y['valid'])), float((vo.argmax(1) == Y['valid']).float().mean())
        hist.append({'epoch': ep, 'train_loss': tl / len(perm), 'train_acc': tc / len(perm),
                     'valid_loss': vl, 'valid_acc': vacc})
        if best is None or vacc > best['valid_acc'] or (vacc == best['valid_acc'] and vl < best['valid_loss']):
            best, stale = dict(hist[-1]), 0
            torch.save({'state_dict': head.state_dict(), 'feature_mean': mean, 'feature_std': std, 'labels': LABELS,
                        'epoch': ep, 'valid_acc': vacc, 'valid_loss': vl, 'args': vars(a) | {'out': str(a.out),
                        'features': str(a.features), 'encoder': str(a.encoder)}}, a.out / 'best.pt')
        else:
            stale += 1
        if ep % 10 == 0 or ep == 1:
            print(json.dumps(hist[-1]), flush=True)
        if stale >= a.patience:
            break
    torch.save({'state_dict': head.state_dict(), 'feature_mean': mean, 'feature_std': std, 'labels': LABELS,
                'epoch': hist[-1]['epoch']}, a.out / 'last.pt')
    h = pd.DataFrame(hist)
    h.to_csv(a.out / 'history.csv', index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(h['epoch'], h['train_loss'], label='train'); ax[0].plot(h['epoch'], h['valid_loss'], label='validation')
    ax[0].set(xlabel='epoch', ylabel='cross-entropy', title='Loss')
    ax[1].plot(h['epoch'], h['train_acc'], label='train'); ax[1].plot(h['epoch'], h['valid_acc'], label='validation')
    ax[1].axvline(best['epoch'], color='k', ls='--', lw=1, label=f'best epoch {best["epoch"]}')
    ax[1].set(xlabel='epoch', ylabel='accuracy', title='Accuracy')
    for x in ax:
        x.legend(); x.grid(alpha=.3)
    fig.suptitle('CLSRIL-23 + linear, Vaani Hindi (Jharkhand) vs Vaani Bhojpuri')
    fig.tight_layout(); fig.savefig(a.out / 'training_curves.png', dpi=140)

    ck = torch.load(a.out / 'best.pt', weights_only=False)
    head.load_state_dict(ck['state_dict']); head.eval()
    res = {'best_epoch': best['epoch'], 'epochs_run': len(hist), 'selection': 'best validation accuracy',
           'hyperparameters': {k: getattr(a, k) for k in ('lr', 'weight_decay', 'batch', 'epochs', 'patience', 'seed')},
           'splits': {s: {'clips': int(len(y[s])), 'hindi': int(y[s].sum()), 'bhojpuri': int((y[s] == 0).sum())} for s in y}}
    for s in ('train', 'valid', 'test'):
        with torch.no_grad():
            prob = head(Z[s]).softmax(1)[:, 1].numpy()
        res[s] = metrics(y[s], (prob > 0.5).astype(int))
        meta[s].assign(p_hindi=prob, pred=np.where(prob > 0.5, 'hindi', 'bhojpuri')).to_csv(
            a.out / f'{s}_predictions.csv', index=False)
    with torch.no_grad():
        test_pred = head(Z['test']).argmax(1).numpy()
    test = meta['test'].assign(correct=(test_pred == y['test']))
    res['test_by_district'] = test.groupby(['label', 'district'])['correct'].agg(['size', 'mean']).round(4).reset_index().to_dict('records')

    # Cross-check with the old recipe on the same features.
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cands = []
    for C in (0.001, 0.01, 0.1, 1.0, 10.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight='balanced', random_state=42))
        clf.fit(X['train'], y['train'])
        cands.append((f1_score(y['valid'], clf.predict(X['valid']), average='macro'), -C, C, clf))
    f1v, _, C, clf = max(cands, key=lambda t: (t[0], t[1]))
    res['sklearn_crosscheck'] = {'C': C, 'valid_macro_f1': float(f1v), 'test': metrics(y['test'], clf.predict(X['test']))}

    # Export a drop-in artifact for src_pipeline_final/lid.py (binary logistic form of the torch head).
    import joblib
    W, b = head.weight.detach().numpy().astype(np.float64), head.bias.detach().numpy().astype(np.float64)
    scaler = StandardScaler().fit(X['train'])
    scaler.mean_, scaler.scale_ = mean.astype(np.float64), std.astype(np.float64)
    lr = LogisticRegression()
    lr.coef_, lr.intercept_ = (W[1] - W[0])[None], np.array([b[1] - b[0]])
    lr.classes_ = np.array(LABELS)
    pipe = make_pipeline(scaler, lr)
    agree = float((pipe.predict(X['test']) == np.array(LABELS)[(head(Z['test']).argmax(1).numpy())]).mean())
    assert agree == 1.0, f'exported artifact disagrees with best.pt on {1 - agree:.4f} of test'
    joblib.dump({'format_version': 1, 'task': 'whole_clip_hindi_bhojpuri', 'classifier': pipe,
                 'encoder': str(a.encoder), 'encoder_sha256': encoder_sha(a.encoder), 'normalize': True,
                 'pooling': 'mean_and_population_std_unpadded_last_hidden_state', 'dimension': 1536,
                 'labels': LABELS, 'training_data': 'Vaani Hindi (Jharkhand) vs Vaani Bhojpuri; see features/summary'},
                a.out / 'classifier.joblib')
    (a.out / 'metrics.json').write_text(json.dumps(res, indent=2, default=float) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'test_by_district'}, indent=2, default=float))


if __name__ == '__main__':
    main()
