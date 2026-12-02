"""IndicBERT Hindi/Bhojpuri experiment, preserving the character-model splits.

Run from repo/deployment root:
 python -m lid_transcript_based.src.indicbert --model /path/to/indicbert \
   --out lid_transcript_based/runs/indicbert_v1

Masked mean pooling -> dropout(.2) -> Linear(hidden_size,2). One frozen
encoder epoch then AdamW fine-tuning. Best checkpoint uses validation loss
only, patience 5. Test/ASR diagnostic sets never train or select the model.
No reference is used as an ASR classification feature.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .common import normalize_text

LABELS = ['bhojpuri', 'hindi']
ROOT = Path(__file__).resolve().parents[2]


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Classifier(nn.Module):
    def __init__(self, path, dropout):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(path, local_files_only=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, batch):
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
        return self.head(self.dropout(pooled))


def evaluate(labels, probs):
    pred = np.argmax(probs, axis=1)
    return dict(accuracy=float(accuracy_score(labels, pred)),
        macro_f1=float(f1_score(labels, pred, labels=[0,1], average='macro', zero_division=0)),
        loss=float(log_loss(labels, probs, labels=[0,1])),
        confusion_matrix=confusion_matrix(labels,pred,labels=[0,1]).tolist(),
        classification_report=classification_report(labels,pred,labels=[0,1],target_names=LABELS,
                                                   output_dict=True,zero_division=0))


def plot_history(history, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,5))
    ax.plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='Training (dropout enabled)')
    ax.plot([r['epoch'] for r in history],[r['validation_loss'] for r in history],label='Validation')
    ax.set(xlabel='Epoch (first epoch: frozen encoder)',ylabel='Cross-entropy loss')
    ax.legend();fig.tight_layout()
    for ext in ['png','svg']:
        fig.savefig(out/f'loss_curve.{ext}',dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--accumulation',type=int,default=2)
    p.add_argument('--max-length',type=int,default=128)
    p.add_argument('--encoder-lr',type=float,default=1e-5)
    p.add_argument('--head-lr',type=float,default=1e-4)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--dropout',type=float,default=.2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error('Choose a new output directory')
    if a.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; submit this experiment to a GPU node')
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    start=time.perf_counter()
    inputs={name:ROOT/f'lid_transcript_based/data/{name}.csv' for name in ['train','validation','test']}
    parts={name:read(path) for name,path in inputs.items()}
    seen=set()
    for name,rows in parts.items():
        texts={normalize_text(r['text']) for r in rows}
        assert not seen&texts, f'Text overlap with {name}'
        seen.update(texts)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(class_order=LABELS,checkpoint_selection='minimum validation cross entropy',
        versions=dict(torch=torch.__version__,transformers=__import__('transformers').__version__),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs.values()})
    (a.out/'config.json').write_text(json.dumps(config,indent=2))
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    tokenizer.save_pretrained(a.out/'tokenizer')
    model=Classifier(a.model,a.dropout).to(a.device)
    config['hidden_size']=model.encoder.config.hidden_size
    config['head_parameters']=sum(v.numel() for v in model.head.parameters())
    config['total_parameters']=sum(v.numel() for v in model.parameters())
    (a.out/'config.json').write_text(json.dumps(config,indent=2))
    model.encoder.config.save_pretrained(a.out/'encoder_config')
    encoded={}
    token_stats={}

    def encode(texts):
        return tokenizer([normalize_text(t) for t in texts],truncation=True,max_length=a.max_length)

    for name,rows in parts.items():
        encoded[name]=encode([r['text'] for r in rows])
        lengths=tokenizer([normalize_text(r['text']) for r in rows],truncation=False,return_length=True)['length']
        token_stats[name]=dict(clips=len(rows),truncated=sum(n>a.max_length for n in lengths))
    (a.out/'tokenization.json').write_text(json.dumps(token_stats,indent=2))

    def batch(tokens,indices):
        items=[{k:values[int(i)] for k,values in tokens.items()} for i in indices]
        return {k:v.to(a.device) for k,v in tokenizer.pad(items,return_tensors='pt').items()}

    @torch.inference_mode()
    def predict(tokens):
        model.eval()
        result=[]
        for offset in range(0,len(tokens['input_ids']),a.batch_size*2):
            ids=range(offset,min(offset+a.batch_size*2,len(tokens['input_ids'])))
            result.extend(torch.softmax(model(batch(tokens,ids)),dim=-1).cpu().numpy())
        return np.array(result)

    ys={name:np.array([LABELS.index(r['label']) for r in rows]) for name,rows in parts.items()}
    groups=[]
    for module,lr in [(model.encoder,a.encoder_lr),(model.head,a.head_lr)]:
        for decay in [False,True]:
            params=[v for n,v in module.named_parameters() if (v.ndim>1)==decay]
            groups.append(dict(params=params,lr=lr,weight_decay=a.weight_decay if decay else 0.))
    optimizer=torch.optim.AdamW(groups)
    rng=np.random.default_rng(a.seed)
    best=float('inf');bad=0;history=[];best_epoch=None
    loss_fn=nn.CrossEntropyLoss()
    for epoch in range(1,a.epochs+1):
        frozen=epoch==1
        for param in model.encoder.parameters():param.requires_grad_(not frozen)
        model.train()
        if frozen:model.encoder.eval()
        indices=rng.permutation(len(parts['train']))
        optimizer.zero_grad(set_to_none=True)
        total=0.;num_batches=(len(indices)+a.batch_size-1)//a.batch_size
        for step,offset in enumerate(range(0,len(indices),a.batch_size)):
            ids=indices[offset:offset+a.batch_size]
            logits=model(batch(encoded['train'],ids))
            loss=loss_fn(logits,torch.tensor(ys['train'][ids],device=a.device))
            group_size=min(a.accumulation,num_batches-(step//a.accumulation)*a.accumulation)
            (loss/group_size).backward()
            total+=float(loss.detach())*len(ids)
            if (step+1)%a.accumulation==0 or step+1==num_batches:
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step();optimizer.zero_grad(set_to_none=True)
        val=evaluate(ys['validation'],predict(encoded['validation']))
        record=dict(epoch=epoch,encoder_frozen=frozen,train_loss=total/len(indices),
                    validation_loss=val['loss'],validation_accuracy=val['accuracy'],
                    validation_macro_f1=val['macro_f1'],elapsed_seconds=time.perf_counter()-start)
        history.append(record);write(a.out/'history.csv',history);plot_history(history,a.out)
        print(json.dumps(record),flush=True)
        if val['loss']<best-1e-5:
            best=val['loss'];best_epoch=epoch;bad=0
            torch.save(model.state_dict(),a.out/'best.pt')
        else:
            bad+=1
            if bad>=a.patience:break
    model.load_state_dict(torch.load(a.out/'best.pt',map_location=a.device,weights_only=True))
    metrics=dict(class_order=LABELS,best_epoch=best_epoch,epochs_run=len(history),
                 split_counts={k:len(v) for k,v in parts.items()})
    for name in ['validation','test']:
        probs=predict(encoded[name]);metrics[name]=evaluate(ys[name],probs)
        write(a.out/f'{name}_predictions.csv',[dict(r,predicted_language=LABELS[int(pr.argmax())],
            probability_hindi=float(pr[1]),probability_bhojpuri=float(pr[0])) for r,pr in zip(parts[name],probs)])
    # External labelled ASR test: for evaluation only, never model selection.
    ext=read(ROOT/'lid_transcript_based/audio_test_220/evaluation/predictions.csv')
    probs=predict(encode([r['hypothesis'] for r in ext]))
    metrics['audio_test_220']=evaluate([LABELS.index(r['language']) for r in ext],probs)
    write(a.out/'audio_test_220_predictions.csv',[dict(r,indicbert_language=LABELS[int(pr.argmax())],
        indicbert_probability_hindi=float(pr[1]),indicbert_probability_bhojpuri=float(pr[0])) for r,pr in zip(ext,probs)])
    # Preserve the prior sample and scoring counts, replace only model outputs.
    smoke=read(ROOT/'lid_transcript_based/filter_smoke/predictions.csv')
    probs=predict(encode([r['asr_output'] for r in smoke]))
    rows=[]
    for r,pr in zip(smoke,probs):
        language=LABELS[int(pr.argmax())]
        r.update(text_lid_language=language,text_lid_status='predicted',
            text_lid_probability_hindi=float(pr[1]),text_lid_probability_bhojpuri=float(pr[0]),
            text_lid_decision_score='',text_lid_positive_score_label='hindi',kept=language=='bhojpuri')
        rows.append(r)
    write(a.out/'filter_predictions.csv',rows)
    metrics['elapsed_seconds']=time.perf_counter()-start
    (a.out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    lines=['# IndicBERT transcript LID','',
        'Masked mean pool -> dropout 20% -> linear two-class head. First epoch frozen, then encoder fine-tuning. AdamW: encoder LR 1e-5, head LR 1e-4; weight decay .01 except bias/1D parameters. Validation-loss early stopping, patience 5. Same fixed clean transcript splits as character baseline.', '',
        f'Best epoch {best_epoch}; epochs run {len(history)}. Test/ASR diagnostics never select the checkpoint.', '',
        '| Evaluation | Accuracy % | Macro F1 | Cross entropy |','|---|---:|---:|---:|']
    for name in ['validation','test','audio_test_220']:
        m=metrics[name];lines.append(f"| {name} | {100*m['accuracy']:.2f} | {m['macro_f1']:.5f} | {m['loss']:.5f} |")
    lines+=['','Clean-split datasets differ by language and are not speaker/source-disjoint. External ASR-test labels inherit the original audio dataset labels; isolation is unverified. The 2000 baseline clips have no verified language labels. Filter WER/CER is a selection effect, not transcript correction.', '',
        'See filter_thresholds/REPORT.md for the paired baseline WER/CER and retention analysis. Loss plots are generated every epoch by this script. best.pt contains encoder + head; tokenizer/ and encoder_config/ accompany it. Use the same Classifier class and saved configuration to load the checkpoint.']
    (a.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':main()
