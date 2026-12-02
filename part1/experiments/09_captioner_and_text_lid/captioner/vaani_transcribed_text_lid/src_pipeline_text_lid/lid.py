"""Offline IndicBERT transcript LID and an exact, dataset-level retention quota.

Input is the selected raw ASR hypothesis, never audio, references or rewritten
ByT5 text. Keep ceil(fraction*N) successful ASR rows with lowest P(Hindi), with
input order breaking probability ties. This quota is not a calibrated Hindi
probability threshold and retained ambiguous rows are not relabelled Bhojpuri.
All inference code is contained in this pipeline directory.
"""
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path

from .checkpoint import atomic_json, fingerprint, resume_rows
from .pre_asr import read_csv, write_csv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT/'model_final/text_lid_indicbert'
PREDICTION_FIELDS = ['text_lid_language','text_lid_status','text_lid_error',
                     'text_lid_probability_hindi','text_lid_probability_bhojpuri']
FILTER_FIELDS = ['text_lid_keep','text_lid_rank','text_lid_retention_fraction']


def normalize_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def model_fingerprints(path):
    path = Path(path)
    files = [path/'best.pt',path/'config.json',path/'artifact.json',path/'encoder_config/config.json']
    files += sorted(p for p in (path/'tokenizer').rglob('*') if p.is_file())
    if len(files) <= 4:
        raise FileNotFoundError(f'Missing tokenizer in {path}')
    return {str(p.relative_to(path)):fingerprint(p) for p in files}


class TranscriptLanguageIdentifier:
    def __init__(self, model=DEFAULT_MODEL, batch=16, device='auto', threads=2):
        import torch
        from torch import nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        if batch < 1 or threads < 1:
            raise ValueError('Text LID batch and threads must be positive')
        path = Path(model)
        saved = json.loads((path/'config.json').read_text())
        artifact = json.loads((path/'artifact.json').read_text())
        if artifact.get('task') != 'hindi_bhojpuri_indicbert_transcript_lid':
            raise ValueError('Expected the trained IndicBERT transcript LID artifact')
        if artifact.get('normalization') != 'unicode_nfc_and_whitespace_v1':
            raise ValueError('Unexpected text normalization')
        self.classes = saved['class_order']
        if self.classes != ['bhojpuri','hindi']:
            raise ValueError('Expected saved Bhojpuri/Hindi label order')
        self.max_length = int(saved['max_length'])
        self.batch = batch
        self.torch = torch
        torch.set_num_threads(threads)
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        self.tokenizer = AutoTokenizer.from_pretrained(path/'tokenizer',local_files_only=True)

        class Classifier(nn.Module):
            def __init__(self):
                super().__init__()
                config = AutoConfig.from_pretrained(path/'encoder_config',local_files_only=True)
                self.encoder = AutoModel.from_config(config)
                self.dropout = nn.Dropout(float(saved['dropout']))
                self.head = nn.Linear(config.hidden_size,2)

            def forward(self, tokens):
                hidden = self.encoder(**tokens).last_hidden_state
                mask = tokens['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
                return self.head(self.dropout(pooled))

        self.model = Classifier()
        state = torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        self.model.load_state_dict(state,strict=True)
        del state
        self.model.eval().to(self.device)

    def predict(self, texts):
        normalized = [normalize_text(t) for t in texts]
        result = [dict(text_lid_language='unclear',text_lid_status='empty_text',text_lid_error='',
                       text_lid_probability_hindi='',text_lid_probability_bhojpuri='') for _ in texts]
        valid = [i for i,t in enumerate(normalized) if t]
        with self.torch.inference_mode():
            for offset in range(0,len(valid),self.batch):
                ids = valid[offset:offset+self.batch]
                tokens = self.tokenizer([normalized[i] for i in ids],padding=True,truncation=True,
                                        max_length=self.max_length,return_tensors='pt')
                tokens = {k:v.to(self.device) for k,v in tokens.items()}
                probs = self.torch.softmax(self.model(tokens),dim=-1).cpu().tolist()
                for i,pr in zip(ids,probs):
                    if not all(math.isfinite(v) and 0<=v<=1 for v in pr):
                        raise ValueError('Nonfinite IndicBERT probabilities')
                    result[i] = dict(text_lid_language=self.classes[max(range(2),key=pr.__getitem__)],
                        text_lid_status='predicted',text_lid_error='',
                        text_lid_probability_hindi=pr[1],text_lid_probability_bhojpuri=pr[0])
        return result


def retain(rows, fraction):
    """Reference-free ranking. Empty texts are unclear, with neutral priority .5."""
    if not math.isfinite(fraction) or not 0<fraction<=1:
        raise ValueError('Retention fraction must be in (0,1]')
    def probability(row):
        if row['text_lid_status']=='empty_text':
            return .5
        if row['text_lid_status']!='predicted':
            raise ValueError('Text LID contains failed rows; retry before filtering')
        value = float(row['text_lid_probability_hindi'])
        if not math.isfinite(value) or not 0<=value<=1:
            raise ValueError('Invalid Hindi probability')
        return value
    ranked = sorted(range(len(rows)),key=lambda i:(probability(rows[i]),i))
    target = math.ceil(fraction*len(rows))
    ranks = {i:rank for rank,i in enumerate(ranked,1)}
    enriched = [{**r,'text_lid_keep':ranks[i]<=target,'text_lid_rank':ranks[i],
                 'text_lid_retention_fraction':fraction} for i,r in enumerate(rows)]
    # Keep original ASR order; the original odd/even postprocessing is preserved.
    kept = [r for r in enriched if r['text_lid_keep']]
    cutoff = probability(rows[ranked[target-1]]) if target else None
    return enriched,kept,cutoff


def run(processed_csv, out_dir, model=DEFAULT_MODEL, fraction=.8, batch=16, device='auto', threads=2):
    if not math.isfinite(fraction) or not 0<fraction<=1 or batch<1 or threads<1:
        raise ValueError('Invalid text LID retention/batch/thread settings')
    fields, records = read_csv(processed_csv)
    if not {'split','idx','file','hypothesis','asr_status'}<=set(fields):
        raise ValueError('Expected selected ASR CSV with raw hypothesis')
    if not records or any(r['asr_status']!='ok' for r in records):
        raise ValueError('Expected nonempty successful ASR records')
    if set(fields)&set(PREDICTION_FIELDS+FILTER_FIELDS):
        raise ValueError('Input already contains text LID outputs')
    # Preserve parity from before filtering rather than renumbering kept clips.
    if 'asr_input_position_1based' in fields:
        raise ValueError('Input already contains ASR positions')
    fields = fields + ['asr_input_position_1based']
    records = [{**r,'asr_input_position_1based':i} for i,r in enumerate(records,1)]
    key = lambda r:(r['split'],r['idx'],r['file'])
    indices = {key(r):i for i,r in enumerate(records)}
    if len(indices)!=len(records):
        raise ValueError('Duplicate input clip identifiers')
    out = Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    settings = dict(input_sha256=fingerprint(processed_csv),model=str(Path(model).resolve()),
                    model_sha256=model_fingerprints(model),text_column='hypothesis',batch=batch,
                    stage='before_spelling_rules_and_byt5')
    identifier = None
    pending = {}
    def process(record):
        nonlocal identifier
        ident = key(record)
        if ident not in pending:
            start = indices[ident]
            part = records[start:start+batch]
            if identifier is None:
                identifier = TranscriptLanguageIdentifier(model,batch,device,threads)
            # Fail fast for infrastructure/model errors, preserving prior journal
            # entries. Partial batches are recomputed safely on restart.
            predictions = identifier.predict([r['hypothesis'] for r in part])
            if len(predictions)!=len(part):
                raise ValueError('Text LID returned a misaligned batch')
            pending.update({key(r):{**r,**p} for r,p in zip(part,predictions)})
        return pending.pop(ident)
    rows = list(resume_rows(records,out/'predictions.jsonl',settings,process,status_field='text_lid_status'))
    if identifier is not None:
        torch = identifier.torch
        del identifier
        if torch.cuda.is_available():torch.cuda.empty_cache()
    rows, kept, cutoff = retain(rows,fraction)
    output_fields = fields+PREDICTION_FIELDS+FILTER_FIELDS
    write_csv(out/'predictions.csv',output_fields,rows)
    write_csv(out/'rejected.csv',output_fields,[r for r in rows if not r['text_lid_keep']])
    selected = out/'selected.csv'
    write_csv(selected,output_fields,kept)
    summary = dict(input_count=len(rows),output_count=len(kept),rejected_count=len(rows)-len(kept),
        retention_basis='successful_ASR_rows_before_text_LID',target_fraction=fraction,
        target_count=math.ceil(fraction*len(rows)),boundary_hindi_probability=cutoff,
        ranking='lowest P(Hindi), original ASR input order breaks ties',
        empty_text_policy='unclear, neutral ranking priority 0.5',
        predicted_languages=dict(Counter(r['text_lid_language'] for r in rows)),
        text_column='hypothesis',references_used_for_inference=False,
        output_csv=str(selected.resolve()),model_sha256=settings['model_sha256'])
    atomic_json(out/'summary.json',summary)
    return summary
