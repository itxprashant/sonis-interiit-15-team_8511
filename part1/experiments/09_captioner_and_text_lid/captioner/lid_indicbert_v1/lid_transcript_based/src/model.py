"""TF-IDF character n-grams followed by an L2 linear classifier."""
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .common import LABELS, NORMALIZATION, normalize_text


def build_model(kind='logistic', c=1., ngram_min=2, ngram_max=5, min_df=2, max_features=100000, seed=42):
    if kind == 'logistic':
        classifier = LogisticRegression(C=c, class_weight='balanced', solver='lbfgs', max_iter=2000, tol=1e-5, random_state=seed)
    elif kind == 'svm':
        classifier = LinearSVC(C=c, class_weight='balanced', dual='auto', max_iter=10000, random_state=seed)
    else:
        raise ValueError(f'Unknown classifier: {kind}')
    return Pipeline([('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(ngram_min, ngram_max),
                     lowercase=False, sublinear_tf=True, min_df=min_df, max_features=max_features)),
                     ('classifier', classifier)])


class TextLanguageIdentifier:
    """Load an artifact and predict without audio, references or source metadata."""
    def __init__(self, artifact):
        saved = joblib.load(artifact)
        if saved.get('task') != 'hindi_bhojpuri_transcript_lid' or saved.get('normalization') != NORMALIZATION:
            raise ValueError('Unsupported transcript LID artifact')
        self.model = saved['model']
        self.classes = self.model.classes_.tolist()
        if set(self.classes) != set(LABELS):
            raise ValueError('Expected Hindi/Bhojpuri labels')
        self.kind = saved['classifier_kind']

    def predict(self, texts, min_confidence=0.):
        if not 0 <= min_confidence <= 1:
            raise ValueError('min_confidence must be between 0 and 1')
        if self.kind == 'svm' and min_confidence:
            raise ValueError('Linear SVM has no calibrated probabilities; confidence rejection is available only for logistic regression')
        normalized = [normalize_text(t) for t in texts]
        results = [{'text_lid_language': 'unclear', 'text_lid_status': 'empty_text',
                    'text_lid_probability_hindi': '', 'text_lid_probability_bhojpuri': '',
                    'text_lid_decision_score': '', 'text_lid_positive_score_label': self.classes[1]} for _ in normalized]
        indices = [i for i, t in enumerate(normalized) if t]
        if not indices:
            return results
        valid = [normalized[i] for i in indices]
        predictions = self.model.predict(valid)
        scores = np.asarray(self.model.decision_function(valid)).reshape(-1)
        probabilities = self.model.predict_proba(valid) if self.kind == 'logistic' else None
        for j, i in enumerate(indices):
            row = results[i]
            row.update(text_lid_language=str(predictions[j]), text_lid_status='predicted', text_lid_decision_score=float(scores[j]))
            if probabilities is not None:
                row.update({f'text_lid_probability_{label}': float(probabilities[j, k]) for k, label in enumerate(self.classes)})
                if float(probabilities[j].max()) < min_confidence:
                    row.update(text_lid_language='unclear', text_lid_status='below_confidence_threshold')
        return results
