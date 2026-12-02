"""Regression head on frozen encoder features.

Input per clip: (layers, features) from SslPooledFeatures. The head picks one
layer (or the average of all layers) and fits ridge regression to the listener
score. Layer and ridge strength are chosen by cross-validation inside the
training data only, grouped by sentence, maximising Spearman.

Ridge is solved in its dual form because there are fewer clips than features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from naturalness.common import sha_int, spearman

ALPHAS = (1.0, 10.0, 100.0, 1_000.0, 10_000.0)
INNER_FOLDS = 4
AVERAGE_LAYERS = -1  # layer id meaning "mean over all layers"


def layer_view(features: np.ndarray, layer: int) -> np.ndarray:
    """features (clips, layers, dim) -> (clips, dim)"""
    return features.mean(axis=1) if layer == AVERAGE_LAYERS else features[:, layer]


@dataclass
class RidgeHead:
    layer: int
    alpha: float
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float

    @classmethod
    def fit(cls, features: np.ndarray, target: np.ndarray, layer: int, alpha: float) -> "RidgeHead":
        x = layer_view(features, layer).astype(np.float64)
        mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-6
        x = (x - mean) / scale
        bias = float(target.mean())
        gram = x @ x.T
        dual = np.linalg.solve(gram + alpha * np.eye(len(x)), target - bias)
        return cls(layer, alpha, mean, scale, x.T @ dual, bias)

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = (layer_view(features, self.layer) - self.mean) / self.scale
        return x @ self.weights + self.bias


def select_and_fit(features: np.ndarray, target: np.ndarray, groups: list[str]) -> RidgeHead:
    """Choose layer and alpha by inner grouped CV, then refit on all given clips."""
    inner = np.array([sha_int(f"inner_fold|{g}") % INNER_FOLDS for g in groups])
    layers = [AVERAGE_LAYERS, *range(features.shape[1])]
    best, best_score = (AVERAGE_LAYERS, ALPHAS[0]), -np.inf
    for layer in layers:
        for alpha in ALPHAS:
            preds = np.empty(len(target))
            for k in range(INNER_FOLDS):
                train, held = inner != k, inner == k
                head = RidgeHead.fit(features[train], target[train], layer, alpha)
                preds[held] = head.predict(features[held])
            score = spearman(preds, target)
            if score > best_score:
                best, best_score = (layer, alpha), score
    return RidgeHead.fit(features, target, *best)


def to_five_point(mushra: np.ndarray) -> np.ndarray:
    """MUSHRA 0-100 -> 1-5, the scale Part 4 listeners use. Monotone, so ranks are kept."""
    return 1.0 + 4.0 * np.clip(mushra, 0.0, 100.0) / 100.0
