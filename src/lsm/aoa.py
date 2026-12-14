"""Dissimilarity Index (DI) and Area of Applicability (AOA).

Python re-implementation of Meyer & Pebesma (2021), Methods in Ecology and
Evolution 12:1620-1633, as implemented in the R package CAST (trainDI / aoa).

Steps
-----
1. Standardise predictors with the training mean and sd.
2. Multiply each predictor by its importance weight (optional; equal weights
   if none are given).
3. d_bar = mean pairwise distance between all training points (predictor space).
4. Training DI: distance from each training point to the nearest training
   point in a *different CV fold*, divided by d_bar.
5. Threshold = upper whisker of the training DI (largest value not above
   Q3 + 1.5 * IQR), i.e. what R's boxplot.stats()$stats[5] returns.
6. New-data DI: distance to the nearest training point / d_bar.
   AOA = DI <= threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist


@dataclass
class TrainDI:
    mean: np.ndarray
    sd: np.ndarray
    weights: np.ndarray
    train_scaled: np.ndarray
    d_bar: float
    train_di: np.ndarray
    threshold: float


def _upper_whisker(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    # R's boxplot.stats uses Tukey hinges (fivenum), not numpy's default quantiles
    n = len(x)
    n4 = np.floor((n + 3) / 2) / 2
    d = np.array([1, n4, (n + 1) / 2, n + 1 - n4, n]) - 1
    hinges = 0.5 * (x[np.floor(d).astype(int)] + x[np.ceil(d).astype(int)])
    q1, q3 = hinges[1], hinges[3]
    limit = q3 + 1.5 * (q3 - q1)
    return float(x[x <= limit].max())


def _scale(X, mean, sd, weights):
    return (np.asarray(X, dtype=float) - mean) / sd * weights


def train_di(X_train, fold_id, weights=None, max_pairs_n: int = 6000, seed: int = 0) -> TrainDI:
    """Fit the DI on training predictors.

    fold_id: the CV fold label of each training point (use the same folds you
    used for model evaluation, e.g. spatial blocks or kNNDM).
    weights: variable importance per predictor (e.g. RF permutation importance).
    """
    X = np.asarray(X_train, dtype=float)
    if np.isnan(X).any():
        raise ValueError("X_train contains NaN; drop or impute first")
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    w = np.ones(X.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    if (w < 0).any():
        w = np.clip(w, 0, None)  # negative permutation importances -> 0, as CAST does
    Xs = _scale(X, mean, sd, w)

    if len(Xs) <= max_pairs_n:
        d_bar = float(pdist(Xs).mean())
    else:  # estimate the mean pairwise distance from a random subset
        rng = np.random.default_rng(seed)
        sub = Xs[rng.choice(len(Xs), max_pairs_n, replace=False)]
        d_bar = float(pdist(sub).mean())

    fold_id = np.asarray(fold_id)
    dk = np.empty(len(Xs))
    for f in np.unique(fold_id):
        inside = fold_id == f
        tree = cKDTree(Xs[~inside])
        dk[inside], _ = tree.query(Xs[inside], k=1)
    di = dk / d_bar
    return TrainDI(mean, sd, w, Xs, d_bar, di, _upper_whisker(di))


def predict_di(tdi: TrainDI, X_new) -> np.ndarray:
    Xs = _scale(X_new, tdi.mean, tdi.sd, tdi.weights)
    d, _ = cKDTree(tdi.train_scaled).query(Xs, k=1)
    return d / tdi.d_bar


def aoa(tdi: TrainDI, X_new):
    """Return (DI, inside_aoa_bool) for new predictor rows."""
    di = predict_di(tdi, X_new)
    return di, di <= tdi.threshold
