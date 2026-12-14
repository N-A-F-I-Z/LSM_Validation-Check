"""Cross-validation fold generators for spatial prediction tasks.

Every generator returns a list of (train_idx, test_idx) numpy arrays, so the
output can be passed straight to ``sklearn.model_selection.cross_val_score``
via ``cv=folds``.

Strategies
----------
random_kfold          Ordinary random k-fold (the default in most papers).
spatial_block_kfold   Square grid blocks, whole blocks assigned to folds.
buffered_loo          Leave-one-out with an exclusion buffer around the test point.
knndm_kfold           kNNDM-style folds (after Linnenbrink et al. 2024, GMD 17:5897):
                      choose the fold layout whose CV nearest-neighbour distance
                      distribution best matches the prediction-to-sample distances.

Coordinates must be in a projected CRS (metres). Do not pass lat/lon degrees.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans

Folds = list[tuple[np.ndarray, np.ndarray]]


def _as_coords(coords) -> np.ndarray:
    c = np.asarray(coords, dtype=float)
    if c.ndim != 2 or c.shape[1] != 2:
        raise ValueError("coords must be an (n, 2) array of projected x, y")
    if np.nanmax(np.abs(c)) < 400:  # crude guard against degrees
        raise ValueError("coords look like degrees; reproject to a metric CRS first")
    return c


def labels_to_folds(fold_id: np.ndarray) -> Folds:
    """Turn a per-point fold label vector into (train, test) index pairs."""
    fold_id = np.asarray(fold_id)
    idx = np.arange(len(fold_id))
    return [(idx[fold_id != f], idx[fold_id == f]) for f in np.unique(fold_id)]


def random_kfold(n: int, k: int = 5, seed: int = 0) -> Folds:
    rng = np.random.default_rng(seed)
    fold_id = rng.permutation(np.arange(n) % k)
    return labels_to_folds(fold_id)


def _balanced_group_assign(group_of_point: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Assign whole groups to k folds, greedily balancing point counts.

    Groups are shuffled, then sorted largest first; each goes to the fold that
    currently holds the fewest points.
    """
    rng = np.random.default_rng(seed)
    groups, counts = np.unique(group_of_point, return_counts=True)
    if len(groups) < k:
        raise ValueError(f"only {len(groups)} groups for {k} folds; use smaller blocks")
    order = rng.permutation(len(groups))
    order = order[np.argsort(-counts[order], kind="stable")]
    load = np.zeros(k, dtype=int)
    group_fold = {}
    for g in order:
        f = int(np.argmin(load))
        group_fold[groups[g]] = f
        load[f] += counts[g]
    return np.array([group_fold[g] for g in group_of_point])


def spatial_block_kfold(coords, block_size: float, k: int = 5, seed: int = 0,
                        return_labels: bool = False):
    """Grid-block CV. ``block_size`` in metres.

    The grid origin is randomly offset (seeded) so results do not depend on an
    arbitrary grid alignment; run several seeds and average.
    """
    c = _as_coords(coords)
    rng = np.random.default_rng(seed)
    offset = rng.uniform(0, block_size, size=2)
    cell = np.floor((c - c.min(axis=0) + offset) / block_size).astype(np.int64)
    block_id = cell[:, 0] * 1_000_003 + cell[:, 1]
    fold_id = _balanced_group_assign(block_id, k, seed)
    folds = labels_to_folds(fold_id)
    return (folds, fold_id) if return_labels else folds


def buffered_loo(coords, buffer: float, n_test: int | None = None, seed: int = 0) -> Folds:
    """Leave-one-out where training excludes every point within ``buffer`` m.

    ``n_test`` subsamples test points (LOO on all points is slow and the
    estimate stabilises long before n). Each fold has a single test point, so
    score it by pooling predictions, not by averaging per-fold AUC.
    """
    c = _as_coords(coords)
    n = len(c)
    tree = cKDTree(c)
    rng = np.random.default_rng(seed)
    test_points = np.arange(n) if n_test is None else rng.choice(n, size=min(n_test, n), replace=False)
    all_idx = np.arange(n)
    folds = []
    for i in test_points:
        near = tree.query_ball_point(c[i], r=buffer)
        mask = np.ones(n, dtype=bool)
        mask[near] = False  # includes i itself
        folds.append((all_idx[mask], np.array([i])))
    return folds


# --------------------------------------------------------------------------
# Nearest-neighbour distance diagnostics (the "geodist" idea from CAST)
# --------------------------------------------------------------------------

def nn_dist_prediction_to_sample(coords, pred_coords) -> np.ndarray:
    """Gij: distance from each prediction location to its nearest sample."""
    tree = cKDTree(_as_coords(coords))
    d, _ = tree.query(_as_coords(pred_coords), k=1)
    return d


def nn_dist_sample_to_sample(coords) -> np.ndarray:
    """Gj: distance from each sample to its nearest other sample."""
    c = _as_coords(coords)
    d, _ = cKDTree(c).query(c, k=2)
    return d[:, 1]


def nn_dist_cv(coords, fold_id) -> np.ndarray:
    """Gj*: distance from each sample to the nearest sample in *another* fold,
    i.e. the nearest training point it would see during CV."""
    c = _as_coords(coords)
    fold_id = np.asarray(fold_id)
    out = np.empty(len(c))
    for f in np.unique(fold_id):
        test = fold_id == f
        tree = cKDTree(c[~test])
        out[test], _ = tree.query(c[test], k=1)
    return out


def knndm_kfold(coords, pred_coords, k: int = 5, n_candidates: int = 20,
                seed: int = 0, return_info: bool = False):
    """kNNDM-style fold selection.

    Candidate layouts: random k-fold, plus k-means clustering of the sample
    coordinates into q clusters (q from k up to n/2 on a log grid), with
    clusters merged into k folds. The layout minimising the Wasserstein
    distance W between Gj* (CV distances) and Gij (prediction distances) wins.

    This follows the logic of Linnenbrink et al. (2024) but is an independent
    re-implementation: CAST uses hierarchical clustering by default and differs
    in details. tests/test_vs_cast.py compares the two when a CAST reference
    file is available. Do not describe results as "CAST kNNDM" until that test
    passes.
    """
    c = _as_coords(coords)
    gij = nn_dist_prediction_to_sample(c, pred_coords)
    n = len(c)
    candidates = []

    rand_labels = np.random.default_rng(seed).permutation(np.arange(n) % k)
    candidates.append(("random", None, rand_labels))

    q_max = max(k + 1, n // 2)
    qs = np.unique(np.geomspace(k, q_max, num=n_candidates).astype(int))
    for q in qs:
        km = KMeans(n_clusters=int(q), n_init=3, random_state=seed).fit(c)
        try:
            labels = _balanced_group_assign(km.labels_, k, seed)
        except ValueError:
            continue
        candidates.append(("clustered", int(q), labels))

    scored = []
    for name, q, labels in candidates:
        w = wasserstein_distance(nn_dist_cv(c, labels), gij)
        scored.append((w, name, q, labels))
    scored.sort(key=lambda t: t[0])
    w, name, q, labels = scored[0]
    folds = labels_to_folds(labels)
    if not return_info:
        return folds
    info = {"W": w, "layout": name, "q": q, "fold_id": labels,
            "all_W": [(s[1], s[2], s[0]) for s in scored]}
    return folds, info
