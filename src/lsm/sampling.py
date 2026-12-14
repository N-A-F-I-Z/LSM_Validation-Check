"""Pseudo-absence sampling for presence-only hazard inventories.

Landslide inventories contain only places where landslides happened. Studies
then invent "absence" points. How they are drawn changes the reported AUC a
lot, and papers rarely report it. These functions make the choice explicit.

All functions draw from ``candidates``: an (m, 2) array of projected x, y
(for example, centres of valid raster cells inside the study area).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def random_absences(candidates, n: int, seed: int = 0, exclude_mask=None) -> np.ndarray:
    """Uniform random absences. ``exclude_mask`` (bool, len m) removes cells,
    e.g. water bodies."""
    cand = np.asarray(candidates, dtype=float)
    pool = np.arange(len(cand)) if exclude_mask is None else np.flatnonzero(~np.asarray(exclude_mask))
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} candidate cells for {n} absences")
    rng = np.random.default_rng(seed)
    return cand[rng.choice(pool, size=n, replace=False)]


def buffered_absences(candidates, presences, buffer: float, n: int, seed: int = 0,
                      exclude_mask=None) -> np.ndarray:
    """Absences at least ``buffer`` metres from every presence point."""
    cand = np.asarray(candidates, dtype=float)
    d, _ = cKDTree(np.asarray(presences, dtype=float)).query(cand, k=1)
    too_close = d < buffer
    mask = too_close if exclude_mask is None else (too_close | np.asarray(exclude_mask))
    return random_absences(cand, n, seed=seed, exclude_mask=mask)


def environmentally_matched_absences(candidates, cand_values, presence_values, n: int,
                                     quantiles=(0.05, 0.95), seed: int = 0,
                                     presences=None, buffer: float = 0.0) -> np.ndarray:
    """Absences restricted to the presences' range of one variable (e.g. slope).

    Random absences often land on flat floodplain where a landslide is
    physically impossible; the model then "learns" that slope separates the
    classes and AUC looks excellent for a trivial reason. Restricting absences
    to the slope range where landslides occur gives a harder, more honest test.
    """
    cand = np.asarray(candidates, dtype=float)
    lo, hi = np.nanquantile(np.asarray(presence_values, dtype=float), quantiles)
    v = np.asarray(cand_values, dtype=float)
    outside = ~((v >= lo) & (v <= hi))
    if presences is not None and buffer > 0:
        d, _ = cKDTree(np.asarray(presences, dtype=float)).query(cand, k=1)
        outside |= d < buffer
    return random_absences(cand, n, seed=seed, exclude_mask=outside)
