"""Synthetic landscape with a known truth, for testing the audit end to end.

A Gaussian random field (FFT-filtered white noise) gives spatially
autocorrelated predictors; the hazard probability is a fixed function of them
plus an unobserved autocorrelated term. Samples are drawn in clusters, the way
real inventories cluster near roads and settlements.
"""
from __future__ import annotations

import numpy as np


def gaussian_field(n: int, length_scale_px: float, rng) -> np.ndarray:
    noise = rng.standard_normal((n, n))
    kx = np.fft.fftfreq(n)[:, None]
    ky = np.fft.fftfreq(n)[None, :]
    k2 = kx ** 2 + ky ** 2
    filt = np.exp(-2 * (np.pi ** 2) * k2 * length_scale_px ** 2)
    f = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))
    return (f - f.mean()) / f.std()


def make_landscape(n_px: int = 200, pixel_m: float = 100.0, n_predictors: int = 4,
                   length_scale_px: float = 15.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.stack([gaussian_field(n_px, length_scale_px, rng) for _ in range(n_predictors)], axis=-1)
    hidden = gaussian_field(n_px, length_scale_px * 2, rng)  # unobserved driver
    logit = 1.2 * X[..., 0] - 0.8 * X[..., 1] + 0.6 * X[..., 0] * X[..., 2] + 1.0 * hidden
    prob = 1 / (1 + np.exp(-logit))
    yy, xx = np.mgrid[0:n_px, 0:n_px]
    coords = np.column_stack([xx.ravel(), yy.ravel()]) * pixel_m + 500_000.0  # metric-looking
    return {"X": X.reshape(-1, n_predictors), "prob": prob.ravel(), "coords": coords,
            "shape": (n_px, n_px), "pixel_m": pixel_m}


def clustered_sample(land: dict, n_clusters: int = 15, per_cluster: int = 40,
                     spread_m: float = 1500.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    coords = land["coords"]
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    centres = rng.uniform(lo, hi, size=(n_clusters, 2))
    pts = np.concatenate([c + rng.normal(0, spread_m, size=(per_cluster, 2)) for c in centres])
    pts = np.clip(pts, lo, hi)
    # snap to nearest pixel
    px = land["pixel_m"]
    ij = np.round((pts - lo) / px).astype(int)
    n = land["shape"][0]
    idx = np.unique(ij[:, 1] * n + ij[:, 0])
    y = rng.random(len(idx)) < land["prob"][idx]
    return idx, y.astype(int)
