"""The full CV audit (experiment E1) and its figure, shared by the real-data
script and the synthetic demo."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from . import cv


def _score(model, X, y, folds, pooled=False):
    """Mean per-fold AUC, or one pooled AUC (for leave-one-out style folds).
    Also returns out-of-fold predictions."""
    oof = np.full(len(y), np.nan)
    aucs, skipped = [], 0
    for tr, te in folds:
        if len(np.unique(y[tr])) < 2:
            skipped += 1
            continue
        p = clone(model).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        oof[te] = p
        if not pooled:
            if len(np.unique(y[te])) < 2:
                skipped += 1
                continue
            aucs.append(roc_auc_score(y[te], p))
    if pooled:
        m = ~np.isnan(oof)
        return roc_auc_score(y[m], oof[m]), skipped, oof
    return (float(np.mean(aucs)) if aucs else np.nan), skipped, oof


def run_audit(model, X, y, xy, pred_xy, *, k=5, block_sizes=(2e3, 5e3, 1e4, 2e4, 4e4),
              loo_buffers=(1e3, 5e3, 1e4), loo_n_test=150, n_seeds=5, seed=0,
              verbose=True):
    """Evaluate one model under every CV strategy.

    Returns (results DataFrame, extras dict). extras holds the nearest-neighbour
    distance distributions used in the figure and the out-of-fold predictions
    from random CV (for the residual variogram).
    """
    X, y, xy = np.asarray(X), np.asarray(y), np.asarray(xy, dtype=float)
    rows = []
    extras = {"gij": cv.nn_dist_prediction_to_sample(xy, pred_xy), "cv_dists": {}}

    def log(msg):
        if verbose:
            print(msg, flush=True)

    for s in range(n_seeds):
        folds = cv.random_kfold(len(y), k, seed=seed + s)
        auc, sk, oof = _score(model, X, y, folds)
        rows.append(("random", "random", 0.0, s, auc, sk))
        if s == 0:
            extras["oof_random"] = oof
            lab = np.empty(len(y), int)
            for f, (_, te) in enumerate(folds):
                lab[te] = f
            extras["cv_dists"]["random"] = cv.nn_dist_cv(xy, lab)
    log(f"random k-fold          AUC {np.nanmean([r[4] for r in rows]):.3f}")

    for b in block_sizes:
        aucs = []
        for s in range(n_seeds):
            try:
                folds, lab = cv.spatial_block_kfold(xy, b, k, seed=seed + s, return_labels=True)
            except ValueError as e:
                warnings.warn(f"block {b}: {e}")
                break
            auc, sk, _ = _score(model, X, y, folds)
            rows.append((f"block_{b / 1000:g}km", "block", float(b), s, auc, sk))
            aucs.append(auc)
            if s == 0 and b == max(block_sizes):
                extras["cv_dists"][f"block_{b / 1000:g}km"] = cv.nn_dist_cv(xy, lab)
        log(f"block {b / 1000:>5.0f} km          AUC {np.nanmean(aucs):.3f}")

    for buf in loo_buffers:
        folds = cv.buffered_loo(xy, buf, n_test=loo_n_test, seed=seed)
        auc, sk, _ = _score(model, X, y, folds, pooled=True)
        rows.append((f"bLOO_{buf / 1000:g}km", "buffered_loo", float(buf), 0, auc, sk))
        log(f"buffered LOO {buf / 1000:>4.0f} km    AUC {auc:.3f}")

    folds, info = cv.knndm_kfold(xy, pred_xy, k=k, seed=seed, return_info=True)
    auc, sk, _ = _score(model, X, y, folds)
    rows.append(("kNNDM", "knndm", np.nan, 0, auc, sk))
    extras["cv_dists"]["kNNDM"] = cv.nn_dist_cv(xy, info["fold_id"])
    extras["knndm_info"] = {k_: v for k_, v in info.items() if k_ != "fold_id"}
    log(f"kNNDM ({info['layout']}, q={info['q']})  AUC {auc:.3f}")

    df = pd.DataFrame(rows, columns=["strategy", "family", "distance_m", "seed", "auc",
                                     "skipped_folds"])
    return df, extras


def residual_correlogram(xy, resid, max_dist, n_bins=20, max_pairs=400_000, seed=0):
    """Correlation between residuals of point pairs, by distance bin.

    Returns bin centres, correlation per bin, and a rough range: the first
    bin where correlation falls below 0.05 after the first bin. If the
    first bin is not positively correlated, the range is NaN (no positive
    autocorrelation detected at the sampled scale). Residuals of a 0/1
    outcome are noisy, so read this as a guide for block sizes, not a fit.
    """
    rng = np.random.default_rng(seed)
    n = len(xy)
    i = rng.integers(0, n, max_pairs)
    j = rng.integers(0, n, max_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.hypot(*(xy[i] - xy[j]).T)
    edges = np.linspace(0, max_dist, n_bins + 1)
    idx = np.digitize(d, edges) - 1
    r = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 30:
            r[b] = np.corrcoef(resid[i[m]], resid[j[m]])[0, 1]
    centres = 0.5 * (edges[:-1] + edges[1:])
    rng_est = np.nan
    if np.isfinite(r[0]) and r[0] > 0.05:
        below = np.flatnonzero(r < 0.05)
        if len(below):
            rng_est = float(centres[below[0]])
    return centres, r, rng_est


def plot_audit(df, extras, xy, y, title="", path=None, max_var_dist=None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ref = df[df.family == "random"].auc.mean()
    ax.axhline(ref, color="0.3", ls="--", lw=1, label=f"random k-fold ({ref:.3f})")
    blk = df[df.family == "block"].groupby("distance_m").auc.agg(["mean", "std"])
    ax.errorbar(blk.index / 1000, blk["mean"], yerr=blk["std"], marker="o", capsize=3,
                label="spatial blocks (block size)")
    loo = df[df.family == "buffered_loo"]
    ax.plot(loo.distance_m / 1000, loo.auc, "s", label="buffered LOO (buffer)")
    kn = df[df.family == "knndm"].auc.iloc[0]
    ax.axhline(kn, color="C3", lw=1.5, label=f"kNNDM ({kn:.3f})")
    ax.set_xscale("log")
    from matplotlib.ticker import NullFormatter
    ticks = np.unique(np.r_[blk.index.to_numpy(), loo.distance_m.to_numpy()]) / 1000
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("spatial separation (km)")
    ax.set_ylabel("ROC AUC")
    ax.set_title("a. Same model, different validation")
    ax.legend(fontsize=8)

    ax = axes[1]
    max_d = max_var_dist or np.percentile(extras["gij"], 99) * 3
    resid = y - extras["oof_random"]
    c, g, r = residual_correlogram(xy, resid, max_d)
    extras["residual_range_m"] = r
    ax.axhline(0, color="0.5", lw=0.8)
    ax.plot(c / 1000, g, "o-")
    lab = f"correlation < 0.05 from {r / 1000:.1f} km" if np.isfinite(r) else \
        "no positive autocorrelation in first bin"
    if np.isfinite(r):
        ax.axvline(r / 1000, color="C3", ls=":")
    ax.text(0.98, 0.95, lab, transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.set_xlabel("distance between points (km)")
    ax.set_ylabel("correlation of OOF residuals")
    ax.set_title("b. How far residuals stay correlated")

    ax = axes[2]
    def ecdf(v, **kw):
        v = np.sort(v)
        ax.step(v / 1000, np.arange(1, len(v) + 1) / len(v), where="post", **kw)
    ecdf(extras["gij"], color="k", lw=2, label="prediction → nearest sample")
    for name, d in extras["cv_dists"].items():
        ecdf(d, label=f"CV: {name}")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("nearest-neighbour distance (km)")
    ax.set_ylabel("cumulative share")
    ax.set_title("c. Does CV mimic the prediction task?")
    ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig
