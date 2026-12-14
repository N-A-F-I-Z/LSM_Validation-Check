"""Evaluate one model under several CV strategies and summarise as an
"accuracy card"."""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score


def evaluate_strategies(model, X, y, strategies: dict, pooled: set | None = None) -> pd.DataFrame:
    """Fit ``model`` under each fold set and score with ROC AUC.

    strategies: {name: folds} where folds is a list of (train_idx, test_idx).
    pooled: names of strategies scored by pooling all out-of-fold predictions
            into one AUC (needed for buffered LOO, where each fold holds one
            point). Other strategies report per-fold AUC.

    Folds whose test set holds a single class are skipped and counted; spatial
    blocks make this common, and silently dropping them biases the mean.
    """
    pooled = pooled or set()
    X = np.asarray(X)
    y = np.asarray(y)
    rows = []
    for name, folds in strategies.items():
        oof_true, oof_pred = [], []
        skipped = 0
        for i, (tr, te) in enumerate(folds):
            if len(np.unique(y[tr])) < 2:
                skipped += 1
                continue
            m = clone(model).fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            if name in pooled:
                oof_true.append(y[te]); oof_pred.append(p)
                continue
            if len(np.unique(y[te])) < 2:
                skipped += 1
                continue
            rows.append({"strategy": name, "fold": i, "auc": roc_auc_score(y[te], p),
                         "n_test": len(te)})
        if name in pooled and oof_true:
            yt, yp = np.concatenate(oof_true), np.concatenate(oof_pred)
            rows.append({"strategy": name, "fold": -1, "auc": roc_auc_score(yt, yp),
                         "n_test": len(yt)})
        if skipped:
            warnings.warn(f"{name}: skipped {skipped}/{len(folds)} folds with one class")
        rows.append({"strategy": name, "fold": None, "auc": np.nan, "n_test": 0,
                     "skipped_folds": skipped})
    df = pd.DataFrame(rows)
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    scored = df.dropna(subset=["auc"])
    out = scored.groupby("strategy")["auc"].agg(["mean", "std", "count"])
    skipped = df.dropna(subset=["skipped_folds"]).set_index("strategy")["skipped_folds"] \
        if "skipped_folds" in df else pd.Series(dtype=float)
    out["skipped_folds"] = skipped.reindex(out.index).fillna(0).astype(int)
    return out.sort_values("mean", ascending=False)


def accuracy_card(summary: pd.DataFrame, reference: str = "random_5fold",
                  aoa_fraction: float | None = None, notes: str = "") -> str:
    """Markdown card: each strategy's AUC and its gap from the reference
    (usually random k-fold, what most papers report)."""
    ref = summary.loc[reference, "mean"] if reference in summary.index else np.nan
    lines = ["| CV strategy | AUC mean | AUC sd | runs | gap vs " + reference + " |",
             "|---|---|---|---|---|"]
    for name, r in summary.iterrows():
        gap = r["mean"] - ref
        sd = "" if np.isnan(r["std"]) else f"{r['std']:.3f}"
        lines.append(f"| {name} | {r['mean']:.3f} | {sd} | {int(r['count'])} | {gap:+.3f} |")
    if aoa_fraction is not None:
        lines.append("")
        lines.append(f"Share of the study area inside the area of applicability: {aoa_fraction:.1%}")
    if notes:
        lines += ["", notes]
    return "\n".join(lines)
