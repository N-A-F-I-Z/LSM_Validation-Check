"""Shared bits for the experiment scripts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402

FEATURES = ["elevation", "slope", "northness", "eastness", "curvature", "dist_road", "dist_waterway"]


def model(seed: int = C.SEED):
    # Fixed, ordinary settings on purpose: the audit is about validation,
    # not about tuning the best model.
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                                  random_state=seed)


def load_points(absence_strategy: str = "random"):
    path = C.PROC / f"points_{absence_strategy}.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing; run 02_make_point_dataset.py")
    df = pd.read_csv(path)
    X = df[FEATURES].to_numpy()
    y = df["label"].to_numpy()
    xy = df[["x", "y"]].to_numpy()
    return df, X, y, xy


def load_candidates():
    z = np.load(C.PROC / "candidates.npz")
    return z["xy"], z["values"]
