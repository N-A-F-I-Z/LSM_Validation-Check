"""Step 3: the number most papers would report.
"""
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

import config as C
from _common import load_points, model


def main():
    _, X, y, _ = load_points("random")
    cv = StratifiedKFold(n_splits=C.K, shuffle=True, random_state=C.SEED)
    auc = cross_val_score(model(), X, y, cv=cv, scoring="roc_auc")
    print(f"Random 5-fold AUC: {auc.mean():.3f} +/- {auc.std():.3f}  (folds: {np.round(auc, 3)})")
    with open(C.OUT / "baseline_random_cv.json", "w") as f:
        json.dump({"auc_mean": auc.mean(), "auc_folds": auc.tolist(), "n": int(len(y))}, f, indent=2)
    print("Next: python scripts/04_compare_cv_designs.py")


if __name__ == "__main__":
    main()
