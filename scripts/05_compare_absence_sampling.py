"""Step 5: how much of the AUC comes from how absences were drawn?

For each absence strategy, scores random 5-fold CV and block CV (MAIN_BLOCK_M).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from _common import load_points, model
from lsm import audit, cv

STRATEGIES = ["random", "buffered", "slope_matched"]


def main():
    rows = []
    for a in STRATEGIES:
        _, X, y, xy = load_points(a)
        for s in range(C.N_SEEDS):
            auc, _, _ = audit._score(model(), X, y, cv.random_kfold(len(y), C.K, seed=C.SEED + s))
            rows.append((a, "random 5-fold", s, auc))
            folds = cv.spatial_block_kfold(xy, C.MAIN_BLOCK_M, C.K, seed=C.SEED + s)
            auc, _, _ = audit._score(model(), X, y, folds)
            rows.append((a, f"{C.MAIN_BLOCK_M / 1000:g} km blocks", s, auc))
        print(a, "done", flush=True)
    df = pd.DataFrame(rows, columns=["absences", "cv", "seed", "auc"])
    df.to_csv(C.OUT / "absence_sampling.csv", index=False)

    summ = df.groupby(["absences", "cv"]).auc.agg(["mean", "std"]).unstack("cv")
    summ = summ.reindex(STRATEGIES)
    print(summ.round(3))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = 0.38
    x = np.arange(len(STRATEGIES))
    for i, cvname in enumerate(["random 5-fold", f"{C.MAIN_BLOCK_M / 1000:g} km blocks"]):
        ax.bar(x + (i - 0.5) * w, summ[("mean", cvname)], w, yerr=summ[("std", cvname)],
               capsize=3, label=cvname)
    ax.set_xticks(x, ["random\n(common)", f"buffered\n{int(C.ABSENCE_BUFFER_M)} m", "slope-\nmatched"])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("ROC AUC")
    ax.set_title("Absence sampling x validation design")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIG / "absence_sampling.png", dpi=200)


if __name__ == "__main__":
    main()
