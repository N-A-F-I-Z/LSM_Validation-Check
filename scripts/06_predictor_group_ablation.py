"""Step 6: Testing if the model is predicting landslides, or where people mapped them?

The test: refit the same random forest with different predictor sets and
score each with random 5-fold CV and 10 km spatial blocks.
  all         all 7 predictors (the E1 model)
  no_access   terrain only: drop dist_road and dist_waterway
  access_only dist_road and dist_waterway only
Plus random-forest feature importances for the full model.

AUC here is computed on pooled out-of-fold predictions (so a block with only
one class cannot break a fold); numbers can differ slightly from E1/E2.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

import config as C
from _common import FEATURES, load_points, model

ACCESS = ["dist_road", "dist_waterway"]
SETS = {
    "all": FEATURES,
    "no_access": [f for f in FEATURES if f not in ACCESS],
    "access_only": ACCESS,
}
ABSENCES = ["random", "slope_matched"]
BLOCK_M = C.MAIN_BLOCK_M


def oof_auc(X, y, splits):
    p = np.zeros(len(y))
    for tr, te in splits:
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


def random_splits(y, seed):
    return StratifiedKFold(C.K, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)


def block_splits(xy, y, seed):
    off = np.random.default_rng(seed).uniform(0, BLOCK_M, 2)
    bx = np.floor((xy[:, 0] + off[0]) / BLOCK_M).astype(int)
    by = np.floor((xy[:, 1] + off[1]) / BLOCK_M).astype(int)
    groups = bx * 100_000 + by
    return GroupKFold(C.K).split(np.zeros(len(y)), y, groups)


def main():
    jobs = [(a, s, seed) for a in ABSENCES for s in SETS for seed in range(C.N_SEEDS)]
    rows, t0 = [], time.time()
    data = {a: load_points(a) for a in ABSENCES}
    for i, (a, s, seed) in enumerate(jobs, 1):
        df, _, y, xy = data[a]
        X = df[SETS[s]].to_numpy()
        rows.append((a, s, "random 5-fold", seed, oof_auc(X, y, random_splits(y, seed))))
        rows.append((a, s, f"{BLOCK_M / 1000:.0f} km blocks", seed,
                     oof_auc(X, y, block_splits(xy, y, seed))))
        el = time.time() - t0
        bar = "#" * int(30 * i / len(jobs))
        print(f"\r[{bar:<30}] {i}/{len(jobs)}  {a:13s} {s:11s}  "
              f"elapsed {el / 60:4.1f} min, ~{el / i * (len(jobs) - i) / 60:4.1f} min left",
              end="", flush=True)
    print()

    res = pd.DataFrame(rows, columns=["absences", "features", "cv", "seed", "auc"])
    res.to_csv(C.OUT / "predictor_ablation.csv", index=False)
    summ = res.groupby(["absences", "features", "cv"]).auc.agg(["mean", "std"]).round(3)
    print("\nAUC by predictor set:")
    print(summ.to_string())

    df, X, y, _ = data["random"]
    imp = pd.Series(model().fit(X, y).feature_importances_, index=FEATURES)
    print("\nRandom-forest importances (random absences, all predictors):")
    print(imp.sort_values(ascending=False).round(3).to_string())

    fig, axes = plt.subplots(1, len(ABSENCES), figsize=(10, 4), sharey=True)
    for ax, a in zip(axes, ABSENCES):
        sub = res[res.absences == a]
        for j, cv in enumerate(sub.cv.unique()):
            m = sub[sub.cv == cv].groupby("features").auc.agg(["mean", "std"]).reindex(SETS)
            ax.errorbar(np.arange(len(SETS)) + (j - 0.5) * 0.18, m["mean"], m["std"],
                        fmt="o", capsize=3, label=cv)
        ax.set_xticks(range(len(SETS)), ["all 7", "terrain only", "road + river\ndistance only"])
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_title(f"{a.replace('_', '-')} absences")
        ax.set_ylim(0.45, 1.0)
    axes[0].set_ylabel("AUC")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(C.FIG / "predictor_ablation.png", dpi=200)
    print(f"\ntable: {C.OUT / 'predictor_ablation.csv'}\nfigure: {C.FIG / 'predictor_ablation.png'}")


if __name__ == "__main__":
    main()
