import argparse
import os
import time
import warnings

# Windows + MKL: sklearn's KMeans (used by kNNDM) warns about a memory leak
# on every call. Limiting threads avoids it; the filter hides any repeats.
os.environ.setdefault("OMP_NUM_THREADS", "3")
warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as C
from _common import model
from lsm import audit, synthetic

# Sampling designs for the robustness check. Same ~720 points each time; only
# how clustered they are changes. "default" is the original run.
SAMPLING = {
    "default": dict(n_clusters=12, per_cluster=60, spread_m=1500.0),
    "tight": dict(n_clusters=6, per_cluster=120, spread_m=700.0),    # hugs a few roads
    "spread": dict(n_clusters=60, per_cluster=12, spread_m=3000.0),  # close to even coverage
}


def out_paths(sampling):
    label = {"default": "12clusters", "tight": "6tight", "spread": "60loose"}[sampling]
    return C.OUT / f"simulation_{label}.csv", C.FIG / f"simulation_{label}.png"


def expected_auc(p_hat, p_true):
    """AUC of p_hat against outcomes drawn from p_true, in expectation."""
    n = len(p_hat)
    labels = np.r_[np.ones(n), np.zeros(n)]
    scores = np.r_[p_hat, p_hat]
    weights = np.r_[p_true, 1 - p_true]
    return roc_auc_score(labels, scores, sample_weight=weights)


def run_world(w, sampling="default"):
    land = synthetic.make_landscape(n_px=200, pixel_m=100, length_scale_px=12, seed=w)
    idx, y = synthetic.clustered_sample(land, seed=w, **SAMPLING[sampling])
    X, xy = land["X"][idx], land["coords"][idx]

    rng = np.random.default_rng(w)
    pred_idx = rng.choice(len(land["coords"]), 20_000, replace=False)
    pred_xy = land["coords"][pred_idx]

    # verbose=True prints one line per CV strategy, so you can see it moving
    df, _ = audit.run_audit(model(), X, y, xy, pred_xy, k=5,
                            block_sizes=[1e3, 2e3, 4e3, 8e3], loo_buffers=[1e3, 3e3],
                            loo_n_test=100, n_seeds=3, seed=w, verbose=True)

    m = model().fit(X, y)
    p_hat = m.predict_proba(land["X"][pred_idx])[:, 1]
    true_auc = expected_auc(p_hat, land["prob"][pred_idx])

    est = df.groupby("strategy").auc.mean()
    return pd.DataFrame({"world": w, "sampling": sampling, "strategy": est.index,
                         "estimate": est.values,
                         "true_auc": true_auc, "error": est.values - true_auc,
                         "n_points": len(y), "prevalence": y.mean()})


def progress(done_n, total, t_start, n_new):
    """Text progress bar with elapsed time and a rough time-left estimate."""
    width = 30
    filled = int(width * done_n / total)
    elapsed = time.time() - t_start
    eta = elapsed / n_new * (total - done_n) if n_new else float("nan")
    fmt = lambda s: "--:--" if s != s else f"{int(s // 60):02d}:{int(s % 60):02d}"
    print(f"[{'#' * filled}{'.' * (width - filled)}] {done_n}/{total} worlds | "
          f"elapsed {fmt(elapsed)} | about {fmt(eta)} left", flush=True)


def summarise(res):
    s = res.groupby("strategy").error.agg(
        mean="mean",
        p05=lambda e: e.quantile(0.05),
        p95=lambda e: e.quantile(0.95),
        share_over=lambda e: (e > 0).mean(),
        n="count")
    return s.sort_values("mean", ascending=False)


def plot(res, summ, path):
    import matplotlib.pyplot as plt

    order = list(summ.index)
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(order) + 1.6))
    rng = np.random.default_rng(0)
    for i, name in enumerate(order):
        e = res.loc[res.strategy == name, "error"].to_numpy()
        ax.scatter(e, i + rng.uniform(-0.15, 0.15, len(e)), s=12, alpha=0.35, color="C0")
        ax.plot([summ.loc[name, "p05"], summ.loc[name, "p95"]], [i, i], color="k", lw=2)
        ax.plot(summ.loc[name, "mean"], i, "o", color="k", ms=7)
    ax.axvline(0, color="C2", lw=2)
    ax.set_yticks(range(len(order)), order, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("CV estimate minus true map AUC\n(> 0 = too optimistic, < 0 = too pessimistic)",
                  fontsize=11)
    n_worlds = res.world.nunique()
    ax.set_title(f"Which validation finds the true accuracy?  {n_worlds} simulated worlds\n"
                 "dots = worlds, bar = 5–95% range, black dot = mean", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-worlds", type=int, default=30)
    ap.add_argument("--sampling", choices=list(SAMPLING), default="default",
                    help="how clustered the sample points are (robustness check)")
    args = ap.parse_args()
    OUT_CSV, OUT_FIG = out_paths(args.sampling)
    print(f"sampling design: {args.sampling} {SAMPLING[args.sampling]}", flush=True)

    done = pd.read_csv(OUT_CSV) if OUT_CSV.exists() else pd.DataFrame()
    if len(done) and "sampling" not in done:
        done["sampling"] = "default"  # files from the first version had no such column
    finished = set(done.world) if len(done) else set()

    todo = [w for w in range(args.n_worlds) if w not in finished]
    print(f"{len(finished & set(range(args.n_worlds)))} worlds already done, "
          f"{len(todo)} to run.", flush=True)
    t_start, n_new = time.time(), 0
    for w in todo:
        print(f"\n--- world {w + 1}/{args.n_worlds} ---", flush=True)
        try:
            part = run_world(w, args.sampling)
        except Exception as e:  # one bad world should not kill the run
            print(f"world {w + 1}: FAILED ({e})", flush=True)
            continue
        done = pd.concat([done, part], ignore_index=True)
        done.to_csv(OUT_CSV, index=False)
        n_new += 1
        print(f"true map AUC {part.true_auc.iloc[0]:.3f}  (saved)", flush=True)
        progress(done[done.world < args.n_worlds].world.nunique(), args.n_worlds,
                 t_start, n_new)

    res = done[done.world < args.n_worlds]
    summ = summarise(res)
    print(f"\nError of each CV estimate vs truth, over {res.world.nunique()} worlds:")
    print(summ.round(3).to_string())
    plot(res, summ, OUT_FIG)
    print(f"\ntable: {OUT_CSV}\nfigure: {OUT_FIG}")


if __name__ == "__main__":
    main()
