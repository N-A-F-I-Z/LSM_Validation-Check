"""Step 7: summary figures.

    python scripts/07_make_figures.py

Reads whatever results exist and skips the rest:
  outputs/simulation_*.csv   (00_simulation_known_truth.py: synthetic worlds, any sampling design)
  outputs/cv_designs_random.csv (04_compare_cv_designs.py: Chittagong Hill Tracts)

Writes:
  outputs/figures/fig1_simulation_bias.png
  outputs/figures/fig2_case_study_cv_designs.png
  outputs/figures/fig3_predictor_ablation.png   (from 06_predictor_group_ablation.py: predictor_ablation.csv)

Design choices:
- Plain-English method names, big fonts, one message per figure.
- Buffered leave-one-out is left out of the synthetic figure by default: with
  100 test points per world it is too noisy to read at a glance. Its numbers
  are still in the CSV; say so if you share the figure. Use --all to include it.
"""
import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

SAMPLING_STYLE = {  # label, colour, marker
    "default": ("12 clusters", "#2C2C2C", "o"),
    "tight": ("6 tight", "#D85A30", "s"),
    "spread": ("60 loose", "#1D9E75", "D"),
}
OPTIMISTIC_BG, PESSIMISTIC_BG = "#FAECE7", "#E6F1FB"


def nice_name(s):
    if s == "random":
        return "Random CV"
    if s == "kNNDM":
        return "kNNDM"
    m = re.match(r"block_([\d.]+)km", s)
    if m:
        return f"blocks, {m.group(1)} km"
    m = re.match(r"bLOO_([\d.]+)km", s)
    if m:
        return f"LOO, {m.group(1)} km buffer"
    return s


def order_key(s):
    """Random first, then blocks and LOO by distance, kNNDM last."""
    if s == "random":
        return (0, 0)
    if s == "kNNDM":
        return (3, 0)
    d = float(re.findall(r"[\d.]+", s)[0])
    return (1, d) if s.startswith("block") else (2, d)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=12)


def synthetic_figure(include_loo):
    files = sorted(C.OUT.glob("simulation_*.csv"))
    if not files:
        print("no synthetic results yet (run 00_simulation_known_truth.py); skipping figure 1")
        return
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "sampling" not in res:
        res["sampling"] = "default"
    res["sampling"] = res["sampling"].fillna("default")
    if not include_loo:
        res = res[~res.strategy.str.startswith("bLOO")]

    strategies = sorted(res.strategy.unique(), key=order_key)
    designs = [d for d in SAMPLING_STYLE if d in set(res.sampling)]
    n_worlds = res.groupby("sampling").world.nunique()

    fig, ax = plt.subplots(figsize=(8, 0.75 * len(strategies) + 2.4))
    lim = max(0.08, np.nanpercentile(np.abs(res.error), 99) * 1.15)
    ax.axvspan(-lim, 0, color=PESSIMISTIC_BG, zorder=0)
    ax.axvspan(0, lim, color=OPTIMISTIC_BG, zorder=0)
    ax.axvline(0, color="#3B6D11", lw=2.5, zorder=1)

    offsets = np.linspace(-0.22, 0.22, len(designs)) if len(designs) > 1 else [0.0]
    for off, d in zip(offsets, designs):
        label, colour, marker = SAMPLING_STYLE[d]
        sub = res[res.sampling == d]
        for i, s in enumerate(strategies):
            e = sub.loc[sub.strategy == s, "error"]
            if e.empty:
                continue
            lo, hi = e.quantile([0.05, 0.95])
            ax.plot([lo, hi], [i + off, i + off], color=colour, lw=2.2, zorder=2)
            ax.plot(e.mean(), i + off, marker, color=colour, ms=8, zorder=3,
                    label=label if i == 0 else None)

    ax.set_yticks(range(len(strategies)), [nice_name(s) for s in strategies])
    ax.invert_yaxis()
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("CV score minus the real AUC", fontsize=12)
    ax.text(0.02, 1.01, "← too low", transform=ax.transAxes, fontsize=11,
            color="#185FA5", va="bottom")
    ax.text(0.98, 1.01, "too high →", transform=ax.transAxes, fontsize=11,
            color="#993C1D", va="bottom", ha="right")
    ax.set_title("Does the CV score match the real accuracy?\n"
                 f"Synthetic scenario with known truth ({n_worlds.max()} worlds per setup)",
                 fontsize=14, pad=26, loc="left")
    style(ax)
    if len(designs) > 1:
        fig.legend(fontsize=10, loc="lower center", ncol=len(designs), frameon=False,
                   bbox_to_anchor=(0.5, 0.045), handlelength=1.2, columnspacing=1.2)
    foot = "dot = average, line = where most worlds landed (5–95%). green line = correct"
    if not include_loo:
        foot += "\nbuffered LOO left out, too noisy here (numbers are in the repo)"
    fig.text(0.01, 0.005, foot, fontsize=9, color="#5E5E5E", va="bottom")
    fig.tight_layout(rect=(0, 0.11 if len(designs) > 1 else 0.06, 1, 1))
    out = C.FIG / "fig1_simulation_bias.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.15)
    print(f"figure 1: {out}")

    summ = (res.groupby(["sampling", "strategy"]).error
            .agg(mean="mean", share_optimistic=lambda e: (e > 0).mean(), worlds="count"))
    print(summ.round(3).to_string())


def real_figure():
    path = C.OUT / "cv_designs_random.csv"
    if not path.exists():
        print("no real-data results yet (run 04_compare_cv_designs.py); skipping figure 2")
        return
    df = pd.read_csv(path)
    strategies = sorted(df.strategy.unique(), key=order_key)
    summ = df.groupby("strategy").auc.agg(["mean", "std", "count"]).reindex(strategies)

    fig, ax = plt.subplots(figsize=(8, 0.7 * len(strategies) + 2.4))
    ref = summ.loc["random", "mean"]
    ax.axvline(ref, color="#878787", ls="--", lw=1.2, zorder=1)
    for i, s in enumerate(strategies):
        sub = df[df.strategy == s].auc
        ax.scatter(sub, np.full(len(sub), i), s=18, color="#85B7EB", zorder=2)
        ax.plot(summ.loc[s, "mean"], i, "o", ms=9, color="#185FA5", zorder=3)
        ax.text(summ.loc[s, "mean"], i - 0.28, f"{summ.loc[s, 'mean']:.2f}",
                ha="center", fontsize=10, color="#0C447C")
    ax.set_yticks(range(len(strategies)), [nice_name(s) for s in strategies])
    ax.invert_yaxis()
    lo = min(0.5, df.auc.min() - 0.02)
    ax.set_xlim(lo, 1.0)
    ax.set_xlabel("Reported AUC Score", fontsize=12)
    spread = summ["mean"].max() - summ["mean"].min()
    ax.set_title("Same model, same data, different scores\n"
                 f"all CV designs land within {spread:.2f} of each other",
                 fontsize=14, pad=14, loc="left")
    style(ax)
    pts = C.PROC / "points_random.csv" if hasattr(C, "PROC") else None
    n_ls = ""
    if pts is not None and pts.exists():
        n_ls = f"{int(pd.read_csv(pts)['label'].sum())} landslide cells, "
    fig.text(0.01, 0.005,
             f"{n_ls}Chittagong Hill Tracts (Rabby & Li 2020), random forest\n"
             "dashed line = random CV (what most papers use). light dots = other block grids",
             fontsize=9, color="#5E5E5E", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = C.FIG / "fig2_case_study_cv_designs.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.15)
    print(f"figure 2: {out}")
    print(summ.round(3).to_string())


def feature_figure():
    path = C.OUT / "predictor_ablation.csv"
    if not path.exists():
        print("no feature-check results yet (run 06_predictor_group_ablation.py); skipping figure 3")
        return
    df = pd.read_csv(path)
    df = df[df.absences == "slope_matched"]
    sets = [("all", "all 7 layers"),
            ("no_access", "terrain only\n(slope, elevation,\naspect, curvature)"),
            ("access_only", "roads + rivers\nonly")]
    cvs = [("random 5-fold", "Random CV", "#85B7EB"),
           (next(c for c in df.cv.unique() if "block" in c), "10 km blocks", "#185FA5")]
    summ = df.groupby(["features", "cv"]).auc.mean()

    fig, ax = plt.subplots(figsize=(8, 5.2))
    h = 0.36
    for j, (cv, label, colour) in enumerate(cvs):
        vals = [summ.loc[(f, cv)] for f, _ in sets]
        ys = np.arange(len(sets)) + (j - 0.5) * h
        ax.barh(ys, vals, height=h * 0.9, color=colour, label=label)
        for y_, v in zip(ys, vals):
            ax.text(v + 0.005, y_, f"{v:.2f}", va="center", fontsize=11)
    ax.set_yticks(range(len(sets)), [n for _, n in sets])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUC (0.5 = coin flip)", fontsize=12)
    ax.set_title("What is the map actually leaning on?\n"
                 "two distance layers beat four terrain ones",
                 fontsize=14, pad=14, loc="left")
    style(ax)
    fig.legend(fontsize=10, frameon=False, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.075))
    fig.text(0.01, 0.005,
             "non-landslide points matched on slope, so 'steep vs flat' doesn't help.\n"
             "roads/rivers could be a real trigger, or just where people mapped landslides",
             fontsize=9, color="#5E5E5E", va="bottom")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = C.FIG / "fig3_predictor_ablation.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.15)
    print(f"figure 3: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="include buffered leave-one-out")
    args = ap.parse_args()
    print("[1/3] synthetic figure", flush=True)
    synthetic_figure(args.all)
    print("[2/3] real-data figure", flush=True)
    real_figure()
    print("[3/3] feature-check figure", flush=True)
    feature_figure()
    print("done")


if __name__ == "__main__":
    main()
