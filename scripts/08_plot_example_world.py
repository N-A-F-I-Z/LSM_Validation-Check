"""Step 8: pictures of one fake world, for the README.

    python scripts/08_plot_example_world.py

Uses world 0 with the same settings as 00_simulation_known_truth.py and saves
  fig0a_example_world.png     the layers, the hidden driver, the true probability
  fig0b_sampling_designs.png  where the sample points land in each setup
  fig0c_cv_folds.png          one test fold, random CV vs 2 km blocks
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402
from lsm import synthetic  # noqa: E402

SAMPLING = {  # same as 00_simulation_known_truth.py
    "12 clusters (main run)": dict(n_clusters=12, per_cluster=60, spread_m=1500.0),
    "6 tight clusters": dict(n_clusters=6, per_cluster=120, spread_m=700.0),
    "60 loose clusters": dict(n_clusters=60, per_cluster=12, spread_m=3000.0),
}
WORLD = 0
EXTENT = [0, 20, 0, 20]  # km
GREY, TEST = "#9A9A9A", "#D85A30"


def show(ax, img, cmap, title, vmin=None, vmax=None):
    im = ax.imshow(img, origin="lower", extent=EXTENT, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20])
    ax.tick_params(labelsize=8)
    return im


def km(land, idx):
    return (land["coords"][idx] - land["coords"].min(axis=0)) / 1000


def main():
    print("[1/3] fake world", flush=True)
    land = synthetic.make_landscape(n_px=200, pixel_m=100, length_scale_px=12, seed=WORLD)
    n = land["shape"][0]
    X = land["X"].reshape(n, n, -1)
    p = land["prob"].reshape(n, n)
    hidden = np.log(p / (1 - p)) - (1.2 * X[..., 0] - 0.8 * X[..., 1] + 0.6 * X[..., 0] * X[..., 2])

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    titles = ["X1 (pushes risk up)", "X2 (pushes risk down)", "X3 (only matters with X1)",
              "X4 (does nothing)"]
    for ax, k, t in zip(axes.flat[:4], range(4), titles):
        show(ax, X[..., k], "RdBu_r", t, -3, 3)
    show(axes.flat[4], hidden, "RdBu_r", "H (hidden from the model)", -3, 3)
    im = show(axes.flat[5], p, "YlOrRd", "true landslide chance", 0, 1)
    fig.colorbar(im, ax=axes.flat[5], fraction=0.046)
    fig.suptitle("Synthetic scenario (20 x 20 km). red = high, blue = low", fontsize=13)
    fig.tight_layout()
    fig.savefig(C.FIG / "fig0a_example_world.png", dpi=170, bbox_inches="tight", pad_inches=0.15)

    print("[2/3] sampling setups", flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    for ax, (name, kw) in zip(axes, SAMPLING.items()):
        idx, _ = synthetic.clustered_sample(land, seed=WORLD, **kw)
        show(ax, p, "YlOrRd", name, 0, 1)
        ax.scatter(*km(land, idx).T, s=5, c="black", alpha=0.7)
    fig.suptitle("3 types of sampling strategy (black dots = labels)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(C.FIG / "fig0b_sampling_designs.png", dpi=170, bbox_inches="tight", pad_inches=0.15)

    print("[3/3] one test fold", flush=True)
    idx, y = synthetic.clustered_sample(land, seed=WORLD, **SAMPLING["12 clusters (main run)"])
    xy = km(land, idx)
    rnd_test = next(KFold(5, shuffle=True, random_state=0).split(xy))[1]
    cell = (xy[:, 0] // 2).astype(int) * 100 + (xy[:, 1] // 2).astype(int)
    cells = np.unique(cell)
    pick = np.random.default_rng(1).permutation(cells)[: len(cells) // 5]
    blk_test = np.flatnonzero(np.isin(cell, pick))

    fig, axes = plt.subplots(1, 2, figsize=(9, 5.2))
    for ax, test, t in [(axes[0], rnd_test, "random CV\ntest points sit right next to training ones"),
                        (axes[1], blk_test, "2 km blocks\nwhole squares are held out")]:
        train = np.setdiff1d(np.arange(len(xy)), test)
        ax.scatter(*xy[train].T, s=6, c=GREY, label="training")
        ax.scatter(*xy[test].T, s=9, c=TEST, label="test (one fold)")
        ax.set_xlim(0, 20); ax.set_ylim(0, 20); ax.set_aspect("equal")
        ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20])
        ax.set_title(t, fontsize=11)
    for g in range(0, 21, 2):
        axes[1].axhline(g, color="#DDDDDD", lw=0.5, zorder=0)
        axes[1].axvline(g, color="#DDDDDD", lw=0.5, zorder=0)
    axes[0].legend(fontsize=9, loc="lower left", framealpha=0.9)
    fig.suptitle("Close test points in training makes random CV too optimistic", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(C.FIG / "fig0c_cv_folds.png", dpi=170, bbox_inches="tight", pad_inches=0.15)
    print(f"done, figures in {C.FIG}")


if __name__ == "__main__":
    main()
