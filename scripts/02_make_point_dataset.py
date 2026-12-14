"""Step 2: presence points + three kinds of pseudo-absence.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402
from _common import FEATURES 
from lsm import sampling 
from lsm.geo import find_inventory_file, load_inventory, sample_stack 


def candidate_pool(stack, n, seed):
    """Random valid cells and their band values, read one band at a time."""
    with rasterio.open(stack) as src:
        transform, count, nodata = src.transform, src.count, src.nodata
        valid = None
        for b in range(1, count + 1):
            a = src.read(b)
            ok = (a != nodata) & np.isfinite(a)
            valid = ok if valid is None else (valid & ok)
        rows, cols = np.nonzero(valid)
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
        r, c = rows[pick], cols[pick]
        values = np.stack([src.read(b)[r, c] for b in range(1, count + 1)], axis=1)
    xs, ys = rasterio.transform.xy(transform, r, c)
    print(f"valid cells: {valid.sum():,}; candidate pool: {len(r):,}")
    return np.column_stack([xs, ys]), values.astype("float64")


def main():
    stack = C.PROC / "features.tif"
    inv_file = find_inventory_file(C.RAW / "landslides")
    print(f"inventory: {inv_file}")
    inv = load_inventory(inv_file, C.CRS)
    domain = gpd.read_file(C.PROC / "domain.gpkg")
    inv = inv[inv.within(domain.union_all())]
    xy_p = np.column_stack([inv.geometry.x, inv.geometry.y])
    vals_p = sample_stack(stack, xy_p)
    ok = ~np.isnan(vals_p).any(axis=1)
    xy_p, vals_p = xy_p[ok], vals_p[ok]
    # one point per cell: several landslides in one 30 m cell are one sample
    cell = np.round(xy_p / C.RES).astype(np.int64)
    _, first = np.unique(cell, axis=0, return_index=True)
    xy_p, vals_p = xy_p[first], vals_p[first]
    print(f"presences used: {len(xy_p)} (of {len(inv)} inside the domain)")

    cand_xy, cand_vals = candidate_pool(stack, C.N_CANDIDATES, C.SEED)
    np.savez_compressed(C.PROC / "candidates.npz", xy=cand_xy, values=cand_vals)
    tree = cKDTree(cand_xy)
    n_abs = int(round(len(xy_p) * C.ABSENCE_RATIO))
    slope_i = FEATURES.index("slope")

    makers = {
        "random": lambda: sampling.buffered_absences(cand_xy, xy_p, buffer=C.RES, n=n_abs,
                                                     seed=C.SEED),
        "buffered": lambda: sampling.buffered_absences(cand_xy, xy_p, buffer=C.ABSENCE_BUFFER_M,
                                                       n=n_abs, seed=C.SEED),
        # only where slopes resemble landslide type condition
        "slope_matched": lambda: sampling.environmentally_matched_absences(
            cand_xy, cand_vals[:, slope_i], vals_p[:, slope_i], n=n_abs, seed=C.SEED,
            presences=xy_p, buffer=C.ABSENCE_BUFFER_M),
    }
    strategies = {}
    for name, make in makers.items():
        try:
            strategies[name] = make()
        except ValueError as e:
            print(f"SKIPPED {name}: {e}. Raise N_CANDIDATES or lower ABSENCE_BUFFER_M in config.py")
    for name, xy_a in strategies.items():
        _, idx = tree.query(xy_a)
        vals_a = cand_vals[idx]
        df = pd.DataFrame(np.vstack([vals_p, vals_a]), columns=FEATURES)
        df.insert(0, "label", np.r_[np.ones(len(xy_p), int), np.zeros(len(xy_a), int)])
        df.insert(0, "y", np.r_[xy_p[:, 1], xy_a[:, 1]])
        df.insert(0, "x", np.r_[xy_p[:, 0], xy_a[:, 0]])
        df.to_csv(C.PROC / f"points_{name}.csv", index=False)
        print(f"{name}: {len(df)} rows; median absence slope "
              f"{np.median(vals_a[:, slope_i]):.1f} deg vs presence {np.median(vals_p[:, slope_i]):.1f}")
    print("Next: python scripts/03_baseline_random_cv.py")


if __name__ == "__main__":
    main()
