"""Step 4: the same model under every validation strategy."""
import sys

import numpy as np

import config as C
from _common import load_candidates, load_points, model
from lsm import audit
from lsm.card import accuracy_card


def main(absences: str = "random"):
    _, X, y, xy = load_points(absences)
    cand_xy, _ = load_candidates()
    rng = np.random.default_rng(C.SEED)
    pred_xy = cand_xy[rng.choice(len(cand_xy), size=min(20_000, len(cand_xy)), replace=False)]

    df, extras = audit.run_audit(model(), X, y, xy, pred_xy, k=C.K,
                                 block_sizes=C.BLOCK_SIZES_M, loo_buffers=C.LOO_BUFFERS_M,
                                 loo_n_test=C.LOO_N_TEST, n_seeds=C.N_SEEDS, seed=C.SEED)
    df.to_csv(C.OUT / f"cv_designs_{absences}.csv", index=False)
    audit.plot_audit(df, extras, xy, y,
                     title=f"Landslide susceptibility, Chittagong Hill Tracts ({absences} absences)",
                     path=C.FIG / f"cv_designs_{absences}.png")

    summ = df.groupby("strategy").auc.agg(["mean", "std", "count"])
    summ = summ.rename(index={"random": "random_5fold"}).sort_values("mean", ascending=False)
    summ["skipped_folds"] = 0
    card = accuracy_card(summ, reference="random_5fold",
                         notes=f"kNNDM chose: {extras['knndm_info']['layout']} "
                               f"(q={extras['knndm_info']['q']}, W={extras['knndm_info']['W']:.0f} m)")
    (C.OUT / f"cv_designs_{absences}_card.md").write_text(card)
    print("\n" + card)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
