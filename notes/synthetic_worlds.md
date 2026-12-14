# The synthetic worlds (experiment E0)

**Why they exist.** On real data the true accuracy of a susceptibility map is
unknown, so you cannot tell which cross-validation (CV) estimate is right.
In a simulated landscape the true landslide probability of every pixel is
known, so the true map-wide accuracy can be computed and each CV estimate
checked against it.

Code: `src/lsm/synthetic.py` (landscape, sampling) and
`scripts/00_simulation_known_truth.py` (the repeated experiment).

## One world, step by step

1. **Map.** 200 × 200 pixels of 100 m, i.e. a 20 × 20 km landscape.
2. **Predictors.** Four spatially autocorrelated layers (Gaussian random
   fields: white noise smoothed with a Gaussian filter, smoothing scale
   12 pixels ≈ 1.2 km, then standardised). They stand in for terrain
   variables such as slope or elevation.
3. **Hidden driver.** A fifth, smoother field (scale ≈ 2.4 km) that affects
   hazard but is *not* given to the model, like missing geology or rainfall.
   This caps how well any model can do, as in real life.
4. **True hazard.** For every pixel,
   `logit(p) = 1.2·X1 − 0.8·X2 + 0.6·X1·X3 + 1.0·hidden`, `p = 1 / (1 + e^−logit)`.
   X4 has no effect: it is a pure noise predictor the model has to ignore.
   The X1·X3 term is an interaction a linear model would miss.
5. **Clustered sample.** 12 cluster centres placed at random; 60 points around
   each, scattered with a 1.5 km standard deviation; snapped to pixels,
   duplicates removed (≈ 686 points per world). This imitates inventories
   that cluster near roads and visible slopes.
6. **Labels.** Each sampled pixel is a landslide (1) or not (0) by a coin flip
   with its true probability p (≈ 50% landslides on average).
7. **Model.** Random forest, 200 trees, minimum 2 samples per leaf, fixed
   settings (the audit is about validation, not tuning).
8. **CV estimates.** Random 5-fold (3 repeats); square spatial blocks of 1, 2,
   4 and 8 km (3 grid offsets each); buffered leave-one-out with 1 and 3 km
   buffers (100 test points); kNNDM-style folds.
9. **Truth.** The model trained on all sample points predicts 20,000 random
   pixels across the whole map. The true AUC is the *expected* AUC against
   the known probabilities: each pixel counts as a landslide with weight p
   and as a non-landslide with weight 1 − p. This removes coin-flip noise.
10. **Error.** For each method: CV estimate − true AUC. Positive = too
    optimistic, negative = too pessimistic.

Steps 1–10 are repeated for 30 worlds (random seeds 0–29), each with a new
landscape and a new sample.

## Robustness check

The same 30 worlds rerun with different clustering, same ≈ 700 points:

| Design | Clusters × points | Spread (SD) | Imitates |
|---|---|---|---|
| default | 12 × 60 | 1.5 km | moderately clustered inventory |
| tight | 6 × 120 | 0.7 km | inventory hugging a few roads |
| spread | 60 × 12 | 3 km | close to even coverage |

## Limitations (state these when sharing results)

- **One hazard rule.** Results may change with stronger or weaker spatial
  structure, other predictors, or other models.
- **Labels are drawn at the sampled points.** Real studies instead combine
  mapped landslides with pseudo-absences drawn elsewhere (see experiment E2).
  The synthetic worlds isolate the CV question; they do not mimic absence
  sampling.
- **"Truth" is the whole 20 × 20 km map.** If a map is only meant for areas
  near the samples, a different truth (and a different best CV) applies.
- **kNNDM is a Python re-implementation** (k-means candidates; CAST in R uses
  hierarchical clustering by default) and has not yet been checked against
  CAST.
- **Single-world errors are noisy** (about ±0.03–0.04 AUC for every method),
  which is why results are reported across 30 worlds.
