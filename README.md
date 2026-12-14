# How far can you trust a landslide map's validation score?

So this started in my disaster planning class. The lecture on landslides said
susceptibility maps should be validated against past landslides. Fair enough,
but it made me wonder: validated *how*? And does that choice actually change
the number people report?

I tried to answer it in two ways:

1. **Synthetic Landscape with planted truth.** I simulate landscapes where the
   true landslide probability is known at every pixel, so I can check each
   validation method against the real accuracy of the map.
2. **A real case.** The Chittagong Hill Tracts landslide inventory
   (Rabby & Li 2020), a random forest, and seven predictors: elevation, slope,
   northness, eastness, curvature, distance to road, distance to waterway.

This procedures were inspired by the preceding works by Brenning,
Steger, Ploton, Wadoux and Meyer who have demonstrated similar approaches.
This is my approach to those points on Bangladesh data.

---

## Part 1: the simulated worlds

### Why simulate at all?

On real data you never know a map's true accuracy, because you don't know
where every future landslide will happen. So when random cross-validation (CV)
says 0.94 and spatial CV says 0.91, you can't tell which one is right. In a
simulated world you *can*, because you wrote down the truth yourself. This is
a standard simulation-study setup; I loosely followed the ADEMP structure from
Morris et al. (2019).

### How one world is built

**The map.** 200 × 200 pixels of 100 m each, so a 20 × 20 km area.

**The predictors.** Four smooth random surfaces $`X_1,\dots,X_4`$, standing in for
things like slope or elevation. Each one is a Gaussian random field: white
noise $`\varepsilon`$ blurred with a Gaussian kernel of width $`\ell`$, then
standardised to mean 0 and SD 1,

```math
X = \mathrm{standardise}\big(\varepsilon * G_\ell\big),
\qquad \widehat{G_\ell}(\mathbf{k}) = \exp\!\big(-2\pi^2 \lVert\mathbf{k}\rVert^2 \ell^2\big),
```

where the blur is done in the Fourier domain (multiply the noise spectrum by
$`\widehat{G_\ell}`$, transform back). This is a common, cheap way to simulate
spatially autocorrelated fields (see e.g. Lantuéjoul 2002). I used
$`\ell = 12`$ pixels (about 1.2 km).

**A hidden driver.** One more, smoother field $`H`$ ($`\ell = 24`$ pixels, about
2.4 km) that affects landslides but that the model never gets to see. Think
of it like missing geology or rainfall. It puts a ceiling on how good any
model can be, which is realistic.

**The true probability.** For every pixel,

```math
\mathrm{logit}\, p = 1.2\,X_1 \;-\; 0.8\,X_2 \;+\; 0.6\,X_1 X_3 \;+\; 1.0\,H .
```

$`X_3`$ only matters through the interaction with $`X_1`$, and $`X_4`$ doesn't
matter at all. It's just noise the model has to learn to ignore.

In statistical terms this is a spatial logistic model: the probability is
logit-linear in Gaussian random fields (so approximately logit-normal, since
the $`X_1 X_3`$ term makes it not exactly so), $`H`$ acts like an unobserved
spatially correlated random effect, and the labels are Bernoulli draws.

![one simulated world](outputs/figures/fig0a_example_world.png)

**The sample.** Real inventories are clustered (near roads, settlements, places
people can see), so I sample in clusters too. Pick $`m`$ cluster centres
uniformly on the map, then scatter points around each one:

```math
\mathbf{c}_j \sim \mathcal{U}(\text{map}), \qquad
\mathbf{s} = \mathbf{c}_j + \boldsymbol{\eta}, \quad
\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}).
```

Points are snapped to pixels and duplicates are dropped. Each sampled pixel
then gets a label by a coin flip with its own probability,
$`y \sim \mathrm{Bernoulli}(p)`$. I ran three versions with roughly the
same number of points but different clustering:

| Design | Clusters × points | Spread $`\sigma`$ | Think of it as |
|---|---|---|---|
| main run | 12 × 60 | 1.5 km | a moderately clustered inventory |
| tight | 6 × 120 | 0.7 km | an inventory hugging a few roads |
| loose | 60 × 12 | 3 km | close to even coverage |

![three sampling designs](outputs/figures/fig0b_sampling_designs.png)

(Small quirk: points that land outside the map get pushed onto the edge, which
is why you see a few lined up along the borders.)

**The model.** Random forest, 200 trees, minimum 2 samples per leaf. No
tuning on purpose, since this is about validation, not about finding the best
model.

**The validation methods.** Random 5-fold CV; square spatial blocks of 1, 2,
4 and 8 km (Roberts et al. 2017; Valavi et al. 2019); buffered leave-one-out
with 1 and 3 km buffers; and kNNDM (Linnenbrink et al. 2024). The picture
below shows the basic difference: with random CV the test points sit right next
to training points, with blocks whole squares are held out.

![random vs block folds](outputs/figures/fig0c_cv_folds.png)

**The truth.** The model trained on all the points predicts 20,000 random
pixels across the whole map. Since I know each pixel's true probability $`p_i`$,
I can compute the *expected* AUC directly, without flipping any more coins:

```math
\mathrm{AUC}^{*} =
\frac{\sum_i \sum_j p_i\,(1-p_j)\,\Big[\mathbb{1}(\hat s_i > \hat s_j) + \tfrac12\,\mathbb{1}(\hat s_i = \hat s_j)\Big]}
{\sum_i p_i \,\sum_j (1-p_j)}
```

where $`\hat s`$ is the model's predicted score. It's the usual AUC (the chance
a landslide pixel gets a higher score than a non-landslide one; Hanley &
McNeil 1982), just with every pixel counted as "landslide" with weight $`p_i`$
and "not landslide" with weight $`1-p_i`$.

**The error.** For each method, $`e = \mathrm{AUC}_{\text{CV}} - \mathrm{AUC}^{*}`$.
Positive means too optimistic, negative means too pessimistic. I repeat
everything for 30 worlds (seeds 0–29) per design and look at the spread.

### What came out

Random CV was too optimistic, and how much depends on how clustered the
points are: about **+0.00** AUC for loose clusters, **+0.02** for the main
run, and **+0.07** for tight clusters (too high in 29 of 30 worlds). Big
spatial blocks overcorrected and came out too pessimistic. Also worth saying:
every method was off by roughly ±0.03–0.04 in any single world, so the third
decimal of an AUC doesn't mean much.

![simulation results](outputs/figures/fig1_simulation_bias.png)

---

## Part 2: the real data (Chittagong Hill Tracts)

Random CV gave **AUC 0.94**. The spatial designs gave **0.89–0.93**. So
there's a gap, but honestly it's a modest one. Changing how the
non-landslide points were sampled (random, buffered, or matched on slope)
barely moved anything either.

![case study](outputs/figures/fig2_case_study_cv_designs.png)

### The part I didn't expect

Every design scored above 0.89, which felt too good for seven basic layers.
So I tried a simple check: drop groups of predictors and see what's left
(predictor-group ablation). With non-landslide points matched on slope:

| Predictors | Random CV | 10 km blocks |
|---|---|---|
| all 7 | 0.94 | 0.91 |
| terrain only (4 layers) | 0.75 | 0.70 |
| distance to road + waterway only | 0.88 | 0.83 |

Two distance layers beat four terrain layers. That could be real (road cuts
and river undercutting do trigger landslides in these hills) or it could be
inventory bias (landslides near roads are just easier to spot on satellite
images). The validation score can't tell you which. This lines up with what
Steger et al. (2016, 2021) found for other regions.

![predictor ablation](outputs/figures/fig3_predictor_ablation.png)

---

## Limitations

- One inventory, one model, no rainfall or geology layers.
- The simulation uses one hazard rule; a different rule could shift the numbers.
- In the simulation, landslide and non-landslide labels come from the same
  sampled points. Real studies mix mapped landslides with pseudo-absences
  drawn elsewhere, so the simulation only speaks to the CV question.
- My kNNDM is a Python re-implementation (k-means instead of CAST's default
  hierarchical clustering) and I haven't checked it against CAST. It
  behaved oddly with tight clusters, so I wouldn't lean on it.

---

## Running it

```
conda env create -f environment.yml
conda activate lsm
pip install -e .
```

The data the case study needs is already in `data/`, so you can go straight to:

```
python scripts/00_simulation_known_truth.py   # simulation; add --sampling tight / spread
python scripts/03_baseline_random_cv.py
python scripts/04_compare_cv_designs.py
python scripts/05_compare_absence_sampling.py
python scripts/06_predictor_group_ablation.py
python scripts/07_make_figures.py
python scripts/08_plot_example_world.py       # the world/sampling/fold pictures above
```

If you want to rebuild everything from the original sources, see
[data/README.md](data/README.md), then run `01` and `02` first. All result
tables live in `outputs/`.

More detail on the simulation settings: [notes/synthetic_worlds.md](notes/synthetic_worlds.md).

## How this was built

The questions, design choices and interpretation are mine. I used Claude and Gemini 
to help write and debug the code.

## References

- Brenning, A. (2012). Spatial cross-validation and bootstrap for the assessment of prediction rules in remote sensing: the R package sperrorest. *IGARSS 2012*.
- Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36.
- Lantuéjoul, C. (2002). *Geostatistical Simulation: Models and Algorithms*. Springer.
- Linnenbrink, J., Milà, C., Ludwig, M., & Meyer, H. (2024). kNNDM CV: k-fold nearest-neighbour distance matching cross-validation for map accuracy estimation. *Geoscientific Model Development*, 17, 5897–5912.
- Milà, C., Mateu, J., Pebesma, E., & Meyer, H. (2022). Nearest neighbour distance matching Leave-One-Out Cross-Validation for map validation. *Methods in Ecology and Evolution*, 13(6), 1304–1316.
- Morris, T. P., White, I. R., & Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine*, 38, 2074–2102.
- Ploton, P., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11, 4540.
- Rabby, Y. W., & Li, Y. (2020). Landslide inventory (2001–2017) of Chittagong Hilly Areas, Bangladesh. *Data*, 5(1), 4.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.
- Steger, S., Brenning, A., Bell, R., Petschko, H., & Glade, T. (2016). Exploring discrepancies between quantitative validation results and the geomorphic plausibility of statistical landslide susceptibility maps. *Geomorphology*, 262, 8–23.
- Steger, S., Mair, V., Kofler, C., Pittore, M., Zebisch, M., & Schneiderbauer, S. (2021). Correlation does not imply geomorphic causation in data-driven landslide susceptibility modelling – Benefits of exploring landslide data collection effects. *Science of the Total Environment*, 776, 145935.
- Valavi, R., Elith, J., Lahoz-Monfort, J. J., & Guillera-Arroita, G. (2019). blockCV: An R package for generating spatially or environmentally separated folds for k-fold cross-validation of species distribution models. *Methods in Ecology and Evolution*, 10, 225–232.
- Wadoux, A. M. J.-C., Heuvelink, G. B. M., de Bruin, S., & Brus, D. J. (2021). Spatial cross-validation is not the right way to evaluate map accuracy. *Ecological Modelling*, 457, 109692.
