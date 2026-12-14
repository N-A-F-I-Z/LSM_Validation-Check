"""Project settings. Change things here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"

# Projected CRS for all distance work: WGS 84 / UTM zone 46N covers the
# Chittagong Hill Tracts.
CRS = "EPSG:32646"
RES = 30.0  # metres. 60 halves memory use if your laptop struggles.

# Study area: the five districts covered by Rabby & Li (2020).
# Matched case-insensitively against GADM level-2 names.
DISTRICT_KEYS = ["bandarban", "chittagong", "chattogram", "cox", "khagra", "rangamati"]
BBOX_LONLAT = (91.55, 20.70, 92.70, 23.75)  # used for DEM tile selection

# Sampling
SEED = 42
ABSENCE_RATIO = 1.0          # absences per presence
ABSENCE_BUFFER_M = 500.0     # for the buffered strategy
N_CANDIDATES = 300_000       # random raster cells used as the absence pool

# CV audit
K = 5
BLOCK_SIZES_M = [2_000, 5_000, 10_000, 20_000, 40_000]
MAIN_BLOCK_M = 10_000       # block size used in E2 and E3
LOO_BUFFERS_M = [1_000, 5_000, 10_000]
LOO_N_TEST = 300
N_SEEDS = 5                  # repeat block CV with different grid offsets

for p in (RAW, PROC, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)
