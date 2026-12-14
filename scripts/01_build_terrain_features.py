"""Step 1: build the predictor stack on a 30 m UTM grid.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.merge import merge
from rasterio.warp import Resampling, calculate_default_transform, reproject

sys.path.insert(0, str(Path(__file__).parent))
import config as C  # noqa: E402
from lsm.geo import distance_raster, terrain_derivatives  # noqa: E402

BANDS = ["elevation", "slope", "northness", "eastness", "curvature", "dist_road", "dist_waterway"]


def study_domain():
    path = C.RAW / "boundaries" / "gadm41_BGD.gpkg"
    layers = gpd.list_layers(path)["name"].tolist()
    layer = next(l for l in layers if l.endswith("2"))  # district level
    g = gpd.read_file(path, layer=layer)
    names = g["NAME_2"].str.lower()
    keep = names.apply(lambda n: any(k in n for k in C.DISTRICT_KEYS))
    sel = g[keep]
    print("districts:", ", ".join(sorted(sel["NAME_2"])))
    if len(sel) != 5:
        print("WARNING: expected 5 districts; check DISTRICT_KEYS in config.py")
    dom = sel.dissolve().to_crs(C.CRS)
    dom.to_file(C.PROC / "domain.gpkg", driver="GPKG")
    return dom


def dem_on_grid(domain):
    tiles = sorted((C.RAW / "dem").glob("*.tif"))
    if not tiles:
        raise SystemExit("no DEM tiles; run data/download_large_files.py")
    srcs = [rasterio.open(t) for t in tiles]
    mosaic, mtrans = merge(srcs)
    src_crs = srcs[0].crs
    for s in srcs:
        s.close()
    b = domain.to_crs(src_crs).total_bounds
    pad = 0.02
    left, bottom, right, top = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad
    transform, w, h = calculate_default_transform(
        src_crs, C.CRS, mosaic.shape[2], mosaic.shape[1],
        left=left, bottom=bottom, right=right, top=top, resolution=C.RES)
    dem = np.full((h, w), np.nan, dtype="float32")
    reproject(mosaic[0], dem, src_transform=mtrans, src_crs=src_crs,
              dst_transform=transform, dst_crs=C.CRS, resampling=Resampling.bilinear,
              dst_nodata=np.nan)
    return dem, transform


def main():
    domain = study_domain()
    dem, transform = dem_on_grid(domain)
    shape = dem.shape
    print(f"grid {shape[1]} x {shape[0]} cells at {C.RES} m")

    terr = terrain_derivatives(np.nan_to_num(dem, nan=0.0), C.RES)
    osm = C.RAW / "osm"
    roads = gpd.read_file(osm / "gis_osm_roads_free_1.shp").to_crs(C.CRS)
    water = gpd.read_file(osm / "gis_osm_waterways_free_1.shp").to_crs(C.CRS)
    d_road = distance_raster(roads, transform, shape, C.RES)
    d_water = distance_raster(water, transform, shape, C.RES)

    outside = geometry_mask(domain.geometry, out_shape=shape, transform=transform, invert=False)
    invalid = outside | np.isnan(dem)
    layers = [dem, terr["slope"], terr["northness"], terr["eastness"], terr["curvature"],
              d_road, d_water]
    nodata = -9999.0
    profile = dict(driver="GTiff", height=shape[0], width=shape[1], count=len(layers),
                   dtype="float32", crs=C.CRS, transform=transform, nodata=nodata,
                   compress="deflate", tiled=True, BIGTIFF="IF_SAFER")
    out = C.PROC / "features.tif"
    with rasterio.open(out, "w", **profile) as dst:
        for i, (name, arr) in enumerate(zip(BANDS, layers), start=1):
            a = arr.astype("float32").copy()
            a[invalid] = nodata
            dst.write(a, i)
            dst.set_band_description(i, name)
    print(f"wrote {out}\nNext: python scripts/02_make_point_dataset.py")


if __name__ == "__main__":
    main()
