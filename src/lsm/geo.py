"""Geospatial helpers for the real-data case (needs the [geo] extras:
geopandas, rasterio, shapely, pyproj)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# Inventory loading
# --------------------------------------------------------------------------

LAT_NAMES = ("lat", "latitude", "y", "lat_dd", "northing")
LON_NAMES = ("lon", "long", "longitude", "x", "lon_dd", "easting")


def load_inventory(path: str | Path, crs_out: str):
    """Load a landslide inventory from .shp/.gpkg/.geojson/.kml/.csv/.xlsx.

    Polygons are reduced to centroids (computed in the projected CRS).
    Tables must have latitude/longitude columns (names matched loosely).
    Returns a GeoDataFrame of points in ``crs_out``.
    """
    import geopandas as gpd
    import pandas as pd

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".csv", ".xlsx", ".xls", ".txt"):
        df = pd.read_csv(path) if suffix in (".csv", ".txt") else pd.read_excel(path)
        cols = {c.lower().strip(): c for c in df.columns}
        lat = next((cols[n] for n in LAT_NAMES if n in cols), None)
        lon = next((cols[n] for n in LON_NAMES if n in cols), None)
        if lat is None or lon is None:
            raise ValueError(f"could not find lat/lon columns in {list(df.columns)}; "
                             "rename them to 'lat' and 'lon'")
        df = df.dropna(subset=[lat, lon])
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon], df[lat]), crs="EPSG:4326")
    else:
        gdf = gpd.read_file(path)
        if gdf.crs is None:
            raise ValueError("inventory has no CRS; set it before loading")
    gdf = gdf.to_crs(crs_out)
    if not (gdf.geom_type == "Point").all():
        gdf = gdf.set_geometry(gdf.geometry.centroid)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].reset_index(drop=True)
    return gdf


def find_inventory_file(folder: str | Path) -> Path:
    folder = Path(folder)
    for pattern in ("*.gpkg", "*.shp", "*.geojson", "*.kml", "*.xlsx", "*.xls", "*.csv"):
        hits = sorted(folder.rglob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no inventory file found under {folder}")


# --------------------------------------------------------------------------
# Terrain
# --------------------------------------------------------------------------

def terrain_derivatives(dem: np.ndarray, res: float) -> dict[str, np.ndarray]:
    """Slope (deg), northness, eastness and total curvature (Laplacian).

    Uses central differences (np.gradient). Aspect is split into sin/cos so a
    model does not see 359 deg and 1 deg as far apart.
    """
    z = dem.astype("float64")
    dz_dy, dz_dx = np.gradient(z, res)  # rows increase southward in a north-up raster
    dz_dy = -dz_dy
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    aspect = np.arctan2(-dz_dx, -dz_dy)  # 0 = north, clockwise positive
    d2x = np.gradient(np.gradient(z, res, axis=1), res, axis=1)
    d2y = np.gradient(np.gradient(z, res, axis=0), res, axis=0)
    curvature = -(d2x + d2y) * 100  # Laplacian; positive = convex (ArcGIS sign), units 1/100 m
    return {"slope": slope.astype("float32"),
            "northness": np.cos(aspect).astype("float32"),
            "eastness": np.sin(aspect).astype("float32"),
            "curvature": curvature.astype("float32")}


def distance_raster(gdf_lines, transform, shape, res: float) -> np.ndarray:
    """Euclidean distance (m) from every cell to the nearest line feature."""
    from rasterio.features import rasterize
    from scipy.ndimage import distance_transform_edt

    geoms = [g for g in gdf_lines.geometry if g is not None and not g.is_empty]
    burned = rasterize(((g, 1) for g in geoms), out_shape=shape, transform=transform,
                       fill=0, dtype="uint8", all_touched=True)
    return (distance_transform_edt(burned == 0) * res).astype("float32")


# --------------------------------------------------------------------------
# Sampling rasters at points
# --------------------------------------------------------------------------

def sample_stack(stack_path: str | Path, xy: np.ndarray) -> np.ndarray:
    """Values of every band at (x, y) points; nodata -> NaN."""
    import rasterio

    with rasterio.open(stack_path) as src:
        vals = np.array(list(src.sample([tuple(p) for p in xy])), dtype="float64")
        nod = src.nodata
    if nod is not None:
        vals[vals == nod] = np.nan
    return vals


def band_names(stack_path: str | Path) -> list[str]:
    import rasterio

    with rasterio.open(stack_path) as src:
        return [d or f"b{i + 1}" for i, d in enumerate(src.descriptions)]
